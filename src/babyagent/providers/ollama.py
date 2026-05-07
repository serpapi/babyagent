import asyncio
import json
import logging
import re

from babyagent.dataclasses import AssistantMessage, Message, ModelResponse, ToolCall, ToolResult
from babyagent.mcp import RemoteMCPServer
from babyagent.model import ModelBase
from babyagent.skills import Skill
from babyagent.tools import ToolDefinition

logger = logging.getLogger(__name__)
SERPAPI_MCP_URL_PATTERN = re.compile(
    r"(https://mcp\.serpapi\.com/)[^/\s]+(/mcp)"
)


class OllamaModel(ModelBase):
    """Ollama Python client provider."""

    def __init__(
        self,
        model: str = "gemma4:e4b",
        host: str | None = None,
        think: bool | None = None,
    ):
        """Initialize an Ollama model provider.

        Args:
            model: Local Ollama model name to use.
            host: Optional Ollama host URL.
            think: Optional Ollama thinking flag passed through to chat requests.

        Raises:
            ImportError: If the Ollama Python package is not installed.
        """
        try:
            from ollama import Client
        except ImportError as exc:
            raise ImportError(
                "Ollama support requires the optional dependency: "
                "install with `babyagent[ollama]`."
            ) from exc

        client_kwargs = {}
        if host is not None:
            client_kwargs["host"] = host

        self.client = Client(**client_kwargs)
        self.model = model
        self.think = think
        self.remote_mcp_tools: dict[str, tuple[RemoteMCPServer, str]] = {}

    def _build_request(
        self,
        messages: list[Message],
        system_prompt: str | None,
        tools: list[ToolDefinition],
        remote_mcp_servers: list[RemoteMCPServer],
        skills: list[Skill],
    ) -> dict:
        """Build an Ollama chat request.

        Args:
            messages: Conversation history to serialize.
            system_prompt: Optional system instruction.
            tools: Tool definitions available for this request.
            remote_mcp_servers: Remote MCP servers available for this request.
            skills: Local skill folders available for this request.

        Returns:
            Request dictionary for ``client.chat``.
        """
        if skills:
            raise NotImplementedError("OllamaModel does not support skills yet.")

        input_messages = self._format_messages(messages, system_prompt)
        request = {
            "model": self.model,
            "messages": input_messages,
            "stream": False,
        }
        provider_tools = [
            *self._format_tools(tools),
            *self._format_remote_mcp_servers(remote_mcp_servers),
        ]
        if provider_tools:
            request["tools"] = provider_tools
        if self.think is not None:
            request["think"] = self.think
        return request

    def call_provider_tool(self, name: str, arguments: dict) -> str | None:
        """Call a remote MCP tool exposed as an Ollama function tool.

        Args:
            name: Namespaced tool name requested by Ollama.
            arguments: JSON-style arguments supplied by Ollama.

        Returns:
            Tool result if this provider owns the tool, otherwise None.
        """
        remote_tool = self.remote_mcp_tools.get(name)
        if remote_tool is None:
            return None

        server, tool_name = remote_tool
        logger.debug(
            "ollama.remote_mcp_tool_call server=%s tool=%s arguments=%s",
            server.name,
            tool_name,
            arguments,
        )
        result = self._call_remote_mcp_tool(server, tool_name, arguments)
        logger.debug(
            "ollama.remote_mcp_tool_result server=%s tool=%s result=%s",
            server.name,
            tool_name,
            result[:300],
        )
        return result

    def _send_request(self, request: dict):
        """Send a request through the Ollama Python client.

        Args:
            request: Request dictionary for ``client.chat``.

        Returns:
            Raw Ollama chat response.
        """
        return self.client.chat(**request)

    def _parse_response(self, response) -> ModelResponse:
        """Parse an Ollama response into a normalized response.

        Args:
            response: Raw Ollama chat response.

        Returns:
            Normalized model response.
        """
        message = response.message

        return ModelResponse(
            text=message.content or "",
            tool_calls=self._parse_tool_calls(message.tool_calls or []),
        )

    def _format_messages(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
    ) -> list[dict[str, object]]:
        """Format babyagent messages as Ollama chat messages.

        Args:
            messages: Conversation messages to serialize.
            system_prompt: Optional system instruction to prepend.

        Returns:
            Ollama-compatible chat messages.
        """
        converted = []
        if system_prompt is not None:
            converted.append({"role": "system", "content": system_prompt})

        for message in messages:
            if isinstance(message, ToolResult):
                converted.append(
                    {
                        "role": "tool",
                        "tool_name": message.tool_name,
                        "content": message.content,
                    }
                )
                continue

            if isinstance(message, AssistantMessage) and message.tool_calls:
                converted.append(
                    {
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": tool_call.name,
                                    "arguments": tool_call.arguments,
                                },
                            }
                            for tool_call in message.tool_calls
                        ],
                    }
                )
                continue

            converted.append({"role": message.role, "content": message.content})

        return converted

    def _format_tools(self, tools: list[ToolDefinition]) -> list[dict[str, object]]:
        """Format tool definitions for Ollama tool calling.

        Args:
            tools: Tool definitions to expose to Ollama.

        Returns:
            Ollama function tool definitions.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    def _format_remote_mcp_servers(
        self,
        remote_mcp_servers: list[RemoteMCPServer],
    ) -> list[dict[str, object]]:
        """Format remote MCP server tools for Ollama function calling.

        Args:
            remote_mcp_servers: Remote MCP servers to expose to Ollama.

        Returns:
            Ollama function tool definitions backed by MCP tools.
        """
        self.remote_mcp_tools = {}
        formatted_tools = []

        for server in remote_mcp_servers:
            logger.debug(
                "ollama.remote_mcp_list_tools server=%s url=%s",
                server.name,
                _redact_mcp_url(server.url),
            )
            for mcp_tool in self._list_remote_mcp_tools(server):
                ollama_tool_name = _remote_mcp_tool_name(server.name, mcp_tool.name)
                self.remote_mcp_tools[ollama_tool_name] = (server, mcp_tool.name)
                formatted_tools.append(
                    {
                        "type": "function",
                        "function": {
                            "name": ollama_tool_name,
                            "description": mcp_tool.description or mcp_tool.name,
                            "parameters": mcp_tool.inputSchema,
                        },
                    }
                )

        return formatted_tools

    def _list_remote_mcp_tools(self, server: RemoteMCPServer) -> list[object]:
        """List tools exposed by a remote MCP server.

        Args:
            server: Remote MCP server to inspect.

        Returns:
            MCP tool objects returned by the server.
        """
        return asyncio.run(self._list_remote_mcp_tools_async(server))

    async def _list_remote_mcp_tools_async(self, server: RemoteMCPServer) -> list[object]:
        """List remote MCP tools using the MCP Python SDK.

        Args:
            server: Remote MCP server to inspect.

        Returns:
            MCP tool objects returned by the server.
        """
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        async with streamable_http_client(server.url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_response = await session.list_tools()
                return list(tools_response.tools)

    def _call_remote_mcp_tool(
        self,
        server: RemoteMCPServer,
        tool_name: str,
        arguments: dict,
    ) -> str:
        """Call a tool on a remote MCP server.

        Args:
            server: Remote MCP server that owns the tool.
            tool_name: Original MCP tool name.
            arguments: JSON-style tool arguments.

        Returns:
            Tool result text for babyagent's tool loop.
        """
        return asyncio.run(self._call_remote_mcp_tool_async(server, tool_name, arguments))

    async def _call_remote_mcp_tool_async(
        self,
        server: RemoteMCPServer,
        tool_name: str,
        arguments: dict,
    ) -> str:
        """Call a remote MCP tool using the MCP Python SDK.

        Args:
            server: Remote MCP server that owns the tool.
            tool_name: Original MCP tool name.
            arguments: JSON-style tool arguments.

        Returns:
            Tool result text for babyagent's tool loop.
        """
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        async with streamable_http_client(server.url) as (read_stream, write_stream, _):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments=arguments)
                return _format_mcp_tool_result(result)

    def _parse_tool_calls(self, tool_calls: list[object]) -> list[ToolCall]:
        """Parse Ollama tool calls.

        Args:
            tool_calls: Tool calls from the Ollama response message.

        Returns:
            Tool calls requested by the model.
        """
        extracted = []
        for index, tool_call in enumerate(tool_calls):
            name = tool_call.function.name
            arguments = tool_call.function.arguments or {}
            extracted.append(
                ToolCall(
                    id=f"{name}_{index}",
                    name=name,
                    arguments=arguments,
                )
            )
        return extracted


def _remote_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Build an Ollama-safe tool name for a remote MCP tool.

    Args:
        server_name: Remote MCP server name.
        tool_name: Original MCP tool name.

    Returns:
        Namespaced tool name.
    """
    return f"{server_name}__{tool_name}"


def _redact_mcp_url(url: str) -> str:
    """Redact secret values from known MCP URLs.

    Args:
        url: MCP server URL.

    Returns:
        URL with known secret path segments redacted.
    """
    return SERPAPI_MCP_URL_PATTERN.sub(r"\1<redacted>\2", url)


def _format_mcp_tool_result(result: object) -> str:
    """Format an MCP tool result as text.

    Args:
        result: MCP CallToolResult object.

    Returns:
        String result for babyagent's tool loop.
    """
    chunks = []
    for content in result.content:
        if content.type == "text":
            chunks.append(content.text)
        else:
            chunks.append(content.model_dump_json())

    if result.structuredContent is not None:
        chunks.append(json.dumps(result.structuredContent))

    return "\n".join(chunks)
