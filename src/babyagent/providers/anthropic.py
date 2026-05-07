from babyagent.dataclasses import (
    AssistantMessage,
    MCPEvent,
    Message,
    ModelResponse,
    ToolCall,
    ToolResult,
)
from babyagent.mcp import RemoteMCPServer
from babyagent.model import ModelBase
from babyagent.skills import Skill
from babyagent.tools import ToolDefinition


class AnthropicModel(ModelBase):
    """Anthropic Messages API provider."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        api_key: str | None = None,
        max_tokens: int = 1024,
    ):
        """Initialize an Anthropic model provider.

        Args:
            model: Anthropic model name to use.
            api_key: Optional Anthropic API key. If omitted, the Anthropic client
                reads its usual environment configuration.
            max_tokens: Maximum number of tokens Anthropic may generate.

        Raises:
            ImportError: If the Anthropic Python package is not installed.
        """
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "Anthropic support requires the optional dependency: "
                "install with `babyagent[anthropic]`."
            ) from exc

        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key

        self.client = Anthropic(**client_kwargs)
        self.model = model
        self.max_tokens = max_tokens

    def _build_request(
        self,
        messages: list[Message],
        system_prompt: str | None,
        tools: list[ToolDefinition],
        remote_mcp_servers: list[RemoteMCPServer],
        skills: list[Skill],
    ) -> dict:
        """Build an Anthropic Messages API request.

        Args:
            messages: Conversation history to serialize.
            system_prompt: Optional system instruction.
            tools: Tool definitions available for this request.
            remote_mcp_servers: Remote MCP servers available for this request.
            skills: Local skill folders available for this request.

        Returns:
            Request dictionary for ``client.messages.create``.
        """
        if skills:
            raise NotImplementedError("AnthropicModel does not support skills yet.")

        request = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._format_messages(messages),
        }
        if system_prompt is not None:
            request["system"] = system_prompt
        if tools:
            request["tools"] = self._format_tools(tools)
        if remote_mcp_servers:
            request["mcp_servers"] = self._format_remote_mcp_servers(remote_mcp_servers)
        return request

    def _send_request(self, request: dict):
        """Send a request to the Anthropic Messages API.

        Args:
            request: Request dictionary for ``client.messages.create``.

        Returns:
            Raw Anthropic message response.
        """
        if "mcp_servers" in request:
            return self.client.beta.messages.create(
                **request,
                betas=["mcp-client-2025-04-04"],
            )
        return self.client.messages.create(**request)

    def _parse_response(self, response) -> ModelResponse:
        """Parse an Anthropic response into a normalized response.

        Args:
            response: Raw Anthropic message response.

        Returns:
            Normalized model response.
        """
        return ModelResponse(
            text=self._parse_text(response.content),
            tool_calls=self._parse_tool_calls(response.content),
            mcp_events=self._parse_mcp_events(response.content),
        )

    def _format_messages(self, messages: list[Message]) -> list[dict[str, object]]:
        """Format babyagent messages as Anthropic message blocks.

        Args:
            messages: Conversation messages to serialize.

        Returns:
            Anthropic-compatible messages.
        """
        converted = []
        index = 0

        while index < len(messages):
            message = messages[index]

            if isinstance(message, ToolResult):
                content = []
                while index < len(messages) and isinstance(messages[index], ToolResult):
                    tool_message = messages[index]
                    block = {
                        "type": "tool_result",
                        "tool_use_id": tool_message.tool_call_id,
                        "content": tool_message.content,
                    }
                    if tool_message.is_error:
                        block["is_error"] = True
                    content.append(block)
                    index += 1
                converted.append({"role": "user", "content": content})
                continue

            if isinstance(message, AssistantMessage) and message.tool_calls:
                content = []
                if message.content:
                    content.append({"type": "text", "text": message.content})
                for tool_call in message.tool_calls:
                    content.append(
                        {
                            "type": "tool_use",
                            "id": tool_call.id,
                            "name": tool_call.name,
                            "input": tool_call.arguments,
                        }
                    )
                converted.append({"role": "assistant", "content": content})
                index += 1
                continue

            converted.append({"role": message.role, "content": message.content})
            index += 1

        return converted

    def _format_tools(self, tools: list[ToolDefinition]) -> list[dict[str, object]]:
        """Format tool definitions for Anthropic tool use.

        Args:
            tools: Tool definitions to expose to Anthropic.

        Returns:
            Anthropic tool definitions.
        """
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools
        ]

    def _format_remote_mcp_servers(
        self,
        remote_mcp_servers: list[RemoteMCPServer],
    ) -> list[dict[str, object]]:
        """Format remote MCP servers for Anthropic.

        Args:
            remote_mcp_servers: Remote MCP servers to expose to Anthropic.

        Returns:
            Anthropic MCP server definitions.
        """
        return [
            {
                "type": "url",
                "url": server.url,
                "name": server.name,
            }
            for server in remote_mcp_servers
        ]

    def _parse_tool_calls(self, content: list[object]) -> list[ToolCall]:
        """Parse Anthropic tool_use content blocks.

        Args:
            content: Anthropic response content blocks.

        Returns:
            Tool calls requested by the model.
        """
        tool_calls = []
        for block in content:
            if block.type != "tool_use":
                continue

            tool_calls.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=block.input,
                )
            )
        return tool_calls

    def _parse_mcp_events(self, content: list[object]) -> list[MCPEvent]:
        """Parse Anthropic remote MCP content blocks.

        Args:
            content: Anthropic response content blocks.

        Returns:
            Remote MCP events returned by Anthropic.
        """
        mcp_events = []
        for block in content:
            if block.type == "mcp_tool_use":
                mcp_events.append(
                    MCPEvent(
                        type=block.type,
                        id=block.id,
                        server_name=block.server_name,
                        tool_name=block.name,
                        arguments=block.input,
                    )
                )
                continue

            if block.type == "mcp_tool_result":
                mcp_events.append(
                    MCPEvent(
                        type=block.type,
                        id=block.tool_use_id,
                        output=self._parse_mcp_result_text(block.content),
                        error="true" if block.is_error else None,
                    )
                )

        return mcp_events

    def _parse_mcp_result_text(self, content: list[object]) -> str:
        """Extract text from Anthropic MCP tool result content.

        Args:
            content: MCP tool result content blocks.

        Returns:
            Joined text content.
        """
        chunks = []
        for block in content:
            if block.type == "text":
                chunks.append(block.text)
        return "\n".join(chunk for chunk in chunks if chunk)

    def _parse_text(self, content: list[object]) -> str:
        """Extract text from Anthropic content blocks.

        Args:
            content: Anthropic response content blocks.

        Returns:
            Joined text block contents.
        """
        chunks = []
        for block in content:
            if block.type == "text":
                chunks.append(block.text)
        return "\n".join(chunk for chunk in chunks if chunk)
