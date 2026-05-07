from babyagent.dataclasses import AssistantMessage, Message, ModelResponse, ToolCall, ToolResult
from babyagent.mcp import RemoteMCPServer
from babyagent.model import ModelBase
from babyagent.tools import ToolDefinition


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

    def _build_request(
        self,
        messages: list[Message],
        system_prompt: str | None,
        tools: list[ToolDefinition],
        remote_mcp_servers: list[RemoteMCPServer],
    ) -> dict:
        """Build an Ollama chat request.

        Args:
            messages: Conversation history to serialize.
            system_prompt: Optional system instruction.
            tools: Tool definitions available for this request.
            remote_mcp_servers: Remote MCP servers available for this request.

        Returns:
            Request dictionary for ``client.chat``.
        """
        if remote_mcp_servers:
            raise NotImplementedError("OllamaModel does not support remote MCP servers yet.")

        input_messages = self._format_messages(messages, system_prompt)
        request = {
            "model": self.model,
            "messages": input_messages,
            "stream": False,
        }
        if tools:
            request["tools"] = self._format_tools(tools)
        if self.think is not None:
            request["think"] = self.think
        return request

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
