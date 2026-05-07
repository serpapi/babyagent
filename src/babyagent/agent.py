import logging
from typing import Any, Callable

from babyagent.dataclasses import (
    AssistantMessage,
    Message,
    ModelResponse,
    ToolResult,
    UserMessage,
)
from babyagent.mcp import RemoteMCPServer
from babyagent.model import ModelBase

logger = logging.getLogger(__name__)
LOG_PREVIEW_LENGTH = 300


class Agent:
    """Conversation manager that loops over model responses and tool calls."""

    def __init__(
        self,
        model: ModelBase,
        system_prompt: str | None = None,
        tools: list[Callable[..., Any]] | None = None,
        remote_mcp_servers: list[RemoteMCPServer] | None = None,
        max_tool_rounds: int = 8,
    ):
        """Initialize an agent.

        Args:
            model: Model provider used to generate responses.
            system_prompt: Optional system instruction sent with each model call.
            tools: Decorated tool functions available to the model.
            remote_mcp_servers: Remote MCP servers available to the model.
            max_tool_rounds: Maximum number of tool-call rounds before failing.
        """
        self.model = model
        self.system_prompt = system_prompt
        self.tools = [function.babyagent_tool for function in tools or []]
        self.remote_mcp_servers = remote_mcp_servers or []
        self.max_tool_rounds = max_tool_rounds
        self.messages: list[Message] = []

    def send(self, message: str) -> ModelResponse:
        """Send a user message and return the final model response.

        Args:
            message: User text to append to the conversation.

        Returns:
            Final model response after any requested tools have been executed.

        Raises:
            RuntimeError: If the model keeps requesting tools past max_tool_rounds.
        """
        user_message = UserMessage(content=message)
        self.messages.append(user_message)
        logger.debug(
            "agent.send user_message=%s history_size=%d tools=%s remote_mcp_servers=%s",
            _preview(message),
            len(self.messages),
            [tool.name for tool in self.tools],
            [server.name for server in self.remote_mcp_servers],
        )

        for round_index in range(self.max_tool_rounds):
            logger.debug(
                "agent.model_request round=%d history_size=%d",
                round_index + 1,
                len(self.messages),
            )
            response = self._send_to_model()
            logger.debug(
                "agent.model_response round=%d text=%s tool_calls=%s",
                round_index + 1,
                _preview(response.text),
                [tool_call.name for tool_call in response.tool_calls],
            )
            for mcp_event in response.mcp_events:
                logger.debug(
                    "agent.mcp_event type=%s server=%s tool=%s tools=%s status=%s output=%s error=%s",
                    mcp_event.type,
                    mcp_event.server_name,
                    mcp_event.tool_name,
                    mcp_event.tool_names,
                    mcp_event.status,
                    _preview(mcp_event.output),
                    _preview(mcp_event.error),
                )
            assistant_message = AssistantMessage(
                content=response.text,
                tool_calls=response.tool_calls,
            )
            self.messages.append(assistant_message)

            if not response.tool_calls:
                return response

            for tool_call in response.tool_calls:
                logger.debug(
                    "agent.tool_call name=%s id=%s arguments=%s",
                    tool_call.name,
                    tool_call.id,
                    _preview(tool_call.arguments),
                )
                tool_result = self._call_tool(tool_call.name, tool_call.arguments)
                logger.debug(
                    "agent.tool_result name=%s id=%s result=%s",
                    tool_call.name,
                    tool_call.id,
                    _preview(tool_result),
                )
                self.messages.append(
                    ToolResult(
                        content=tool_result,
                        tool_call_id=tool_call.id,
                        tool_name=tool_call.name,
                    )
                )

        raise RuntimeError("Tool loop reached max_tool_rounds without a final response.")

    def _send_to_model(self) -> ModelResponse:
        """Send the current conversation state to the configured model.

        Returns:
            Normalized model response.
        """
        model_request = {
            "messages": self.messages,
            "system_prompt": self.system_prompt,
            "tools": self.tools,
        }
        if self.remote_mcp_servers:
            model_request["remote_mcp_servers"] = self.remote_mcp_servers
        return self.model.send(**model_request)

    def _call_tool(self, name: str, arguments: dict) -> str:
        """Execute a registered tool by name.

        Args:
            name: Tool name requested by the model.
            arguments: JSON-style arguments supplied by the model.

        Returns:
            Tool output as a string, or a JSON error string for unknown tools.
        """
        for definition in self.tools:
            if definition.name == name:
                return definition.call(arguments)

        provider_tool_caller = getattr(self.model, "call_provider_tool", None)
        if provider_tool_caller is not None:
            provider_result = provider_tool_caller(name, arguments)
            if provider_result is not None:
                return provider_result

        return f'{{"error": "Unknown tool: {name}"}}'


def _preview(value: object, max_length: int = LOG_PREVIEW_LENGTH) -> str:
    """Format a value for compact debug logging.

    Args:
        value: Value to log.
        max_length: Maximum number of characters to include.

    Returns:
        Truncated single-line string representation.
    """
    text = str(value).replace("\n", "\\n")
    if len(text) <= max_length:
        return text
    return f"{text[:max_length]}..."
