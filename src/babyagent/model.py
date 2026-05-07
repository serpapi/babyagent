from abc import ABC, abstractmethod

from babyagent.dataclasses import Message, ModelResponse
from babyagent.mcp import RemoteMCPServer
from babyagent.skills import Skill
from babyagent.tools import ToolDefinition


class ModelBase(ABC):
    """Base template for provider-backed model implementations."""

    supports_native_skills = False

    def send(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
        remote_mcp_servers: list[RemoteMCPServer] | None = None,
        skills: list[Skill] | None = None,
    ) -> ModelResponse:
        """Build, send, and parse a provider request.

        Args:
            messages: Conversation history to send to the provider.
            system_prompt: Optional system instruction for the provider request.
            tools: Tool definitions available for the current request.
            remote_mcp_servers: Remote MCP servers available for the current request.
            skills: Local skill folders available for the current request.

        Returns:
            Normalized model response.
        """
        request = self._build_request(
            messages=messages,
            system_prompt=system_prompt,
            tools=tools or [],
            remote_mcp_servers=remote_mcp_servers or [],
            skills=skills or [],
        )
        response = self._send_request(request)
        return self._parse_response(response)

    def call_provider_tool(self, name: str, arguments: dict) -> str | None:
        """Call a tool owned by the model provider.

        Args:
            name: Tool name requested by the model.
            arguments: JSON-style arguments supplied by the model.

        Returns:
            Tool result if the provider owns the tool, otherwise None.
        """
        return None

    @abstractmethod
    def _build_request(
        self,
        messages: list[Message],
        system_prompt: str | None,
        tools: list[ToolDefinition],
        remote_mcp_servers: list[RemoteMCPServer],
        skills: list[Skill],
    ) -> dict:
        """Build a provider-specific request payload.

        Args:
            messages: Conversation history to serialize.
            system_prompt: Optional system instruction.
            tools: Tool definitions available for the request.
            remote_mcp_servers: Remote MCP servers available for the request.
            skills: Local skill folders available for the request.

        Returns:
            Provider-specific request dictionary.
        """
        raise NotImplementedError

    @abstractmethod
    def _send_request(self, request: dict):
        """Send a provider-specific request payload.

        Args:
            request: Provider-specific request dictionary.

        Returns:
            Raw provider response object.
        """
        raise NotImplementedError

    @abstractmethod
    def _parse_response(self, response) -> ModelResponse:
        """Parse a raw provider response.

        Args:
            response: Raw provider response object.

        Returns:
            Normalized model response.
        """
        raise NotImplementedError
