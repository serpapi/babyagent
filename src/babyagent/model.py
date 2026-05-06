from abc import ABC, abstractmethod

from babyagent.dataclasses import Message, ModelResponse
from babyagent.tools import ToolDefinition


class ModelBase(ABC):
    """Base template for provider-backed model implementations."""

    def send(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        tools: list[ToolDefinition] | None = None,
    ) -> ModelResponse:
        """Build, send, and parse a provider request.

        Args:
            messages: Conversation history to send to the provider.
            system_prompt: Optional system instruction for the provider request.
            tools: Tool definitions available for the current request.

        Returns:
            Normalized model response.
        """
        request = self._build_request(
            messages=messages,
            system_prompt=system_prompt,
            tools=tools or [],
        )
        response = self._send_request(request)
        return self._parse_response(response)

    @abstractmethod
    def _build_request(
        self,
        messages: list[Message],
        system_prompt: str | None,
        tools: list[ToolDefinition],
    ) -> dict:
        """Build a provider-specific request payload.

        Args:
            messages: Conversation history to serialize.
            system_prompt: Optional system instruction.
            tools: Tool definitions available for the request.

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
