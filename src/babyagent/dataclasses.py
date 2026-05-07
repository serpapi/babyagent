from typing import Any, Literal

from pydantic import BaseModel, Field


class UserMessage(BaseModel):
    """Message sent by the user."""

    role: Literal["user"] = "user"
    content: str


class AssistantMessage(BaseModel):
    """Message returned by the model.

    Attributes:
        tool_calls: Tool calls requested by the model, if any.
    """

    role: Literal["assistant"] = "assistant"
    content: str = ""
    tool_calls: list["ToolCall"] = Field(default_factory=list)


class ToolResult(BaseModel):
    """Result message produced by executing a requested tool."""

    role: Literal["tool"] = "tool"
    content: str
    tool_call_id: str
    tool_name: str
    is_error: bool = False


class ToolCall(BaseModel):
    """A model request to call a named tool with JSON arguments."""

    id: str
    name: str
    arguments: dict[str, Any]


class MCPEvent(BaseModel):
    """Remote MCP activity returned by a provider response."""

    type: str
    id: str | None = None
    server_name: str | None = None
    tool_name: str | None = None
    tool_names: list[str] = Field(default_factory=list)
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: str | None = None
    status: str | None = None
    error: str | None = None


class ModelResponse(BaseModel):
    """Normalized response returned by a model provider."""

    text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    mcp_events: list[MCPEvent] = Field(default_factory=list)


Message = UserMessage | AssistantMessage | ToolResult
