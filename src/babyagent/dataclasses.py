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


class ModelResponse(BaseModel):
    """Normalized response returned by a model provider."""

    text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)


Message = UserMessage | AssistantMessage | ToolResult
