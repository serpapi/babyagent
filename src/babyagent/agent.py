import logging
import shlex
import subprocess
from typing import Any, Callable

from babyagent.dataclasses import (
    AssistantMessage,
    Message,
    ModelResponse,
    ShellCall,
    ShellOutput,
    ShellResult,
    ToolResult,
    UserMessage,
)
from babyagent.mcp import RemoteMCPServer
from babyagent.model import ModelBase
from babyagent.skills import (
    Skill,
    append_skill_prompt,
    build_get_skill_tool,
    load_skill_files,
)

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
        skills: list[Skill] | None = None,
        max_tool_rounds: int = 8,
    ):
        """Initialize an agent.

        Args:
            model: Model provider used to generate responses.
            system_prompt: Optional system instruction sent with each model call.
            tools: Decorated tool functions available to the model.
            remote_mcp_servers: Remote MCP servers available to the model.
            skills: Local skill folders available to the model.
            max_tool_rounds: Maximum number of tool-call rounds before failing.
        """
        self.model = model
        self.system_prompt = system_prompt
        self.tools = [function.babyagent_tool for function in tools or []]
        self.remote_mcp_servers = remote_mcp_servers or []
        self.skills = skills or []
        if self.skills and not getattr(self.model, "supports_native_skills", False):
            skill_files = load_skill_files(self.skills)
            self.system_prompt = append_skill_prompt(self.system_prompt, skill_files)
            self.tools.append(build_get_skill_tool(skill_files))
            self.skills = []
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
            "agent.send user_message=%s history_size=%d tools=%s remote_mcp_servers=%s skills=%s",
            _preview(message),
            len(self.messages),
            [tool.name for tool in self.tools],
            [server.name for server in self.remote_mcp_servers],
            [skill.name for skill in self.skills],
        )

        for round_index in range(self.max_tool_rounds):
            logger.debug(
                "agent.model_request round=%d history_size=%d",
                round_index + 1,
                len(self.messages),
            )
            response = self._send_to_model()
            logger.debug(
                "agent.model_response round=%d text=%s tool_calls=%s shell_calls=%s",
                round_index + 1,
                _preview(response.text),
                [tool_call.name for tool_call in response.tool_calls],
                [shell_call.call_id for shell_call in response.shell_calls],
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
                shell_calls=response.shell_calls,
            )
            self.messages.append(assistant_message)

            if not response.tool_calls and not response.shell_calls:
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

            for shell_call in response.shell_calls:
                logger.debug(
                    "agent.shell_call id=%s commands=%s timeout_ms=%s",
                    shell_call.call_id,
                    _preview(shell_call.commands),
                    shell_call.timeout_ms,
                )
                shell_result = self._run_shell_call(shell_call)
                logger.debug(
                    "agent.shell_result id=%s outputs=%s",
                    shell_call.call_id,
                    _preview(shell_result.outputs),
                )
                self.messages.append(shell_result)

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
        if self.skills:
            model_request["skills"] = self.skills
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

    def _run_shell_call(self, shell_call: ShellCall) -> ShellResult:
        """Execute commands from a shell call.

        Args:
            shell_call: Shell call requested by the model.

        Returns:
            Shell result message for the next model request.
        """
        outputs = [
            self._run_shell_command(command, shell_call.timeout_ms)
            for command in shell_call.commands
        ]
        return ShellResult(
            call_id=shell_call.call_id,
            outputs=outputs,
            max_output_length=shell_call.max_output_length,
        )

    def _run_shell_command(
        self,
        command: list[str] | str,
        timeout_ms: int | None,
    ) -> ShellOutput:
        """Execute one shell command.

        Args:
            command: Command as argv list or shell-style string.
            timeout_ms: Optional timeout in milliseconds.

        Returns:
            Captured shell output.
        """
        argv = command if isinstance(command, list) else shlex.split(command)
        timeout = timeout_ms / 1000 if timeout_ms is not None else None
        try:
            result = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return ShellOutput(
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                timed_out=True,
            )
        except Exception as exc:
            return ShellOutput(
                stdout="",
                stderr=str(exc),
                exit_code=1,
            )

        return ShellOutput(
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.returncode,
        )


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
