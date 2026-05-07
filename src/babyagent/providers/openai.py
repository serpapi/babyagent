import json
from babyagent.dataclasses import (
    AssistantMessage,
    MCPEvent,
    Message,
    ModelResponse,
    ShellCall,
    ShellOutput,
    ShellResult,
    ToolCall,
    ToolResult,
)
from babyagent.mcp import RemoteMCPServer
from babyagent.model import ModelBase
from babyagent.skills import Skill
from babyagent.tools import ToolDefinition


class OpenAIModel(ModelBase):
    """OpenAI Responses API provider."""

    supports_native_skills = True

    def __init__(
        self,
        model: str = "gpt-5-mini",
        api_key: str | None = None,
    ):
        """Initialize an OpenAI model provider.

        Args:
            model: OpenAI model name to use.
            api_key: Optional OpenAI API key. If omitted, the OpenAI client
                reads its usual environment configuration.

        Raises:
            ImportError: If the OpenAI Python package is not installed.
        """
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI support requires the optional dependency: "
                "install with `babyagent[openai]`."
            ) from exc

        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key

        self.client = OpenAI(**client_kwargs)
        self.model = model

    def _build_request(
        self,
        messages: list[Message],
        system_prompt: str | None,
        tools: list[ToolDefinition],
        remote_mcp_servers: list[RemoteMCPServer],
        skills: list[Skill],
    ) -> dict:
        """Build an OpenAI Responses API request.

        Args:
            messages: Conversation history to serialize.
            system_prompt: Optional system instruction.
            tools: Tool definitions available for this request.
            remote_mcp_servers: Remote MCP servers available for this request.
            skills: Local skill folders available for this request.

        Returns:
            Request dictionary for ``client.responses.create``.
        """
        input_messages = self._format_messages(messages)
        if system_prompt is not None:
            input_messages = [
                {"role": "system", "content": system_prompt},
                *input_messages,
            ]

        request = {
            "model": self.model,
            "input": input_messages,
        }
        provider_tools = [
            *self._format_tools(tools),
            *self._format_remote_mcp_servers(remote_mcp_servers),
            *self._format_skills(skills),
        ]
        if provider_tools:
            request["tools"] = provider_tools
        return request

    def _send_request(self, request: dict):
        """Send a request to the OpenAI Responses API.

        Args:
            request: Request dictionary for ``client.responses.create``.

        Returns:
            Raw OpenAI response object.
        """
        return self.client.responses.create(**request)

    def _parse_response(self, response) -> ModelResponse:
        """Parse an OpenAI response into a normalized response.

        Args:
            response: Raw OpenAI response object.

        Returns:
            Normalized model response.
        """
        return ModelResponse(
            text=response.output_text,
            tool_calls=self._parse_tool_calls(response.output),
            shell_calls=self._parse_shell_calls(response.output),
            mcp_events=self._parse_mcp_events(response.output),
        )

    def _format_messages(self, messages: list[Message]) -> list[dict[str, object]]:
        """Format babyagent messages as OpenAI Responses input items.

        Args:
            messages: Conversation messages to serialize.

        Returns:
            OpenAI input items.
        """
        input_items = []
        for message in messages:
            if isinstance(message, ShellResult):
                item = {
                    "type": "shell_call_output",
                    "call_id": message.call_id,
                    "output": [
                        self._format_shell_output(output)
                        for output in message.outputs
                    ],
                }
                if message.max_output_length is not None:
                    item["max_output_length"] = message.max_output_length
                input_items.append(item)
                continue

            if isinstance(message, ToolResult):
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": message.content,
                    }
                )
                continue

            if isinstance(message, AssistantMessage) and message.tool_calls:
                if message.content:
                    input_items.append({"role": "assistant", "content": message.content})
                for tool_call in message.tool_calls:
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call.id,
                            "name": tool_call.name,
                            "arguments": json.dumps(tool_call.arguments),
                        }
                    )
                continue

            if isinstance(message, AssistantMessage) and message.shell_calls:
                if message.content:
                    input_items.append({"role": "assistant", "content": message.content})
                for shell_call in message.shell_calls:
                    input_items.append(self._format_shell_call(shell_call))
                continue

            input_items.append({"role": message.role, "content": message.content})

        return input_items

    def _format_shell_call(self, shell_call: ShellCall) -> dict[str, object]:
        """Format a shell call as an OpenAI Responses input item.

        Args:
            shell_call: Shell call to serialize.

        Returns:
            OpenAI shell call input item.
        """
        action = {"commands": shell_call.commands}
        if shell_call.timeout_ms is not None:
            action["timeout_ms"] = shell_call.timeout_ms
        if shell_call.max_output_length is not None:
            action["max_output_length"] = shell_call.max_output_length

        item = {
            "type": "shell_call",
            "call_id": shell_call.call_id,
            "action": action,
        }
        if shell_call.id is not None:
            item["id"] = shell_call.id
        if shell_call.status is not None:
            item["status"] = shell_call.status
        return item

    def _format_shell_output(self, output: ShellOutput) -> dict[str, object]:
        """Format shell command output for OpenAI.

        Args:
            output: Shell command output.

        Returns:
            OpenAI shell output chunk.
        """
        if output.timed_out:
            outcome = {"type": "timeout"}
        else:
            outcome = {
                "type": "exit",
                "exit_code": output.exit_code if output.exit_code is not None else 1,
            }

        return {
            "stdout": output.stdout,
            "stderr": output.stderr,
            "outcome": outcome,
        }

    def _format_tools(self, tools: list[ToolDefinition]) -> list[dict[str, object]]:
        """Format tool definitions for OpenAI function calling.

        Args:
            tools: Tool definitions to expose to OpenAI.

        Returns:
            OpenAI function tool definitions.
        """
        return [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for tool in tools
        ]

    def _format_remote_mcp_servers(
        self,
        remote_mcp_servers: list[RemoteMCPServer],
    ) -> list[dict[str, object]]:
        """Format remote MCP servers for the OpenAI Responses API.

        Args:
            remote_mcp_servers: Remote MCP servers to expose to OpenAI.

        Returns:
            OpenAI MCP tool definitions.
        """
        return [
            {
                "type": "mcp",
                "server_label": server.name,
                "server_url": server.url,
                "require_approval": "never",
            }
            for server in remote_mcp_servers
        ]

    def _format_skills(self, skills: list[Skill]) -> list[dict[str, object]]:
        """Format local skills for the OpenAI shell tool.

        Args:
            skills: Local skill folders to expose to OpenAI.

        Returns:
            OpenAI shell tool definition, or an empty list when no skills exist.
        """
        if not skills:
            return []

        return [
            {
                "type": "shell",
                "environment": {
                    "type": "local",
                    "skills": [
                        {
                            "name": skill.name,
                            "description": skill.description,
                            "path": skill.path,
                        }
                        for skill in skills
                    ],
                },
            }
        ]

    def _parse_tool_calls(self, output: list[object]) -> list[ToolCall]:
        """Parse OpenAI function call output items.

        Args:
            output: OpenAI response output items.

        Returns:
            Tool calls requested by the model.
        """
        tool_calls = []
        for item in output:
            if item.type != "function_call":
                continue

            arguments = item.arguments or "{}"
            if isinstance(arguments, str):
                arguments = json.loads(arguments)

            tool_calls.append(
                ToolCall(
                    id=item.call_id,
                    name=item.name,
                    arguments=arguments,
                )
            )
        return tool_calls

    def _parse_shell_calls(self, output: list[object]) -> list[ShellCall]:
        """Parse OpenAI shell call output items.

        Args:
            output: OpenAI response output items.

        Returns:
            Shell calls requested by the model.
        """
        shell_calls = []
        for item in output:
            if item.type != "shell_call":
                continue

            action = item.action
            shell_calls.append(
                ShellCall(
                    id=item.id,
                    call_id=item.call_id,
                    commands=action.commands,
                    timeout_ms=action.timeout_ms,
                    max_output_length=action.max_output_length,
                    status=item.status,
                )
            )
        return shell_calls

    def _parse_mcp_events(self, output: list[object]) -> list[MCPEvent]:
        """Parse OpenAI remote MCP output items.

        Args:
            output: OpenAI response output items.

        Returns:
            Remote MCP events returned by OpenAI.
        """
        mcp_events = []
        for item in output:
            if item.type == "mcp_list_tools":
                mcp_events.append(
                    MCPEvent(
                        type=item.type,
                        id=item.id,
                        server_name=item.server_label,
                        tool_names=[tool.name for tool in item.tools],
                        error=str(item.error) if item.error is not None else None,
                    )
                )
                continue

            if item.type == "mcp_call":
                arguments = item.arguments or "{}"
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)

                mcp_events.append(
                    MCPEvent(
                        type=item.type,
                        id=item.id,
                        server_name=item.server_label,
                        tool_name=item.name,
                        arguments=arguments,
                        output=item.output,
                        status=item.status,
                        error=str(item.error) if item.error is not None else None,
                    )
                )

        return mcp_events
