import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class ToolDefinition:
    """Metadata and callable used to expose a Python function as a model tool."""

    name: str
    description: str
    function: Callable[..., Any]
    parameters: dict[str, Any]

    def call(self, arguments: dict[str, Any]) -> str:
        """Execute the tool function with JSON-style keyword arguments.

        Args:
            arguments: Keyword arguments to pass to the underlying function.

        Returns:
            Stringified function result, or a JSON error string if execution fails.
        """
        try:
            result = self.function(**arguments)
        except Exception as exc:
            return json.dumps({"error": str(exc)})
        return str(result)


def tool(name: str, description: str):
    """Decorate a Python function as a babyagent tool.

    Args:
        name: Tool name exposed to model providers.
        description: Natural-language tool description exposed to model providers.

    Returns:
        Decorator that attaches a ToolDefinition to the wrapped function.
    """
    def decorator(function: Callable[..., Any]):
        """Attach tool metadata to a function.

        Args:
            function: Python function to expose as a tool.

        Returns:
            The original function with a ``babyagent_tool`` attribute attached.
        """
        definition = ToolDefinition(
            name=name,
            description=description,
            function=function,
            parameters=_generate_tool_call_json_schema(function),
        )
        function.babyagent_tool = definition
        return function

    return decorator


def _generate_tool_call_json_schema(function: Callable[..., Any]) -> dict[str, Any]:
    """Build a JSON schema for a function signature.

    Args:
        function: Function whose parameters should be exposed to providers.

    Returns:
        JSON schema object describing accepted keyword arguments.
    """
    signature = inspect.signature(function)
    type_hints = get_type_hints(function)
    properties = {}
    required = []

    for parameter_name, parameter in signature.parameters.items():
        if parameter.kind not in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }:
            continue

        properties[parameter_name] = {
            "type": _python_type_to_json_schema_type(type_hints.get(parameter_name, str)),
        }
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _python_type_to_json_schema_type(annotation: Any) -> str:
    """Map a Python type annotation to a JSON schema type.

    Args:
        annotation: Python type annotation from a tool function.

    Returns:
        JSON schema scalar type name.
    """
    origin = get_origin(annotation)
    if origin is not None:
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            return _python_type_to_json_schema_type(args[0])

    if annotation is int:
        return "integer"
    if annotation is float:
        return "number"
    if annotation is bool:
        return "boolean"
    if annotation in [list, tuple]:
        return "array"
    if annotation is dict:
        return "object"
    return "string"
