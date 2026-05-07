import logging
import re


SERPAPI_MCP_URL_PATTERN = re.compile(
    r"(https://mcp\.serpapi\.com/)[^/\s]+(/mcp)"
)


class RedactingFormatter(logging.Formatter):
    """Logging formatter that redacts secrets from demo logs."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record with secret values redacted."""
        return _redact_secrets(super().format(record))


def configure_debug_logging(filename: str = "agent.log") -> None:
    """Write debug logs to a fresh file with MCP secrets redacted."""
    handler = logging.FileHandler(filename, mode="w")
    handler.setFormatter(
        RedactingFormatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(handler)


def _redact_secrets(text: str) -> str:
    """Redact known secret-bearing values from log text."""
    return SERPAPI_MCP_URL_PATTERN.sub(r"\1<redacted>\2", text)

