from dataclasses import dataclass


@dataclass(frozen=True)
class RemoteMCPServer:
    """Remote MCP server exposed to model providers.

    Attributes:
        name: Short server name used by providers.
        url: Public HTTPS MCP server URL.
    """

    name: str
    url: str

