import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = "claude-haiku-4-5"
MCP_SERVER_URL = "https://mcp.deepwiki.com/mcp"


def main():
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": input("Ask about any Git repo: "),
            }
        ],
        mcp_servers=[
            {
                "type": "url",
                "url": MCP_SERVER_URL,
                "name": "deepwiki",
            }
        ],
        betas=["mcp-client-2025-04-04"],
    )

    for block in response.content:
        if block.type == "text":
            print(block.text)


if __name__ == "__main__":
    main()
