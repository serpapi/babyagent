import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = "gpt-5.4-mini"
MCP_SERVER_URL = "https://mcp.deepwiki.com/mcp"


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    response = client.responses.create(
        model=MODEL,
        input=input("Ask about any Git repo: "),
        tools=[
            {
                "type": "mcp",
                "server_label": "deepwiki",
                "server_description": "Deepwiki MCP server.",
                "server_url": MCP_SERVER_URL,
                "require_approval": "never",
            }
        ],
    )

    print(response.output_text)


if __name__ == "__main__":
    main()
