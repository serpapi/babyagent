import os

from babyagent import Agent, RemoteMCPServer
from babyagent.providers import AnthropicModel, OpenAIModel
from debug_logging import configure_debug_logging
from dotenv import load_dotenv

load_dotenv()
configure_debug_logging()

SHOPPING_SYSTEM_PROMPT = (
    "You are a shopping assistant for shopping and product price research. "
    "Only answer questions about products, prices, comparisons, availability, "
    "reviews, buying options, and shopping decisions. "
    "If the user asks about anything else, say you can only help with shopping "
    "and product price research. "
    "When comparing products, mention important tradeoffs and avoid inventing "
    "exact prices."
)


def main():
    serp_api_key = os.environ["SERP_API_KEY"]
    serpapi_server = RemoteMCPServer(
        name="serpapi",
        url=f"https://mcp.serpapi.com/{serp_api_key}/mcp",
    )

    model = OpenAIModel(model=os.getenv("OPENAI_MODEL", "gpt-5.4"))
    # model = AnthropicModel(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"))

    agent = Agent(
        model=model,
        system_prompt=SHOPPING_SYSTEM_PROMPT,
        remote_mcp_servers=[serpapi_server],
    )

    print("Ask a shopping question. Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        response = agent.send(user_input)
        print(f"Assistant: {response.text}")


if __name__ == "__main__":
    main()
