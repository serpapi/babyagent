import json
import os

import requests
from babyagent import Agent, tool
from babyagent.providers import AnthropicModel, OllamaModel, OpenAIModel
from debug_logging import configure_debug_logging
from dotenv import load_dotenv

load_dotenv()
configure_debug_logging()


@tool(
    name="web_search",
    description="Search Google and return compact organic search results.",
)
def web_search(query: str) -> str:
    import serpapi

    api_key = os.environ["SERP_API_KEY"]
    client = serpapi.Client(api_key=api_key)
    results = client.search({"engine": "google", "q": query})
    organic_results = results.get("organic_results", [])[:10]
    return json.dumps(
        [
            {
                "title": result.get("title"),
                "link": result.get("link"),
                "snippet": result.get("snippet"),
            }
            for result in organic_results
        ],
        indent=2,
    )


@tool(
    name="web_fetch",
    description="Fetch a URL and return a short plain-text excerpt.",
)
def web_fetch(url: str) -> str:
    response = requests.get(
        url,
        headers={"User-Agent": "babyagent-tool-calling-example/0.1"},
        timeout=20,
    )
    response.raise_for_status()
    return " ".join(response.text.split())[:4000]


def main():
    # model = OpenAIModel(model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini"))
    # model = AnthropicModel(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"))
    model = OllamaModel(model=os.getenv("OLLAMA_MODEL", "gemma4:e4b"))

    agent = Agent(
        model=model,
        tools=[web_search, web_fetch],
        system_prompt=(
            "Keep your final answer concise."
        ),
    )

    print("Ask a question that may need web search or fetch. Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        response = agent.send(user_input)
        print(f"Assistant: {response.text}")


if __name__ == "__main__":
    main()
