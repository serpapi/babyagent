# Install SerpApi CLI (https://github.com/serpapi/serpapi-cli) and run `serpapi login` before running
import os
from pathlib import Path

from babyagent import Agent, Skill
from babyagent.providers import OpenAIModel
from debug_logging import configure_debug_logging
from dotenv import load_dotenv

load_dotenv()
configure_debug_logging()

TRAVEL_SYSTEM_PROMPT = (
    "You are a travel assistant. Only answer travel planning questions, "
    "including destinations, flights, hotels, local transportation, budgets, "
    "itineraries, attractions, restaurants, and travel tradeoffs. "
    "If the user asks about anything else, say you can only help with travel planning. "
    "Use current information when prices, availability, or local details matter. "
)


def main():
    skill_path = Path(__file__).parent / "skills" / "serpapi-web-search"
    serpapi_skill = Skill(
        name="serpapi-web-search",
        description="Search current travel, hotel, flight, local, and web data with SerpApi.",
        path=str(skill_path),
    )

    model = OpenAIModel(model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini"))

    agent = Agent(
        model=model,
        system_prompt=TRAVEL_SYSTEM_PROMPT,
        skills=[serpapi_skill],
    )

    print("Ask a travel planning question. Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        response = agent.send(user_input)
        print(f"Assistant: {response.text}")


if __name__ == "__main__":
    main()
