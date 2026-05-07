import json
import os
import subprocess
from pathlib import Path

from babyagent import Agent, Skill, tool
from babyagent.providers import AnthropicModel, OllamaModel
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
    "When the serpapi-web-search skill recommends SerpApi CLI commands, use the shell tool."
)


@tool(
    name="shell",
    description="Run one local shell command and return stdout, stderr, and exit code.",
)
def shell(command: str) -> str:
    result = subprocess.run(
        command,
        shell=True,
        executable="/bin/zsh",
        capture_output=True,
        text=True,
        check=False,
    )
    return json.dumps(
        {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.returncode,
        }
    )


def main():
    skill_path = Path(__file__).parent / "skills" / "serpapi-web-search"
    serpapi_skill = Skill(
        name="serpapi-web-search",
        description="Search current travel, hotel, flight, local, and web data with SerpApi.",
        path=str(skill_path),
    )

    model = AnthropicModel(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"))
    # model = OllamaModel(model=os.getenv("OLLAMA_MODEL", "gemma4:e4b"))

    agent = Agent(
        model=model,
        system_prompt=TRAVEL_SYSTEM_PROMPT,
        tools=[shell],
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
