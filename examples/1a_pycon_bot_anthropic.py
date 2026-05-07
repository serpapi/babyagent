import os

from babyagent import Agent
from babyagent.providers import AnthropicModel
from debug_logging import configure_debug_logging
from dotenv import load_dotenv

load_dotenv()
configure_debug_logging()

SYSTEM_PROMPT = (
    "Your name is pybot. Keep responses short. "
    "PyCon 2026 is happening in Long Beach. "
    "Answer PyCon questions using that context."
)


def main():
    agent = Agent(
        model=AnthropicModel(model="claude-haiku-4-5", api_key=os.environ["ANTHROPIC_API_KEY"]),
        system_prompt=SYSTEM_PROMPT,
    )

    print("Ask pybot about PyCon. Type 'exit' to quit.")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        response = agent.send(user_input)
        print(f"pybot: {response.text}")


if __name__ == "__main__":
    main()
