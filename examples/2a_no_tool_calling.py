import logging
import os

from babyagent import Agent
from babyagent.providers import AnthropicModel, OllamaModel, OpenAIModel
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.DEBUG)


def main():
    model = OpenAIModel(model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini"))
    # model = AnthropicModel(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"))
    # model = OllamaModel(model=os.getenv("OLLAMA_MODEL", "gemma4:e4b"))

    agent = Agent(
        model=model,
        system_prompt=(
            "Keep your answer concise."
        ),
    )

    print("Ask a question to the agent. Type 'exit' to quit.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break

        response = agent.send(user_input)
        print(f"Assistant: {response.text}")


if __name__ == "__main__":
    main()
