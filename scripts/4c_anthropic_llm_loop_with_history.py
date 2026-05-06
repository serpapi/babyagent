import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()


def main():
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    history = []

    print("Type 'exit' to quit.")
    print("This keeps history by appending each user and assistant turn.")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            break

        history.append({"role": "user", "content": user_input})

        message = client.messages.create(
            model="claude-haiku-4-5",
            max_tokens=1024,
            messages=history,
        )

        assistant_text = message.content[0].text
        history.append({"role": "assistant", "content": assistant_text})

        print(f"Assistant: {assistant_text}")


if __name__ == "__main__":
    main()
