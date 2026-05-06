import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    history = []

    print("Type 'exit' to quit.")
    print("This keeps history by appending each user and assistant turn.")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            break

        history.append({"role": "user", "content": user_input})

        response = client.responses.create(
            model="gpt-5-mini",
            input=history,
        )

        assistant_text = response.output_text
        history.append({"role": "assistant", "content": assistant_text})

        print(f"Assistant: {assistant_text}")


if __name__ == "__main__":
    main()
