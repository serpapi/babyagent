import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    print("Type 'exit' to quit.")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            break

        response = client.responses.create(
            model="gpt-5-mini",
            input=user_input,
        )

        print(f"Assistant: {response.output_text}")


if __name__ == "__main__":
    main()
