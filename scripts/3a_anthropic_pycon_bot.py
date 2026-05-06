import os
from pprint import pprint

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

def ask_pycon_bot(question):
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": question,
            }
        ],
    )

    return message.content[0].text


def main():
    question = input("What is your PyCon question?: ")
    answer = ask_pycon_bot(question)

    pprint(answer)


if __name__ == "__main__":
    main()
