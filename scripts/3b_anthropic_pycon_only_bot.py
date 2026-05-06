import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()


MODEL = "claude-haiku-4-5"
SYSTEM_PROMPT = (
    "You are PyCon Bot. Answer only questions related to PyCon, Python conferences, "
    "Python talks, workshops, schedules, speakers, travel for PyCon, and conference "
    "participation. If the question is not related to PyCon, politely say you can "
    "only answer PyCon-related questions."
)


def ask_pycon_bot(question):
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    message = client.messages.create(
        model=MODEL,
        system=SYSTEM_PROMPT,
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

    print(answer)


if __name__ == "__main__":
    main()
