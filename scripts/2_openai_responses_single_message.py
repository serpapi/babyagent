import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    response = client.responses.create(
        model="gpt-5-mini",
        input="Say hello in one short sentence.",
    )

    print(response.output_text)


if __name__ == "__main__":
    main()
