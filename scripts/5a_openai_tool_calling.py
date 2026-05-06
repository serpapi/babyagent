import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    messages = [{"role": "user", "content": input("Ask a weather search query: ")}]

    response = client.responses.create(model=MODEL, input=messages, tools=[WEATHER_TOOL])
    messages.extend(response.output)

    for item in response.output:
        if item.type != "function_call":
            continue

        args = json.loads(item.arguments)
        print(f"Model requested {item.name} with {args}")
        messages.append(
            {
                "type": "function_call_output",
                "call_id": item.call_id,
                "output": "21 degree C.",
            }
        )

    final_response = client.responses.create(model=MODEL, input=messages, tools=[WEATHER_TOOL])
    print(final_response.output_text)


if __name__ == "__main__":
    main()
