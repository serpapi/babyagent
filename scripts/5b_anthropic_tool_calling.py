import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


def main():
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    messages = [{"role": "user", "content": input("Ask a weather search query: ")}]

    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=messages,
        tools=[WEATHER_TOOL],
    )

    assistant_content = []
    tool_results = []
    for block in response.content:
        if block.type != "tool_use":
            continue

        print(f"Model requested {block.name} with {block.input}")
        assistant_content.append(
            {
                "type": "tool_use",
                "id": block.id,
                "name": block.name,
                "input": block.input,
            }
        )
        tool_results.append(
            {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": "21 degree C.",
            }
        )

    messages.append({"role": "assistant", "content": assistant_content})
    messages.append({"role": "user", "content": tool_results})

    final_response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=messages,
        tools=[WEATHER_TOOL],
    )
    print("".join(block.text for block in final_response.content if block.type == "text"))


if __name__ == "__main__":
    main()
