import os

from dotenv import load_dotenv
from ollama import chat

load_dotenv()

MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e4b")

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def main():
    messages = [{"role": "user", "content": "What is the weather in Paris?"}]

    response = chat(model=MODEL, messages=messages, tools=[WEATHER_TOOL], stream=False)
    messages.append(response.message)

    for tool_call in response.message.tool_calls or []:
        print(f"Model requested {tool_call.function.name} with {tool_call.function.arguments}")
        messages.append(
            {
                "role": "tool",
                "tool_name": tool_call.function.name,
                "content": "21 degree C.",
            }
        )

    final_response = chat(model=MODEL, messages=messages, tools=[WEATHER_TOOL], stream=False)
    print(final_response.message.content)


if __name__ == "__main__":
    main()
