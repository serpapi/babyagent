import requests

green_color_start = "\033[32m"
yellow_color_start = "\033[33m"
color_end = "\033[0m"

REASONING_EFFORT = "low"
BASE_URL = "http://localhost:11434/v1"
MODEL = "gpt-oss:20b"


def call_ollama():
    prompt = "Rewrite this sentence: Hello PyCon!"

    endpoint = f"{BASE_URL.rstrip('/')}/chat/completions"
    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "reasoning_effort": REASONING_EFFORT
    }

    response = requests.post(endpoint, json=payload)
    response.raise_for_status()
    data = response.json()

    reasoning = data["choices"][0]["message"]["reasoning"]
    response = data["choices"][0]["message"]["content"]

    print(f"{green_color_start}Reasoning{color_end}: {reasoning}")  # Model's internal thought process

    print(f"{yellow_color_start}{"--" * 20}{color_end}")

    print(f"{green_color_start}Response:{color_end} {response}")  # Final output delivered to the user


def main():
    call_ollama()


if __name__ == "__main__":
    main()
