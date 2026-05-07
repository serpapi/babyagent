# Install SerpApi CLI (https://github.com/serpapi/serpapi-cli) and run `serpapi login` before running

import os
import shlex
import subprocess
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
SKILL_PATH = Path(__file__).resolve().parents[1] / "examples" / "skills" / "serpapi-web-search"
MAX_SHELL_ROUNDS = 3
SHELL_TOKENS = {"if", "then", "else", "fi", "for", "while", "do", "done", "|", "&&", "||", ";"}


def preview(text, limit=500):
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def run_command(command):
    if isinstance(command, str):
        shell_command = command
        argv = shlex.split(command)
    else:
        shell_command = " ".join(command)
        argv = command

    uses_shell_syntax = any(token in SHELL_TOKENS for token in argv)
    if uses_shell_syntax:
        print(f"\n[script] Running shell script: {shell_command}")
        result = subprocess.run(
            shell_command,
            shell=True,
            executable="/bin/zsh",
            capture_output=True,
            text=True,
            check=False,
        )
    else:
        print(f"\n[script] Running shell command: {argv}")
        result = subprocess.run(argv, capture_output=True, text=True, check=False)
    print(f"[script] Command exit code: {result.returncode}")
    if result.stdout:
        print(f"[script] stdout:\n{preview(result.stdout)}")
    if result.stderr:
        print(f"[script] stderr:\n{preview(result.stderr)}")
    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "outcome": {"type": "exit", "exit_code": result.returncode},
    }


def run_shell_call(shell_call):
    print(f"\n[script] OpenAI requested shell call: {shell_call.call_id}")
    print(f"[script] Requested commands: {shell_call.action.commands}")
    outputs = [run_command(command) for command in shell_call.action.commands]
    output_item = {
        "type": "shell_call_output",
        "call_id": shell_call.call_id,
        "output": outputs,
    }
    if shell_call.action.max_output_length is not None:
        output_item["max_output_length"] = shell_call.action.max_output_length
    return output_item


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    messages = [
        {
            "role": "system",
            "content": (
                "You are a travel assistant."
            ),
        },
        {"role": "user", "content": input("Ask a travel planning question: ")},
    ]
    tools = [
        {
            "type": "shell",
            "environment": {
                "type": "local",
                "skills": [
                    {
                        "name": "serpapi-web-search",
                        "description": "Search current travel, hotel, flight, local, and web data with SerpApi.",
                        "path": str(SKILL_PATH),
                    }
                ],
            },
        }
    ]

    print(f"[script] Model: {MODEL}")
    print(f"[script] Skill path: {SKILL_PATH}")
    print("[script] Sending the first request to OpenAI with the shell skill.")

    for _ in range(MAX_SHELL_ROUNDS):
        response = client.responses.create(model=MODEL, input=messages, tools=tools)
        print("\n[script] Received OpenAI response.")
        messages.extend(response.output)

        shell_calls = [item for item in response.output if item.type == "shell_call"]
        if not shell_calls:
            print("[script] No shell calls requested. Final answer:")
            print(response.output_text)
            return

        print(f"[script] Shell calls requested: {len(shell_calls)}")
        for shell_call in shell_calls:
            messages.append(run_shell_call(shell_call))
            print(f"[script] Appended shell output for: {shell_call.call_id}")

        print("[script] Sending shell results back to OpenAI.")

    print("\n[script] Max shell rounds reached. Asking OpenAI for a final answer.")
    final_response = client.responses.create(model=MODEL, input=messages, tools=tools)
    print("[script] Final answer:")
    print(final_response.output_text)


if __name__ == "__main__":
    main()
