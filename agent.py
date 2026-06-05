import json
import shlex
import subprocess
from typing import Dict, Any, List

from ollama import chat
from ddgs import DDGS


MODEL = "qwen3:8b"


def web_search(query: str, max_results: int = 5) -> str:
    """
    Search the web and return concise search results.
    """
    max_results = min(max_results, 8)

    results = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=max_results):
            results.append(
                {
                    "title": item.get("title"),
                    "url": item.get("href") or item.get("url"),
                    "snippet": item.get("body"),
                }
            )

    if not results:
        return "No search results found."

    return json.dumps(results, ensure_ascii=False, indent=2)


def run_cli(command: str) -> str:
    """
    Run a safe local CLI command.
    This is intentionally restricted.
    """

    allowed_prefixes = [
        "pwd",
        "ls",
        "cat",
        "head",
        "tail",
        "grep",
        "find",
        "git status",
        "git diff",
        "git log",
        "python --version",
        "python3 --version",
        "node --version",
        "npm --version",
        "ollama list",
        "ollama ps",
    ]

    command = command.strip()

    if not any(command == p or command.startswith(p + " ") for p in allowed_prefixes):
        return (
            "Command blocked for safety. "
            "Allowed examples: ls, pwd, cat, grep, find, git status, git diff, ollama list."
        )

    try:
        args = shlex.split(command)

        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=10,
            cwd=".",
        )

        output = completed.stdout.strip()
        error = completed.stderr.strip()

        if completed.returncode != 0:
            return f"Command failed with code {completed.returncode}\nSTDERR:\n{error}"

        return output or "(command completed with no output)"

    except subprocess.TimeoutExpired:
        return "Command timed out."
    except Exception as e:
        return f"Command error: {str(e)}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for recent or external information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of search results.",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cli",
            "description": "Run a restricted local shell command for file/project inspection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The local CLI command to run.",
                    }
                },
                "required": ["command"],
            },
        },
    },
]


AVAILABLE_FUNCTIONS = {
    "web_search": web_search,
    "run_cli": run_cli,
}


SYSTEM_PROMPT = """
You are a local CLI agent running on the user's Mac.

You can use tools:
- web_search: use this for current, external, or web-based information.
- run_cli: use this to inspect local files and safe CLI outputs.

Rules:
- Do not invent command outputs.
- Use web_search when the user asks for latest/current information.
- Use run_cli only when local inspection is needed.
- Be concise.
- Explain what you did after using tools.
"""


def call_model(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    return chat(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        options={
            "temperature": 0.2,
            "num_ctx": 8192,
        },
    )


def run_agent(user_input: str) -> str:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": user_input,
        },
    ]

    # 最多允许连续 tool 调用 5 轮，防止死循环
    for _ in range(5):
        response = call_model(messages)
        message = response["message"]
        messages.append(message)

        tool_calls = message.get("tool_calls")

        if not tool_calls:
            return message.get("content", "")

        for tool_call in tool_calls:
            function_name = tool_call["function"]["name"]
            arguments = tool_call["function"].get("arguments", {})

            if function_name not in AVAILABLE_FUNCTIONS:
                tool_result = f"Unknown tool: {function_name}"
            else:
                try:
                    tool_result = AVAILABLE_FUNCTIONS[function_name](**arguments)
                except Exception as e:
                    tool_result = f"Tool error: {str(e)}"

            messages.append(
                {
                    "role": "tool",
                    "name": function_name,
                    "content": str(tool_result),
                }
            )

    return "Stopped: too many tool calls."


def main():
    print("Local Agent using Ollama + qwen3:8b")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("you> ").strip()

        if user_input.lower() in {"exit", "quit", "q"}:
            break

        if not user_input:
            continue

        answer = run_agent(user_input)
        print(f"\nagent> {answer}\n")


if __name__ == "__main__":
    main()