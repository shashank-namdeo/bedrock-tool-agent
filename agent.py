"""
A minimal tool-calling agent built on Amazon Bedrock's Converse API.

How it works
------------
1. We send the user's message to a Bedrock model along with a list of
   available "tools" (toolConfig).
2. If the model decides it needs a tool, it responds with stopReason
   "tool_use" instead of a final answer.
3. We execute the requested tool locally and send the result back to
   the model as a "toolResult" message.
4. We repeat until the model responds with a normal text answer
   (stopReason "end_turn").

This mirrors how most production agent frameworks work under the hood,
just without the extra abstraction layers.
"""

import os
import json
import boto3
from dotenv import load_dotenv

from tools import TOOL_SPECS, TOOL_FUNCTIONS

load_dotenv()

MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "us.amazon.nova-pro-v1:0")
REGION = os.getenv("AWS_REGION", "us-east-1")
MAX_TOOL_ROUNDS = 6  # safety cap to avoid infinite tool-calling loops

SYSTEM_PROMPT = [
    {
        "text": (
            "You are a helpful assistant with access to tools for weather, "
            "arithmetic, and unit conversion. Use a tool whenever it would "
            "give a more accurate answer than guessing. If no tool is "
            "needed, answer directly. Keep answers concise."
        )
    }
]


def run_agent(user_message: str, verbose: bool = True) -> str:
    """Run the agent loop for a single user message and return the final
    text answer."""
    client = boto3.client("bedrock-runtime", region_name=REGION)

    messages = [{"role": "user", "content": [{"text": user_message}]}]

    for round_num in range(MAX_TOOL_ROUNDS):
        response = client.converse(
            modelId=MODEL_ID,
            system=SYSTEM_PROMPT,
            messages=messages,
            toolConfig={"tools": TOOL_SPECS},
            inferenceConfig={"maxTokens": 1000, "temperature": 0.2},
        )

        output_message = response["output"]["message"]
        messages.append(output_message)
        stop_reason = response["stopReason"]

        if stop_reason != "tool_use":
            # Model gave a final answer
            return "".join(
                block["text"] for block in output_message["content"] if "text" in block
            )

        # Model wants to call one or more tools
        tool_result_blocks = []
        for block in output_message["content"]:
            if "toolUse" not in block:
                continue
            tool_use = block["toolUse"]
            tool_name = tool_use["name"]
            tool_input = tool_use["input"]
            tool_use_id = tool_use["toolUseId"]

            if verbose:
                print(f"  [tool call] {tool_name}({json.dumps(tool_input)})")

            if tool_name in TOOL_FUNCTIONS:
                try:
                    result_text = TOOL_FUNCTIONS[tool_name](tool_input)
                except Exception as e:
                    result_text = f"Tool '{tool_name}' raised an error: {e}"
            else:
                result_text = f"Unknown tool '{tool_name}'."

            if verbose:
                print(f"  [tool result] {result_text}")

            tool_result_blocks.append(
                {
                    "toolResult": {
                        "toolUseId": tool_use_id,
                        "content": [{"text": str(result_text)}],
                    }
                }
            )

        # Feed tool results back to the model as a user turn
        messages.append({"role": "user", "content": tool_result_blocks})

    return "Reached max tool-call rounds without a final answer."


def main():
    print(f"Bedrock Tool Agent (model: {MODEL_ID}) — type 'exit' to quit\n")
    while True:
        user_message = input("You: ").strip()
        if user_message.lower() in {"exit", "quit"}:
            break
        if not user_message:
            continue
        answer = run_agent(user_message)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
