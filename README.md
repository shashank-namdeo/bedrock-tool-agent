# Bedrock Tool Agent                                     

A minimal AI agent built on **Amazon Bedrock's Converse API** that can decide
when to call real tools — live weather lookup, arithmetic, unit conversion —
instead of guessing, and loops until it has a final answer.

This project demonstrates the core mechanic behind most production AI agents
(function/tool calling), implemented directly against the Bedrock API with
no extra framework, so the control flow is fully visible.
![Demo](assets/demo.gif)


```
User → Bedrock model → "I need a tool" → run tool locally →
send result back to model → repeat until final answer → User
```

## Example

```
You: What's the weather in Hyderabad, and what's 15% of 240?

  [tool call] get_weather({"city": "Hyderabad"})
  [tool result] Weather in Hyderabad, India: 33.2°C, humidity 58%, wind 11.4 km/h.
  [tool call] calculator({"expression": "240 * 0.15"})
  [tool result] 36.0

Agent: It's currently 33.2°C and humid in Hyderabad. 15% of 240 is 36.
```

## Setup

### 1. AWS prerequisites

- An AWS account with Bedrock **model access enabled** for at least one
  tool-capable model (Console → Bedrock → Model access). Amazon Nova and
  Anthropic Claude models both support tool use.
- An IAM user or role with permission to invoke Bedrock. Minimal policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["bedrock:InvokeModel", "bedrock:Converse", "bedrock:ConverseStream"],
      "Resource": "*"
    }
  ]
}
```

- Credentials configured locally, e.g. via `aws configure` or environment
  variables (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).

### 2. Project setup

```bash
git clone <your-repo-url>
cd bedrock-tool-agent
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
cp .env.example .env   # then edit .env with your region/model if needed
```

### 3. Run it

Interactive chat:
```bash
python agent.py
```

Scripted demo (good for a quick sanity check or recording a GIF):
```bash
python demo.py
```

## How the agent loop works (`agent.py`)

1. Send the user message + `toolConfig` (tool specs from `tools.py`) to
   `bedrock-runtime.converse()`.
2. If `stopReason == "tool_use"`, the model's response contains one or more
   `toolUse` blocks specifying which tool to call and with what arguments.
3. Execute the matching Python function locally, wrap the result as a
   `toolResult` block, and append it to the conversation as a new message.
4. Send the updated conversation back to the model. Repeat until
   `stopReason == "end_turn"` (a normal text answer) or a safety cap of
   6 rounds is hit.

## Adding a new tool

1. Write the function in `tools.py`.
2. Add a `toolSpec` entry to `TOOL_SPECS` describing its name, description,
   and JSON input schema (this is what the model reads to decide when to
   call it — be specific).
3. Register the function in `TOOL_FUNCTIONS`.

No changes to `agent.py` are needed — the loop is tool-agnostic.

## Cost notes

This project is cheap to run and learn with:
- Default model is **Amazon Nova Pro**, priced around $0.80 / $3.20 per
  million input/output tokens — a single conversation costs a fraction of
  a cent.
- Swap `BEDROCK_MODEL_ID` in `.env` to a Claude model for higher-quality
  tool-selection reasoning; expect roughly $3-$5 per million input tokens
  depending on the model tier.
- Set a budget alert in AWS Billing before experimenting extensively.

## Possible extensions

- Add a `web_search` tool (e.g. via a search API) for open-ended questions.
- Add a tool that queries a local SQLite database.
- Swap the CLI for a small Streamlit front end.
- Add retries/backoff around the `converse()` call for production robustness.
- Log each tool call to a file for auditability.

## License

MIT — use freely for learning or as a starting point for your own projects.
