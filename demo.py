"""
Non-interactive demo: runs a few example prompts through the agent so you
can quickly verify everything works, or record a demo GIF for your README.
"""

from agent import run_agent

EXAMPLE_PROMPTS = [
    "What's the weather like in Hyderabad right now?",
    "What is (245 * 12) - 380?",
    "Convert 100 km to miles.",
    "If it's 30 celsius in Mumbai, what's that in Fahrenheit, and what's 15% of 240?",
]

if __name__ == "__main__":
    for prompt in EXAMPLE_PROMPTS:
        print(f"\n{'='*60}\nUser: {prompt}")
        answer = run_agent(prompt)
        print(f"Agent: {answer}")
