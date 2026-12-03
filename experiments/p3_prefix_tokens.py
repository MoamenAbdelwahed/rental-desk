"""P3: how much of every request is the fixed prefix (system prompt + tool schemas)?

Uses client.messages.count_tokens, which is free and does not generate anything.
Measures by subtraction: count with each part present, then diff.

    python experiments/p3_prefix_tokens.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from anywhere

import anthropic

from rental_desk.agent import SYSTEM_PROMPT, default_model
from rental_desk.cli import load_dotenv
from rental_desk.tools import TOOLS

load_dotenv()
client = anthropic.Anthropic()
MODEL = default_model()

TINY = [{"role": "user", "content": "x"}]   # smallest legal message


def count(**kwargs) -> int:
    return client.messages.count_tokens(model=MODEL, messages=TINY, **kwargs).input_tokens


envelope = count()                                  # just "x" + request overhead
system_only = count(system=SYSTEM_PROMPT)
tools_only = count(tools=TOOLS)
both = count(system=SYSTEM_PROMPT, tools=TOOLS)

system_cost = system_only - envelope
tools_cost = tools_only - envelope
prefix = both - envelope

# Per-tool breakdown
per_tool = {}
for tool in TOOLS:
    per_tool[tool["name"]] = count(tools=[tool]) - envelope

print(f"model: {MODEL}\n")
print(f"{'envelope (bare 1-char message)':<46}{envelope:>7}")
print(f"{'system prompt alone':<46}{system_cost:>7}")
print(f"{'both tool schemas alone':<46}{tools_cost:>7}")
for name, n in per_tool.items():
    print(f"{'    ' + name:<46}{n:>7}")
print(f"{'-' * 53}")
print(f"{'FIXED PREFIX (system + tools)':<46}{prefix:>7}")
print()

MIN_CACHEABLE = 1024
print(f"minimum cacheable prefix on Opus: {MIN_CACHEABLE}")
if prefix < MIN_CACHEABLE:
    print(f"-> prefix is {MIN_CACHEABLE - prefix} tokens SHORT. Caching should silently do nothing.")
else:
    print(f"-> prefix is {prefix - MIN_CACHEABLE} tokens OVER. Caching should work.")

# What share of a real follow-up turn was fixed prefix?
BASELINE_FOLLOWUP = 1798   # README example 2, second turn
print(f"\nshare of the 1,798-token follow-up turn that was fixed prefix: "
      f"{prefix / BASELINE_FOLLOWUP:.0%}")
