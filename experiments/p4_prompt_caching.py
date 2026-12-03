"""P4: does cache_control on tools + system actually save anything?

Sends the SAME request twice without caching, then twice with a cache breakpoint
at the end of the system prompt. The API renders the prefix as
tools -> system -> messages, so one breakpoint on system covers both.

    python experiments/p4_prompt_caching.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic

from rental_desk.agent import SYSTEM_PROMPT, default_model
from rental_desk.cli import load_dotenv
from rental_desk.pricing import PRICING
from rental_desk.tools import TOOLS

load_dotenv()
client = anthropic.Anthropic()
MODEL = default_model()
IN_RATE, OUT_RATE = PRICING[MODEL]

QUESTION = "Reply with the single word: ready"


def call(cached: bool):
    system = (
        [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}]
        if cached else SYSTEM_PROMPT
    )
    r = client.messages.create(
        model=MODEL, max_tokens=32, system=system, tools=TOOLS,
        messages=[{"role": "user", "content": QUESTION}],
    )
    u = r.usage
    return {
        "input": u.input_tokens,
        "write": getattr(u, "cache_creation_input_tokens", 0) or 0,
        "read": getattr(u, "cache_read_input_tokens", 0) or 0,
        "output": u.output_tokens,
    }


def cost(u) -> float:
    return (u["input"] * IN_RATE
            + u["write"] * IN_RATE * 1.25
            + u["read"] * IN_RATE * 0.1
            + u["output"] * OUT_RATE) / 1_000_000


runs = [("no cache, call 1", call(False)), ("no cache, call 2", call(False)),
        ("cached,   call 1", call(True)),  ("cached,   call 2", call(True))]

print(f"model: {MODEL}   input ${IN_RATE}/Mtok   output ${OUT_RATE}/Mtok\n")
print(f"{'':<18}{'input':>8}{'write':>8}{'read':>8}{'out':>6}{'cost':>12}")
for label, u in runs:
    print(f"{label:<18}{u['input']:>8}{u['write']:>8}{u['read']:>8}{u['output']:>6}{'$' + format(cost(u), '.5f'):>12}")

warm_uncached, warm_cached = runs[1][1], runs[3][1]
c_un, c_ca = cost(warm_uncached), cost(warm_cached)
print(f"\nsteady-state comparison (2nd call of each pair):")
print(f"  uncached: ${c_un:.5f}")
print(f"  cached:   ${c_ca:.5f}")
if c_un:
    print(f"  change:   {(c_ca - c_un) / c_un:+.1%}")
print(f"\ncache actually engaged: {'YES' if warm_cached['read'] else 'NO'}"
      f" (cache_read_input_tokens = {warm_cached['read']})")
