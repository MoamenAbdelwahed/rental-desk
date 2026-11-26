"""Command-line front end.

  python -m rental_desk                      interactive REPL
  python -m rental_desk "find a 2-bed ..."   one request, then exit
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import anthropic

from .agent import RentalDeskAgent

BANNER = """\033[1mRental Desk\033[0m — a Claude agent with two tools.
Model: {model}   Type 'quit' to exit, 'reset' to clear the conversation.
Try: "find me a 2-bedroom under 15k in Nasr City"  /  "the AC in unit 3 is broken"
"""


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env loader so you don't need an extra dependency.

    Only sets variables that are not already in the environment — a real
    exported variable always wins.
    """
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _run(agent: RentalDeskAgent, text: str) -> None:
    answer, usage = agent.send(text)
    print(f"\n{answer}\n")
    print(f"\033[2m{usage.summary(agent.model)}\033[0m")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    load_dotenv()

    try:
        agent = RentalDeskAgent()
    except anthropic.AnthropicError as exc:
        print(f"Could not start: {exc}", file=sys.stderr)
        print("Set ANTHROPIC_API_KEY in your environment or .env file.", file=sys.stderr)
        return 1

    # One-shot mode: everything on the command line is the request.
    if argv:
        _run(agent, " ".join(argv))
        return 0

    print(BANNER.format(model=agent.model))
    while True:
        try:
            text = input("\033[1myou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {"quit", "exit", "q"}:
            break
        if text.lower() == "reset":
            agent.reset()
            print("\033[2mconversation cleared\033[0m")
            continue
        _run(agent, text)

    if agent.session_usage.api_calls:
        print(f"\033[2m{agent.session_usage.summary(agent.model, label='session total')}\033[0m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
