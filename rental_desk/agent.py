"""The agent loop — written by hand, no framework.

This is the whole idea of the project. An "agent" is this:

    1. Send the conversation + tool schemas to Claude.
    2. Look at `response.stop_reason`.
         "tool_use"  -> Claude wants a tool. Run it. Append the result. Go to 1.
         "end_turn"  -> Claude is finished talking. Stop.
    3. Print the final text.

That's it. Steps 1-3 are about forty lines below. Everything a framework adds on
top of this is convenience, not magic.

Two invariants you must not break, because the API rejects the request otherwise:

* Append `response.content` (the whole block list) as the assistant message —
  not just the text. It contains the `tool_use` blocks (and thinking blocks)
  that the next request needs in order to make sense.
* Every `tool_use` block must get exactly one `tool_result` block whose
  `tool_use_id` matches, and if Claude asked for several tools at once, all the
  results go back in ONE user message.
"""

from __future__ import annotations

import json
import os

import anthropic

from .pricing import Usage
from .tools import TOOLS, run_tool

FALLBACK_MODEL = "claude-opus-5"
FALLBACK_EFFORT = "medium"  # "low" is cheaper; "high" reasons harder


def default_model() -> str:
    # Read at call time, not import time, so a .env loaded by the CLI applies.
    return os.environ.get("RENTAL_DESK_MODEL", FALLBACK_MODEL)


def default_effort() -> str:
    return os.environ.get("RENTAL_DESK_EFFORT", FALLBACK_EFFORT)
MAX_TOKENS = 8000
MAX_TURNS = 12  # safety valve: stop a runaway tool loop

SYSTEM_PROMPT = """You are the front desk agent for a small apartment rental company in Cairo.

You have two tools: `search_listings` to look up inventory, and
`create_maintenance_ticket` to file a repair request.

Rules:
- Never invent listings, prices, or unit numbers. If you have not called
  `search_listings`, you do not know what is available.
- Prices are monthly rent in Egyptian pounds (EGP). "15k" means 15000.
- Before filing a maintenance ticket you need the unit number and the problem.
  Infer a sensible priority: no water, no power, gas leaks, or a flood are
  "urgent"; a broken AC or fridge is "high"; cosmetic issues are "low".
- If a tool returns an error, read it, fix the call or ask the user the one
  question you need. Do not apologise at length and do not retry the same
  failing call.
- Answer in short, plain sentences. Quote prices as "14,000 EGP/month".
"""


class RentalDeskAgent:
    """Holds the conversation and runs the loop."""

    def __init__(self, model: str | None = None, effort: str | None = None, verbose: bool = True):
        # No api_key argument: the SDK reads ANTHROPIC_API_KEY from the
        # environment (or an `ant auth login` profile).
        self.client = anthropic.Anthropic()
        self.model = model or default_model()
        self.effort = effort if effort is not None else default_effort()
        self.verbose = verbose
        self.messages: list[dict] = []   # the conversation, kept across turns
        self.session_usage = Usage()

    # ----------------------------------------------------------------- #

    def _call_claude(self) -> "anthropic.types.Message":
        kwargs = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=self.messages,
        )
        if self.effort:
            # `effort` tunes how much the model thinks. "low" is cheaper and
            # fine for routing; "high" is better at multi-step reasoning.
            kwargs["output_config"] = {"effort": self.effort}
        return self.client.messages.create(**kwargs)

    def _finish(self, text: str, request_usage: Usage) -> tuple[str, Usage]:
        """Single exit point. Every path bills into the session total.

        Tokens spent before a refusal or an API error were still billed, so they
        belong in the session total too — otherwise the figure printed at exit
        silently under-reports what you spent.
        """
        self.session_usage += request_usage
        return (text, request_usage)

    def send(self, user_input: str) -> tuple[str, Usage]:
        """Run one user request to completion. Returns (answer_text, usage)."""
        # Where this request's messages begin. On an API error we roll back to
        # exactly here, which is the only safe place to cut: anything after it
        # is a partial request — possibly an assistant `tool_use` whose
        # `tool_result` we never got to send.
        start = len(self.messages)
        self.messages.append({"role": "user", "content": user_input})
        request_usage = Usage()

        for turn in range(MAX_TURNS):
            try:
                response = self._call_claude()
            except anthropic.APIStatusError as exc:
                # An API-level failure is not recoverable by Claude: the turn is
                # over. Roll the conversation back to before this request so the
                # history stays valid — every tool_use answered by a tool_result.
                del self.messages[start:]
                return self._finish(f"[API error {exc.status_code}] {exc.message}", request_usage)
            except anthropic.APIConnectionError as exc:
                del self.messages[start:]
                return self._finish(f"[Connection error] {exc}", request_usage)

            request_usage += Usage.from_response(response)

            # INVARIANT 1: append the whole content list, not just the text.
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "refusal":
                detail = getattr(response, "stop_details", None)
                reason = getattr(detail, "explanation", None) or "no explanation given"
                return self._finish(f"[Claude declined this request: {reason}]", request_usage)

            if response.stop_reason != "tool_use":
                # "end_turn" (or max_tokens / stop_sequence) — Claude is done.
                text = "\n".join(b.text for b in response.content if b.type == "text").strip()
                if response.stop_reason == "max_tokens":
                    text += "\n[truncated: hit max_tokens]"
                return self._finish(text or "[no text in response]", request_usage)

            # Claude asked for one or more tools. Run them all.
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                if self.verbose:
                    print(f"  \033[2m-> {block.name}({json.dumps(block.input, ensure_ascii=False)})\033[0m")

                content, is_error = run_tool(block.name, block.input)
                request_usage.tool_calls.append(block.name + ("!" if is_error else ""))

                if self.verbose:
                    marker = "\033[31m<- error\033[0m" if is_error else "\033[2m<-\033[0m"
                    preview = content if len(content) < 160 else content[:157] + "..."
                    print(f"  {marker} \033[2m{preview}\033[0m")

                # INVARIANT 2: one tool_result per tool_use, ids must match.
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": content,
                    "is_error": is_error,   # this is what lets Claude recover
                })

            # All results go back in a single user message.
            self.messages.append({"role": "user", "content": tool_results})

        return self._finish(f"[gave up after {MAX_TURNS} tool turns]", request_usage)

    def reset(self) -> None:
        self.messages = []
