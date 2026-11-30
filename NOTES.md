# Notes

A learning log for this repo. Predictions are written **before** running
anything, and left unedited afterwards even when they turn out wrong — the gap
between the prediction and the result is the whole point.

---

## Round 1 — four predictions

Written 2026-11-30, before any code was touched. Baseline for the token numbers
is the follow-up turn from README example 2: **1,798 input tokens, 106 output**,
one API call, no tool call.

### P1. Send back only the text instead of `response.content` → ?

**Prediction:** HTTP 400 on the **second** API call, not the first. The first
call returns a `tool_use` block; if I store only the text, that block is gone
from the history, but my next message still contains a `tool_result` pointing at
its `tool_use_id`. The API should reject a `tool_result` whose `tool_use` doesn't
exist in the preceding assistant turn — something close to *"tool_result block(s)
provided when previous message does not contain any tool_use blocks"*.

A wrinkle I expect to hit first: when Claude asks for a tool it often returns
**no text block at all**, so `"\n".join(text blocks)` is `""`, and the API
rejects empty assistant content before it even gets to the `tool_result`
mismatch. So my real prediction is: **400, but possibly complaining about empty
content rather than the mismatch.** I'd call that a partially wrong prediction if
the mismatch error never appears.

It should *not* crash the REPL: `BadRequestError` subclasses `APIStatusError`,
which `send()` already catches, so I expect `[API error 400] ...` printed and the
request rolled back.

### P2. Split two tool results into two separate user messages → ?

**Prediction:** HTTP 400. I believe the API requires that **every** `tool_use`
block in an assistant turn is answered in the **immediately following** message.
Put result A in one user message and result B in the next, and the first message
leaves `toolu_b` unanswered — the same invariant `assert_history_is_sendable()`
checks, and the same class of failure as the rollback bug.

Confidence: lower than P1. The Anthropic docs describe splitting results as
something that "silently trains Claude to stop making parallel calls", and
*silently* implies it is accepted rather than rejected. If it turns out to be
accepted, my model of the rule is wrong, and the real cost is behavioural
(fewer parallel calls later) rather than a hard error.

### P3. How many of the 1,798 input tokens are just system prompt + tool schemas → ?

**Prediction: ~900 tokens, i.e. roughly half.** Breakdown I expect:

| Part | Guess |
|---|---|
| System prompt (~250 words of rules) | ~330 |
| `search_listings` schema (8 properties, all described) | ~380 |
| `create_maintenance_ticket` schema (3 properties) | ~170 |
| Envelope overhead | ~20 |
| **Total fixed prefix** | **~900** |

Which would mean the fixed prefix costs as much as the entire conversation did,
and is re-sent on every single call. Measurable exactly with
`client.messages.count_tokens`, so this one is either right or it isn't.

### P4. With `cache_control` on tools + system, what changes on the second call → ?

**Prediction: nothing at all, and that's the interesting part.** The mechanical
answer is "first call reports `cache_creation_input_tokens ≈ 900`, second call
reports `cache_read_input_tokens ≈ 900` priced at 10%".

But Opus has a **minimum cacheable prefix of 1024 tokens**, and P3 puts the
prefix at ~900. Under the minimum, the API doesn't error — it just silently
doesn't cache, and `cache_read_input_tokens` stays `0` forever. So I predict the
naive attempt **appears to do nothing**, and the fix is to get the prefix over
1024 tokens (more tools, more system prompt) rather than to change the
`cache_control` placement.

If P3 comes in above ~1024, P4 flips: caching should work, and the saving on the
cached portion should be about 90%.

---

## Round 1 — results

Run on branch `experiment/break-the-loop`, Opus 5, against the live API.
Predictions above are unedited.

### E1. Store only the text instead of `response.content` — **prediction right**

The change:

```python
only_text = "\n".join(b.text for b in response.content if b.type == "text")
self.messages.append({"role": "assistant", "content": only_text})
```

```
$ python -m rental_desk "find me a 2-bedroom under 15k in Nasr City"

  [exp1] storing text only: "I'll check what's available."
  -> search_listings({"area": "Nasr City", "rooms": 2, "max_price": 15000})
  <- {"match_count": 2, "returned": 2, ...

[API error 400] Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error',
'message': 'messages.2.content.0: unexpected `tool_use_id` found in `tool_result` blocks:
toolu_01PC3mQmZfHUyn5X8Bv711Qo. Each `tool_result` block must have a corresponding `tool_use`
block in the previous message.'}, 'request_id': 'req_011ChZGz8uGy8esE6xUnPugu'}

[this request] api calls: 1 · in 1,283 · out 108 · total 1,391 tokens · est. cost $0.00911
```

Right on the main claim: 400, on the second call, complaining that the
`tool_result` has no corresponding `tool_use`. **Why:** the text is the only part
of the response a human reads, but the `tool_use` block is the only part the
*protocol* needs. Storing the readable half keeps the conversation looking fine
to a human and structurally broken to the API.

**The wrinkle I predicted did not happen, and I could not force it.** I expected
an empty-content error when Claude returns no text block, but Opus 5 emitted a
preamble on every attempt — `"I'll check what's available."`, then
`"I'll file that now."` on a second run. So the empty-assistant-content case
stays **unverified**; I saw the mismatch error both times. Noting it as open
rather than claiming it.

**Unpredicted finding, and the more useful one:** `MT-0003` is in
`data/tickets.jsonl`. The ticket tool ran, wrote to disk, and *then* the request
failed and the conversation was rolled back. **Rolling back `self.messages` does
not roll back what the tools did.** The repo's own rollback fix only restores
conversational consistency — the side effects are already out in the world. A
real desk would need idempotency keys or a ticket status of `pending` until the
turn completes. Worth a round 2.

### E2. Split two tool results into two separate user messages — **prediction wrong**

```python
for single in tool_results:
    self.messages.append({"role": "user", "content": [single]})
```

```
$ python -m rental_desk "compare what you have in Maadi versus Zamalek"

  -> search_listings({"area": "Maadi"})
  <- {"match_count": 2, ...
  -> search_listings({"area": "Zamalek"})
  <- {"match_count": 2, ...
  [exp2] splitting 2 result(s) into 2 separate user message(s)

Two available in each area.
**Maadi** (cheaper) — Unit 6 9,000 EGP/month · Unit 4 16,500 EGP/month
**Zamalek** (bigger, pricier) — Unit 7 28,000 EGP/month · Unit 8 45,000 EGP/month
...

[this request] api calls: 2 · in 3,282 · out 494 · total 3,776 tokens · est. cost $0.02876
```

**No error. It just worked.** My model of the rule was wrong. I had read
"every `tool_use` must be answered in the *immediately following* message" as
one-message-strict; the API actually accepts the results spread over
**consecutive user messages**. The docs' word *silently* was the clue I talked
myself out of.

So I pushed until it did break — answer only the first `tool_use`, drop the second:

```
  [exp2b] dropping 1 result(s) entirely

[API error 400] Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error',
'message': 'messages.2: `tool_use` ids were found without `tool_result` blocks immediately
after: toolu_019oxwJpsaRAC4Q8n46nykgS. Each `tool_use` block must have a corresponding
`tool_result` block in the next message.'}, 'request_id': 'req_011ChZH5azZ95c1ys2eHQFkK'}
```

**The actual rule, measured:** every `tool_use` id must be answered *before the
next assistant turn*. How many user messages you use to do it is not checked.
Note the error text says "immediately after" and "in the next message" — which is
what misled me, and is **not** what the API enforces. The error message describes
a stricter rule than the server applies.

Two consequences:

1. **`assert_history_is_sendable()` in `tests/test_agent_loop.py` encodes my wrong
   rule.** It demands all results in the single next message. That is stricter
   than the API. It still passes, because this repo's loop sends one message — but
   it would reject a valid history. It is now a test of *this repo's convention*,
   not of the API's rule, and it's commented as such.
2. **Splitting costs you nothing structurally, so the real cost is behavioural** —
   it teaches Claude across turns to stop requesting parallel calls. That is a
   much nastier bug than a 400: a 400 is loud and immediate, a slow drift toward
   serial tool calls is invisible and shows up only as a rising bill.

### Scoreboard

| | Prediction | Outcome |
|---|---|---|
| P1 | 400, `tool_result` without `tool_use`, on the 2nd call | **Right** (wrinkle unverified) |
| P2 | 400, unanswered `tool_use` when results are split | **Wrong** — accepted; breaks only when a result is *missing* |
| P3 | ~900 tokens of fixed prefix | not yet run |
| P4 | silently no caching, prefix under the 1024 minimum | not yet run |

Cost of round 1: 5 live runs, ~$0.065.

**What I actually learned:** the loop has two different kinds of rule. One is
structural and the API screams about it immediately (E1, E2b). The other is
behavioural, accepted silently, and only shows up in the bill (E2). The first
kind teaches you fast. The second kind is what a framework would have quietly
got right for me, and the reason to read the docs sentence I skimmed past.
