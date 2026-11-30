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
