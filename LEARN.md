# LEARN.md — what we built, explained from zero

This is a teaching walkthrough of this repo, written for someone who has not
built an LLM app before. `README.md` tells a stranger how to *run* the thing.
This file explains *why every piece exists*. Read it with the code open.

---

## 1. The one idea you need first

When people say "AI agent", it sounds like a product you install. It isn't.
An agent is a **loop you write**, and it rests on a single mechanical fact:

> **Claude cannot run your code. It can only ask you to run it.**

That's the whole thing. Claude is a text API. You send it messages, it sends
text back. It has no filesystem, no network, no ability to execute a function.

So "tool calling" is a polite protocol built on top of that limitation:

1. You describe your functions to Claude as **JSON schemas** (name, what it
   does, what arguments it takes).
2. Claude reads a user's request and replies: *"I'd like you to run
   `search_listings` with `{"area": "Nasr City", "max_price": 15000}`."*
   That reply is structured data, not prose.
3. **You** run the function on your own machine. Claude is not involved.
4. You send the result back as a new message.
5. Claude reads the result and writes the human answer.

Steps 2–4 can repeat as many times as needed. That repetition is the loop.
That loop is the agent. Everything else in this repo is detail.

```
        YOUR MACHINE                              ANTHROPIC'S SERVERS
   ┌──────────────────────┐                      ┌────────────────────┐
   │ "find a 2-bed under  │ ───── messages ────> │                    │
   │  15k in Nasr City"   │       + schemas      │      Claude        │
   │                      │                      │                    │
   │                      │ <── "run            │  (decides WHICH     │
   │                      │   search_listings    │   tool and WHAT     │
   │                      │   {area:...}"        │   arguments)        │
   │                      │                      │                    │
   │  ▼ YOU run it ▼      │                      │                    │
   │  search_listings()   │                      │                    │
   │  reads listings.json │                      │                    │
   │                      │                      │                    │
   │  result: 2 matches   │ ───── result ──────> │                    │
   │                      │                      │                    │
   │                      │ <── "Two options:    │  (writes the        │
   │                      │     Unit 1 at 12,500"│   human answer)     │
   └──────────────────────┘                      └────────────────────┘
```

Frameworks like LangChain write step 1–5 for you. We wrote them by hand on
purpose, because when something breaks — and this session it broke four
different ways — you need to know which of those five steps failed.

---

## 2. What this program actually does

You type English. It decides between two tools, runs one or both, and answers.

| Tool | What it really is |
|---|---|
| `search_listings` | A function that filters a list loaded from `data/listings.json` (15 fake Cairo apartments). Ordinary Python. No AI inside it. |
| `create_maintenance_ticket` | A function that appends one line of JSON to `data/tickets.jsonl`. Also ordinary Python. |

Real example from the terminal:

```
you> find me a 2-bedroom under 15k in Nasr City
  -> search_listings({"area": "Nasr City", "rooms": 2, "max_price": 15000})
  <- {"match_count": 2, ...

Two options in Nasr City:
Unit 1 — 12,500 EGP/month, 95 sqm, furnished
Unit 3 — 14,000 EGP/month, 105 sqm, unfurnished
```

Look closely at what Claude did there. You wrote "15k" and "2-bedroom". It
produced `max_price: 15000` and `rooms: 2`. **That translation — fuzzy human
sentence into exact function arguments — is the only thing the model is doing
for you.** The searching itself is twelve lines of boring Python you could have
written in 2005.

That's a useful way to judge any AI feature: what is the model doing that code
can't, and is that worth the cost and latency?

---

## 3. The files, in the order worth reading

```
rental_desk/
  agent.py     ← the loop. READ THIS FIRST. ~70 lines.
  tools.py     ← the two functions + the JSON schemas Claude sees
  pricing.py   ← counts tokens, estimates cost
  cli.py       ← the terminal interface (REPL)
data/
  listings.json   15 apartments
  tickets.jsonl   created when you file your first ticket
tests/
  test_tools.py       tests the functions on their own
  test_agent_loop.py  tests the loop with a FAKE Claude (no network, no cost)
```

### 3a. `tools.py` — two things living in one file

This file holds two very different kinds of thing, and keeping them straight is
most of the lesson:

**The Python functions.** `search_listings()` and `create_maintenance_ticket()`
are plain code. They import nothing from `anthropic`. They don't know Claude
exists. You can call them from a test, a web app, or a cron job.

**The schemas (`TOOLS`).** A list of dictionaries describing those functions.
*This is the only thing Claude ever sees.* It never sees your source code.

```python
{
    "name": "search_listings",
    "description": (
        "Search the rental desk's apartment inventory. Filter by area, monthly "
        "rent in Egyptian pounds, and number of rooms. ... Use this before "
        "answering any question about what is available."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "area": {"type": "string", "description": "Neighbourhood name, e.g. 'Nasr City'. Partial names match."},
            "max_price": {"type": "number", "description": "Maximum monthly rent in EGP."},
            ...
        },
        "required": [],
    },
}
```

**Beginner trap #1: those `description` fields are not documentation.** They are
instructions to the model, and they are the main thing that decides whether
Claude picks the right tool with the right arguments. "Monthly rent in Egyptian
pounds" is why "15k" became `15000` and not `15`. "Partial names match" is why
"nasr" works. Vague descriptions are the number one cause of an agent calling
the wrong tool, and the fix is almost always writing a better sentence — not
writing more code.

### 3b. `agent.py` — the loop

Stripped of the printing and error handling, this is the entire agent:

```python
messages = [{"role": "user", "content": "find me a 2-bed under 15k in Nasr City"}]

while True:
    response = client.messages.create(
        model="claude-opus-5",
        system=SYSTEM_PROMPT,
        tools=TOOLS,              # the schemas
        messages=messages,        # the whole conversation, every time
    )

    messages.append({"role": "assistant", "content": response.content})

    if response.stop_reason != "tool_use":
        break                     # Claude is talking to you. Print it and stop.

    results = []
    for block in response.content:
        if block.type == "tool_use":
            content, is_error = run_tool(block.name, block.input)   # YOUR code
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": content,
                "is_error": is_error,
            })

    messages.append({"role": "user", "content": results})
```

**`stop_reason` is the steering wheel.** Every response has one. You only care
about two values:

- `"tool_use"` → Claude wants a function run. Run it, append the result, loop.
- `"end_turn"` → Claude has written its answer. Print it, stop.

**Beginner trap #2: the API has no memory.** `messages` is a plain Python list
that *you* own. Claude remembers nothing between calls. If you don't append to
that list, the conversation didn't happen. Every single API call re-sends the
entire history from the beginning. (This has a price tag — see §6.)

**Beginner trap #3: multi-step costs you no code.** This is the bit that
surprises people. Here's a real run:

```
you> what's the cheapest 3-bedroom you have, and file an urgent ticket for a burst water pipe in it

  -> search_listings({"rooms": 3, "limit": 5})
  <- {"match_count": 4, ...
  -> create_maintenance_ticket({"unit": "2", "issue": "Burst water pipe", "priority": "urgent"})
  <- {"created": true, "ticket_id": "MT-0002", ...

The cheapest 3-bedroom is Unit 2, Nasr City — 18,000 EGP/month.
Urgent ticket MT-0002 filed for the burst water pipe in Unit 2.

[this request] api calls: 3 · in 5,472 · out 352 · est. cost $0.03616
```

Claude had to search *first*, because it couldn't know which unit was cheapest,
then feed `unit: "2"` into the second tool. **There is no planning code in this
repo.** No "if the user wants two things, do them in order". The `while` loop
just keeps going while `stop_reason == "tool_use"`. The loop *is* the planner.

It also chose `priority: "urgent"` by itself — because the system prompt says a
burst pipe is urgent. Which brings us to:

### 3c. The system prompt — where judgement lives

```python
SYSTEM_PROMPT = """You are the front desk agent for a small apartment rental company in Cairo.
...
- Never invent listings, prices, or unit numbers. If you have not called
  `search_listings`, you do not know what is available.
- Prices are monthly rent in Egyptian pounds (EGP). "15k" means 15000.
- Before filing a maintenance ticket you need the unit number and the problem.
  Infer a sensible priority: no water, no power, gas leaks, or a flood are
  "urgent"; a broken AC or fridge is "high"; cosmetic issues are "low".
"""
```

Useful division to keep in your head:

- **Schemas define what is possible.** (What tools exist, what arguments.)
- **The system prompt defines judgement.** (When to use them, how to behave,
  what to never do.)

When you typed "the AC in unit 3 is broken" and never mentioned urgency, it
filed `priority: "high"` — straight out of that rule. Prompt, not code.

---

## 4. The message protocol — the part that bites everyone

The conversation is a list of messages. Roles alternate between `user` and
`assistant`. What's unusual is that **tool traffic is disguised as conversation**.
A tool request is part of an *assistant* message. A tool result is sent as a
*user* message — even though no human typed it.

Here is the list growing through one real request:

```
[0] user       "find me a 2-bedroom under 15k in Nasr City"        ← you typed this
──── API call 1 ────
[1] assistant  [TextBlock("I'll check what's available."),
                ToolUseBlock(id="toolu_01PC3m...", name="search_listings",
                             input={"area": "Nasr City", ...})]     ← Claude's reply
[2] user       [{"type": "tool_result",
                 "tool_use_id": "toolu_01PC3m...",                  ← id MUST match [1]
                 "content": "{\"match_count\": 2, ...}"}]           ← YOUR code's output
──── API call 2 ────
[3] assistant  [TextBlock("Two options in Nasr City: ...")]         ← the final answer
```

Notice message `[1]` has **two blocks**: some text, and a tool request. That's
why `response.content` is a *list*, not a string.

### The two invariants

These are rules the server enforces. Break them and you get HTTP 400.

**Invariant 1 — store the whole `response.content`, not just the text.**

```python
messages.append({"role": "assistant", "content": response.content})      # correct
messages.append({"role": "assistant", "content": response.content[0].text})  # BROKEN
```

The text is the only part a *human* reads. The `ToolUseBlock` is the only part
the *protocol* needs. We deliberately broke this to see what happens (§7, E1)
and got:

```
messages.2.content.0: unexpected `tool_use_id` found in `tool_result` blocks:
toolu_01PC3mQmZfHUyn5X8Bv711Qo. Each `tool_result` block must have a
corresponding `tool_use` block in the previous message.
```

Translation: *you sent me an answer to a question that isn't in the transcript.*

**Invariant 2 — every `tool_use` must get a `tool_result` with a matching
`tool_use_id`, before the next assistant turn.**

If Claude asks for two tools at once, answer both. We tested the boundary here
precisely (§7, E2) and the real rule turned out to be looser than the docs
suggest — but *missing* an answer fails hard:

```
messages.2: `tool_use` ids were found without `tool_result` blocks immediately
after: toolu_019oxwJpsaRAC4Q8n46nykgS.
```

---

## 5. Errors: there are two completely different kinds

This distinction is the single most useful design idea in the repo.

### Kind A — "the model got it wrong". Give it back to Claude.

A unit number that doesn't exist. A nonsense priority. An impossible price
range. Claude can *fix* these if you tell it what went wrong. So the tool raises
`ToolError`, and `run_tool` converts it into a string plus a flag:

```python
def run_tool(name, tool_input) -> tuple[str, bool]:
    """Returns (content_for_claude, is_error). NEVER raises."""
    try:
        result = TOOL_FUNCTIONS[name](**tool_input)
    except ToolError as exc:
        return (f"ERROR: {exc}", True)
    ...
```

The loop puts that in a `tool_result` with `"is_error": True` **and keeps
going**. Real run:

```
$ RENTAL_DESK_EFFORT=low python -m rental_desk "the AC in unit 23 is broken"

  -> create_maintenance_ticket({"unit": "23", "issue": "Air conditioning unit is broken.", "priority": "high"})
  <- error ERROR: Unknown unit '23'. No ticket was created. Valid units are:
     1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15. Ask the user which unit
     they meant, or search the listings first.

Unit 23 isn't in our inventory — we only manage units 1 through 15. Which unit did you mean?
```

No crash. No traceback. Nothing written to the ticket file. Claude read the
error and asked the right question.

**Beginner trap #4: write error messages for the model, not for a log file.**

```python
# Useless to Claude:
raise KeyError(unit)

# What we actually wrote:
raise ToolError(
    f"Unknown unit {unit!r}. No ticket was created. "
    f"Valid units are: {', '.join(units)}. "
    "Ask the user which unit they meant, or search the listings first."
)
```

Three things in that message: *what went wrong*, *what state the system is in*
("No ticket was created" — so Claude doesn't tell the user it worked), and *what
to do next*. A `KeyError` gives none of those.

### Kind B — "the infrastructure failed". Claude can't help.

A 401 (bad key), a 429 (rate limit), a 529 (overloaded), a dropped connection.
No amount of model cleverness fixes these, so they end the turn:

```python
except anthropic.APIStatusError as exc:
    del self.messages[start:]
    return self._finish(f"[API error {exc.status_code}] {exc.message}", request_usage)
```

You saw this when your API key was wrong:

```
[API error 401] invalid x-api-key
[this request] api calls: 0 · in 0 · out 0 · est. cost $0.00000
```

One clean line, back to the prompt. That's the error path working.

---

## 6. Tokens and money — the thing nobody warns you about

A **token** is roughly ¾ of a word. You pay per token, separately for input
(what you send) and output (what Claude writes). On Opus 5: **$5 per million
input tokens, $25 per million output.** Output is 5× dearer, which is why
"answer briefly" is a cost instruction, not just a style one.

Every response carries a `usage` object. `pricing.py` adds it up and prints it:

```
[this request] api calls: 2 · in 2,951 · out 288 · total 3,239 tokens · est. cost $0.02195
```

Two things that printout exists to make visible:

**(a) One typed sentence ≠ one API call.** Search-then-ticket was **three** calls.
You pay for all three. Most people's mental model is "one question, one charge",
and it's wrong.

**(b) Input tokens grow every step, because you re-send everything.** This is the
one that actually costs money. Here's a real two-turn conversation:

```
you> what do you have in Maadi?
[this request] api calls: 2 · in 2,881 · out 237 · est. cost $0.02033

you> which of those is cheapest, and is it furnished?
[this request] api calls: 1 · in 1,798 · out 106 · est. cost $0.01164
```

The second question is eight words. It cost **1,798 input tokens** — because the
request carried the system prompt, both tool schemas, your first question,
Claude's answer, *and the entire JSON blob of search results*. That is what
"context grows" means in money.

Also notice: that turn used **1 API call and zero tools**. Claude already had
the listings in the conversation, so it answered from memory. Not every turn in
an agent needs a tool, and a loop like this handles that automatically — the
first response simply comes back with `stop_reason == "end_turn"`.

### (c) Most of what you pay for isn't the conversation

We measured it (`experiments/p3_prefix_tokens.py`, free — `count_tokens` doesn't
generate anything):

```
system prompt alone                               315
both tool schemas alone                           942
    search_listings                               710
    create_maintenance_ticket                     518
FIXED PREFIX (system + tools)                    1257
```

**Of that 1,798-token follow-up turn, 1,257 tokens — 70% — was fixed prefix.**
The same bytes, re-sent on every single call, forever.

Two lessons in those numbers:

**JSON schemas are expensive.** Two tools cost **three times** the whole system
prompt. Every `"description"`, `"type"` and brace is tokens, and field names
repeat per property. I guessed 550 and the real answer was 942 — I was 71% under.
If you find yourself adding a twentieth tool, that's a real bill.

**But tools get cheaper per tool.** Measured alone they're 710 and 518 (= 1,228),
yet together they're 942. About 286 tokens are shared overhead charged once. The
*second* tool only cost 232 marginal tokens.

### (d) Prompt caching: ~80% off, but the first call costs more

A fixed prefix that never changes is exactly what caching is for. You mark a
breakpoint and the API stores everything before it; later calls re-use it at 10%
of the price. Measured (`experiments/p4_prompt_caching.py`):

```
                     input   write    read   out        cost
no cache, call 1      1273       0       0     4    $0.00647
no cache, call 2      1273       0       0     4    $0.00647
cached,   call 1        83    1190       0     4    $0.00795   ← MORE expensive
cached,   call 2        83       0    1190     4    $0.00111   ← 83% cheaper
```

**Beginner trap #6: caching is an investment, not a free win.** Cache *writes*
bill at 1.25×, so the first call costs **23% more**. Break-even here is 1.3
calls — from the second call on you're ahead, but for a one-shot script
`cache_control` makes things strictly worse.

Two details that explain the shape of that table:

- **1,190 of 1,273 tokens cached (93%).** The 83 that didn't are the user's
  message, which changes every call. That's the rule: **stable content first,
  volatile content last.** Anything before the breakpoint must be byte-identical
  or nothing matches — a timestamp or a UUID in your system prompt silently
  destroys caching.
- **The saving is 82.8%, not 90%.** Cached *input* is 10% of price, but output
  tokens are untouched. Caching compresses your input bill and does nothing for
  output — which on Opus 5 is 5× dearer per token. So caching helps most for
  exactly this shape: big fixed prefix, short answers.

Verify it worked by checking `usage.cache_read_input_tokens`. **If it's 0 on
repeated identical calls, caching silently isn't happening** — there's no error,
you just pay full price. Common causes: a prefix under the ~1024-token minimum,
or something varying inside it.

---

## 7. The two experiments, and why being wrong was the useful part

We wrote four predictions in `NOTES.md` **before** touching code, then broke the
loop on a throwaway branch to see what actually happened. Writing predictions
first is the whole trick: it turns "huh, weird" into "I was wrong about X, and
here's why".

**Experiment 1 — store only the text. Prediction: right.** HTTP 400 on the
second call, exactly the mismatch error quoted in §4. Confirms that the
human-readable half of a response and the protocol-required half are different
things.

**Experiment 2 — split two tool results into two separate user messages.
Prediction: WRONG.** I predicted a 400. It worked perfectly. The API accepts the
results spread across consecutive user messages.

So we pushed until it did break — dropped one result entirely — and *that*
gave a 400. The real rule, measured: **every `tool_use` must be answered before
the next assistant turn; how many messages you use doesn't matter.** The error
message's own wording ("immediately after", "in the next message") describes a
stricter rule than the server enforces. That's what misled the prediction.

This mattered beyond trivia, because a **test helper in this repo encoded the
wrong rule**. Its docstring now says it checks *this repo's convention* rather
than the API's rule. That's a real lesson: a passing test suite can still be
asserting something false.

And there's a sting. Splitting results doesn't error — but it *does* teach Claude
over time to stop requesting parallel tool calls, which quietly raises your
bill. **Two classes of mistake:**

| | Structural | Behavioural |
|---|---|---|
| Example | Dropping a `tool_use` block | Splitting results across messages |
| Feedback | HTTP 400, instantly | None |
| How you find out | The program stops | The bill rises, months later |

The first kind teaches you fast. The second kind is what a framework would have
quietly got right, and the reason to read the docs sentence you skimmed past.

---

## 8. The real bug, and the deeper one underneath it

You found this one yourself, and it's the best thing in the repo.

**The bug.** If an API call fails *part way through* a request — say the second
call 529s, after a tool has already run — the history looks like this:

```
user       "anything in Maadi?"
assistant  [tool_use: search_listings]      ← a question
user       [tool_result: {...}]             ← our answer... then the next call died
```

The original cleanup was `self.messages.pop()`. That removes the **tool
results** — leaving an assistant `tool_use` that nothing answers. The API
rejects that history with a 400, and **keeps rejecting it**, so every later
request in the session fails until you type `reset`. One network blip killed the
whole conversation.

**The fix:** `pop()` assumes one message was added. A request can add five.
Record where the request started and cut back to exactly there:

```python
def send(self, user_input):
    start = len(self.messages)          # before appending anything
    self.messages.append({"role": "user", "content": user_input})
    ...
        except anthropic.APIConnectionError as exc:
            del self.messages[start:]   # drop the whole partial request
```

**The generalisable lesson: rollback in an agent loop must be request-scoped,
not message-scoped.**

**And the deeper bug, which the fix does not solve.** After the experiments,
`data/tickets.jsonl` contained `MT-0003` — a ticket written during a request
that then failed and was rolled back. The conversation was repaired. The ticket
is still on disk.

> **Rolling back the conversation does not undo what the tools did.**

This is the hardest problem in agent engineering and it has nothing to do with
AI. It's the same problem as a payment API timing out after charging the card.
Real fixes: idempotency keys, or writing the ticket as `pending` and only
confirming it when the turn completes. Not yet done here — it's the top item for
round 2.

---

## 9. Testing something that costs money and gives different answers every time

Two layers, and **neither touches the network**, so the whole suite runs in under
a second for free:

**Layer 1 — the tools alone** (`test_tools.py`). They're plain functions, so this
is ordinary testing. Bad unit raises, nothing is written, the error text contains
the guidance Claude needs.

**Layer 2 — the loop, with a fake Claude** (`test_agent_loop.py`). The trick:

```python
agent = object.__new__(RentalDeskAgent)   # skip __init__, which builds a real client
agent.client = FakeClient([
    FakeResponse([ToolUseBlock("search_listings", {"area": "Maadi"})], "tool_use"),
    FakeResponse([TextBlock("Unit 6 is 9,000 EGP/month.")], "end_turn"),
])
```

`FakeClient` pops a scripted response per call — and if the scripted item is an
exception, it raises it, so you can make the failure land on the *second* call.
Now the agent's behaviour is deterministic and free.

**Beginner trap #5: a regression test that doesn't fail on the old code is
worthless.** We proved ours by reverting `agent.py` to the buggy version and
re-running: exactly 7 new tests failed, 39 passed. The *pre-existing* test
`test_api_error_does_not_leave_a_dangling_user_message` passed under **both**
versions — it only ever covered a failure on the *first* call. It's now renamed
to say what it really covers, so nobody mistakes it for coverage it doesn't have.

Always run your new test against the broken code. If it passes, it's testing
nothing.

---

## 10. Glossary

| Term | Meaning here |
|---|---|
| **token** | ~¾ of a word. The unit you're billed in. |
| **context / context window** | Everything sent in one request. It's re-sent every call, so it costs every call. |
| **system prompt** | Standing instructions, sent separately from the conversation. Where judgement lives. |
| **tool / function calling** | The protocol where Claude asks you to run a function and you send the result back. |
| **tool schema** | The JSON description of a function. The only thing Claude sees of your code. |
| **`stop_reason`** | Why Claude stopped. `tool_use` = run something; `end_turn` = it's answering. |
| **`tool_use` block** | Claude's request to run a function. Has an `id`. |
| **`tool_result` block** | Your reply. Must carry the matching `tool_use_id`. |
| **agentic loop** | The `while` loop that keeps going while `stop_reason == "tool_use"`. |
| **`is_error`** | Flag on a `tool_result` saying "this failed" so Claude can recover. |
| **effort** | How hard the model thinks. `low` is cheaper; `high` reasons more. Changes its *strategy*, not just its depth (see below). |
| **prompt caching** | Paying ~10% for a repeated prefix instead of full price. Needs a prefix over ~1024 tokens; writes cost 1.25×, so it pays back from the 2nd call. |
| **idempotency** | Running the same operation twice has the same effect as once. What §8's deeper bug needs. |

One genuinely surprising thing about `effort`, observed this session. Asked to
file a ticket for a non-existent unit 42:

- At `effort=medium`, Claude **called `search_listings` first** to check the unit
  existed, then declined. 4,685 input tokens. It never hit the error.
- At `effort=low`, it **called the ticket tool optimistically** and recovered from
  the error. 2,771 input tokens.

Both correct. Verify-then-act is safer and dearer; try-and-recover is cheaper and
**only viable because the error messages are good**. Your error strings literally
buy you the cheaper strategy.

---

## 11. What to try next, in order

1. **Add a third tool.** Say `get_unit_details(unit)`. Write the function, add a
   schema to `TOOLS`, add it to `TOOL_FUNCTIONS`. **Change nothing in
   `agent.py`.** Proving that to yourself is the point — the loop doesn't care how
   many tools exist. This is the clean seam for Project A.
2. **Turn on caching.** P3/P4 are now measured (§6c–d): the prefix is 1,257
   tokens and caching cuts the input bill ~80% from the second call onward. It's
   a one-line change to `agent.py` — put `cache_control` on the system block.
   It's deliberately *not* done yet, so the README's cost figures still match an
   uncached baseline. Do it, then re-run the examples and watch the numbers move.
3. **Fix the side-effect bug from §8.** Hardest and most valuable. Make
   `create_maintenance_ticket` idempotent, or two-phase.
4. **Break something else on a branch and predict it first.** Delete the
   `tool_use_id`. Return a `tool_result` for a tool that was never called. Send
   `tools=[]` while the history contains tool calls. Each produces a different
   400, and each one teaches you a rule you'll otherwise learn in production.

The habit worth keeping from this session: **predict, then break it, then write
down whether you were right.** Being wrong about experiment 2 taught more than
being right about experiment 1.
