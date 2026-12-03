# Rental Desk

A command-line rental agent: you type a request in plain English, Claude decides
which tool to call, your machine runs it, the result goes back, and Claude
answers.

Two tools, one hand-written agent loop, no framework.

```
you> find me a 2-bedroom under 15k in Nasr City
  -> search_listings({"area": "Nasr City", "rooms": 2, "max_price": 15000})
  <- {"match_count": 2, "returned": 2, "currency": "EGP/month", ...

Two options in Nasr City:

**Unit 1** — 12 Mostafa El-Nahas St. 2 bed, 1 bath, 95 sqm, 3rd floor, furnished. 12,500 EGP/month
**Unit 3** — 44 Makram Ebeid St. 2 bed, 1 bath, 105 sqm, 1st floor, unfurnished. 14,000 EGP/month

Want to see either one, or shall I widen the search?

[this request] api calls: 2 · in 2,951 · out 288 · total 3,239 tokens · est. cost $0.02195 · tools: search_listings
```

**No LangChain, no agent framework.** The whole loop is ~60 lines in
[`rental_desk/agent.py`](rental_desk/agent.py). That's deliberate: the point is to
see what a framework hides.

> **New to this?** [`LEARN.md`](LEARN.md) is a walkthrough from zero — what a tool
> call actually is, how the message list grows, the two invariants the API
> enforces, where the money goes, and the four bugs we hit building it.
> [`NOTES.md`](NOTES.md) is the experiment log: predictions written before the
> code, then what really happened.

## Run it in 5 minutes

You need Python 3.10+ and an [Anthropic API key](https://console.anthropic.com/settings/keys).

```bash
git clone https://github.com/MoamenAbdelwahed/rental-desk.git
cd rental-desk

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then put your key in .env
# or: export ANTHROPIC_API_KEY=sk-ant-...

python -m rental_desk
```

One-shot mode, if you'd rather not sit in a REPL:

```bash
python -m rental_desk "the AC in unit 3 is broken"
```

Run the tests — 46 of them, no API key needed, they never touch the network:

```bash
pytest -q
```

## What it does

| Tool | What it does |
|---|---|
| `search_listings` | Searches [`data/listings.json`](data/listings.json) (15 Cairo apartments) by area, price range, and rooms. Returns matches sorted cheapest-first. |
| `create_maintenance_ticket` | Appends a ticket (`unit`, `issue`, `priority`) to `data/tickets.jsonl`. Rejects unit numbers that don't exist. |

Inside the REPL: `reset` clears the conversation, `quit` exits and prints a
session cost total.

## How the loop works

An agent is not a product. It's this:

```python
messages.append({"role": "user", "content": user_input})

while True:
    response = client.messages.create(
        model="claude-opus-5",
        system=SYSTEM_PROMPT,
        tools=TOOLS,              # JSON schemas — Claude never sees your code
        messages=messages,
    )

    messages.append({"role": "assistant", "content": response.content})

    if response.stop_reason != "tool_use":
        break                      # Claude is talking to you, not asking for a tool

    results = []
    for block in response.content:
        if block.type == "tool_use":
            content, is_error = run_tool(block.name, block.input)   # YOUR code runs here
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": content,
                "is_error": is_error,
            })

    messages.append({"role": "user", "content": results})   # all results, one message
```

`stop_reason` is the steering wheel: `"tool_use"` means go round again,
anything else means print the text and stop. **Multi-step costs you no extra
code** — the loop doesn't know whether it's on iteration 1 or 4, so
"find me a flat, then file a ticket on it" just goes round twice more.

Four things that are easy to get wrong:

1. **Append `response.content`, not `response.content[0].text`.** The block list
   holds the `tool_use` blocks. Drop them and your next request has a
   `tool_result` pointing at a `tool_use` that doesn't exist → HTTP 400.
2. **One `tool_result` per `tool_use`, with matching `tool_use_id`, all in a
   single user message.** Splitting parallel results across messages is invalid,
   and it also trains Claude to stop asking for parallel calls.
3. **Cap the iterations.** `MAX_TURNS = 12`. A model-driven loop with no ceiling
   is an open tab at the bar.
4. **Tool errors and API errors are different animals.** A bad unit number goes
   back to Claude as a `tool_result` with `is_error: True` — it can fix that. A
   401 or 429 cannot be fixed by thinking harder, so that ends the turn.
5. **When a request dies half-finished, roll back the whole request.** This one
   bit us for real — see below.

### The bug worth stealing from this repo

A 529 or a dropped connection can land on the *second* API call of a request,
after a tool has already run. At that moment the history ends with:

```
user       "anything in Maadi?"
assistant  [tool_use: search_listings]        <- asked for a tool
user       [tool_result: {...}]               <- we answered it, then the next call died
```

The first version of this loop handled that with `self.messages.pop()`. That
removes the **tool results**, not the user message, leaving an assistant
`tool_use` that nothing answers. The API rejects that history with a 400 — and
keeps rejecting it, so *every later request in the session* fails until you type
`reset`. One blip, and the conversation is dead.

The fix is to record where the request started and cut back to exactly there:

```python
def send(self, user_input):
    start = len(self.messages)            # before appending anything
    self.messages.append({"role": "user", "content": user_input})
    ...
        except anthropic.APIConnectionError as exc:
            del self.messages[start:]     # drop the whole partial request
            return self._finish(f"[Connection error] {exc}", request_usage)
```

`pop()` assumes one message was added. A request can add five. Any rollback in
an agent loop has to be request-scoped, not message-scoped.

`tests/test_agent_loop.py` guards this with `assert_history_is_sendable()`, which
checks the invariant the API actually enforces — every `tool_use` answered by a
matching `tool_result` — and with tests that fail on the **second** call, not the
first. A test that only fails the first call passes against the buggy code.

### Error recovery, concretely

Tools raise `ToolError`; `run_tool` turns that into `(message, is_error=True)`;
the loop passes it to Claude and keeps going. The error messages are written
**for Claude to act on**, not for a log file:

```python
raise ToolError(
    f"Unknown unit {unit!r}. No ticket was created. "
    f"Valid units are: {', '.join(units)}. "
    "Ask the user which unit they meant, or search the listings first."
)
```

A bare `KeyError` tells Claude nothing. That sentence tells it exactly what to do
next — see example 4 below, where it recovers without the process ever crashing.

### Token and cost accounting

Every response carries `usage`. [`rental_desk/pricing.py`](rental_desk/pricing.py)
accumulates it across every API call in one request and prices it from the
published per-million-token rates:

```
[this request] api calls: 3 · in 5,472 · out 352 · total 5,824 tokens · est. cost $0.03616 · tools: search_listings, create_maintenance_ticket
```

Two things this makes visible that are otherwise invisible:

- **One request ≠ one API call.** A search plus a ticket is three calls.
- **Input tokens grow with every step**, because each call resends the whole
  conversation and every tool result so far. Cached input is priced at ~10% and
  cache writes at ~125%, so those are tracked in their own buckets.

Rates are a snapshot in `PRICING`. It's an estimate, not a bill.

One more trap here: a refused or failed request still bills for the calls that
already succeeded. Early versions of this code returned from those paths without
adding to the session total, so the figure printed at exit was quietly too low.
Every exit now goes through one `_finish()` method, which is the cheap structural
fix — with four `return` statements, it's a matter of time before one forgets.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required. |
| `RENTAL_DESK_MODEL` | `claude-opus-5` | Try `claude-sonnet-5` or `claude-haiku-4-5` to compare cost and tool-choice quality. |
| `RENTAL_DESK_EFFORT` | `medium` | `low` / `medium` / `high`. How hard the model thinks. `low` is cheaper and usually fine for routing. |

## Project layout

```
rental_desk/
  agent.py     the loop — read this first
  tools.py     the two tools + the JSON schemas Claude sees
  pricing.py   token accounting and cost estimation
  cli.py       REPL and one-shot mode
data/
  listings.json    15 sample apartments
  tickets.jsonl    created on first ticket (gitignored)
  docs/            house rules + 3 leases, written to disagree on purpose
tests/
  test_tools.py       the tools, in isolation
  test_agent_loop.py  the loop, driven by a fake Claude client
  answer-key.md       correct answers to 55 policy questions, with clause refs
```

## Examples

Real output, Opus 5, `RENTAL_DESK_EFFORT=medium` unless noted. The dim `->` / `<-`
lines are the agent showing you each tool call and what came back.

### 1. A straight search

```
$ python -m rental_desk "find me a 2-bedroom under 15k in Nasr City"

  -> search_listings({"area": "Nasr City", "rooms": 2, "max_price": 15000})
  <- {"match_count": 2, "returned": 2, "currency": "EGP/month", "listings": [{"unit": "1", ...

Two options in Nasr City:

**Unit 1** — 12 Mostafa El-Nahas St. 2 bed, 1 bath, 95 sqm, 3rd floor, furnished. Elevator, balcony, AC. **12,500 EGP/month**

**Unit 3** — 44 Makram Ebeid St. 2 bed, 1 bath, 105 sqm, 1st floor, unfurnished. Elevator, AC. **14,000 EGP/month**

Want to see either one, or shall I widen the search?

[this request] api calls: 2 · in 2,951 · out 288 · total 3,239 tokens · est. cost $0.02195 · tools: search_listings
```

Note "15k" became `max_price: 15000`, and "2-bedroom" became `rooms: 2`. Two API
calls: one where Claude asks for the tool, one where it writes the answer.

### 2. A follow-up question — answered with no tool call

```
$ python -m rental_desk

you> what do you have in Maadi?
  -> search_listings({"area": "Maadi"})
  <- {"match_count": 2, "returned": 2, "currency": "EGP/month", "listings": [{"unit": "6", ...

Two available in Maadi, both furnished:

- **Unit 6** — 3 Road 254, Degla. 1 bed, 1 bath, 60 sqm, 5th floor. Elevator, AC. 9,000 EGP/month.
- **Unit 4** — 9 Road 231, Degla. 2 bed, 2 bath, 120 sqm, 2nd floor. Elevator, balcony, AC, security. 16,500 EGP/month.

Want me to look at other areas or a specific price range?

[this request] api calls: 2 · in 2,881 · out 237 · total 3,118 tokens · est. cost $0.02033 · tools: search_listings

you> which of those is cheapest, and is it furnished?

Unit 6 is the cheapest at 9,000 EGP/month, and yes, it's furnished. It's a 1-bedroom, 60 sqm, 5th floor at 3 Road 254, Degla, with an elevator and AC.

[this request] api calls: 1 · in 1,798 · out 106 · total 1,904 tokens · est. cost $0.01164

you> quit
[session total] api calls: 3 · in 4,679 · out 343 · total 5,022 tokens · est. cost $0.03197 · tools: search_listings
```

The follow-up took **one API call and zero tool calls** — the listings were
already in the conversation, so Claude answered from context. Notice the second
request still cost 1,798 input tokens: that's the whole conversation plus the
earlier tool result being resent. This is what "context grows" means in money.

### 3. Filing a maintenance ticket

```
$ python -m rental_desk "the AC in unit 3 is broken"

  -> create_maintenance_ticket({"unit": "3", "issue": "The air conditioning unit is broken.", "priority": "high"})
  <- {"created": true, "file": ".../data/tickets.jsonl", "ticket": {"ticket_id": "MT-0001", ...

Ticket MT-0001 is open for unit 3, broken AC, high priority. Anything else?

[this request] api calls: 2 · in 2,853 · out 200 · total 3,053 tokens · est. cost $0.01927 · tools: create_maintenance_ticket
```

Nobody said "high priority" — the system prompt says a broken AC is high, and
Claude filled the field in. In `data/tickets.jsonl`:

```json
{"ticket_id": "MT-0001", "unit": "3", "issue": "The air conditioning unit is broken.", "priority": "high", "status": "open", "created_at": "2026-11-26T18:18:48+00:00"}
```

### 4. A tool error, and Claude recovering from it

```
$ RENTAL_DESK_EFFORT=low python -m rental_desk "the AC in unit 23 is broken"

  -> create_maintenance_ticket({"unit": "23", "issue": "Air conditioning unit is broken.", "priority": "high"})
  <- error ERROR: Unknown unit '23'. No ticket was created. Valid units are: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15. Ask the user which unit they meant, or s...

Unit 23 isn't in our inventory — we only manage units 1 through 15. Which unit did you mean?

[this request] api calls: 2 · in 2,771 · out 156 · total 2,927 tokens · est. cost $0.01775 · tools: create_maintenance_ticket!
```

The tool raised, the loop caught it, sent it back as a `tool_result` with
`is_error: True`, and Claude read the message and asked the right question. No
traceback, no dropped turn, nothing written to the ticket file. The `!` in
`create_maintenance_ticket!` marks the call that errored.

**Effort changes the strategy here, which is worth seeing for yourself.** At the
default `medium`, Claude never hits this error — it calls `search_listings`
first to check the unit exists, then declines:

```
$ python -m rental_desk "the AC in unit 42 is broken, file it as urgent"

  -> search_listings({"include_unavailable": true, "limit": 50})
  <- {"match_count": 15, "returned": 15, ...

There's no unit 42 in our inventory — the units run 1 to 15. Which unit is it?

[this request] api calls: 2 · in 4,685 · out 327 · total 5,012 tokens · est. cost $0.03160 · tools: search_listings
```

Two different correct behaviours: verify-then-act (safer, more tokens) versus
try-and-recover (cheaper, needs the error path to be solid). Your error messages
are what make the second one viable.

### 5. Two tools chained in one request

```
$ python -m rental_desk "what's the cheapest 3-bedroom you have, and file an urgent ticket for a burst water pipe in it"

  -> search_listings({"rooms": 3, "limit": 5})
  <- {"match_count": 4, "returned": 4, "currency": "EGP/month", "listings": [{"unit": "2", ...
  -> create_maintenance_ticket({"unit": "2", "issue": "Burst water pipe in the apartment", "priority": "urgent"})
  <- {"created": true, "file": ".../data/tickets.jsonl", "ticket": {"ticket_id": "MT-0002", ...

The cheapest 3-bedroom is Unit 2, 5 Abbas El-Akkad St, Nasr City — 18,000 EGP/month, furnished, 140 sqm, 7th floor, 2 bathrooms.

Urgent ticket MT-0002 filed for the burst water pipe in Unit 2. Status: open.

[this request] api calls: 3 · in 5,472 · out 352 · total 5,824 tokens · est. cost $0.03616 · tools: search_listings, create_maintenance_ticket
```

Three API calls, two tools, one typed sentence. Claude had to search first
because it couldn't know which unit was cheapest, then feed that unit number
into the second tool. **There is no code in this repo that plans that sequence** —
the loop just keeps going while `stop_reason == "tool_use"`. It also chose
`priority: "urgent"` on its own, because a burst pipe matches the urgent rule in
the system prompt.


## License

MIT — see [LICENSE](LICENSE).
