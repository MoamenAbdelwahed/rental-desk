# Rental Desk

A command-line rental agent: you type a request in plain English, Claude decides
which tool to call, your machine runs it, the result goes back, and Claude
answers.

Two tools, one hand-written agent loop, no framework.

```
you> find me a 2-bedroom under 15k in Nasr City
  -> search_listings({"area": "Nasr City", "max_price": 15000, "rooms": 2})
  <- {"match_count": 2, ...}

Two options in Nasr City:
- Unit 1 — 12,500 EGP/month, 95 m², furnished, 3rd floor
- Unit 3 — 14,000 EGP/month, 105 m², unfurnished, 1st floor

[this request] api calls: 2 · in 3,214 · out 198 · total 3,412 tokens · est. cost $0.02102
```

**No LangChain, no agent framework.** The whole loop is ~60 lines in
[`rental_desk/agent.py`](rental_desk/agent.py). That's deliberate: the point is to
see what a framework hides.

## Run it in 5 minutes

You need Python 3.10+ and an [Anthropic API key](https://console.anthropic.com/settings/keys).

```bash
git clone https://git.home/moamen/rental-desk.git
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

Run the tests — 38 of them, no API key needed, they never touch the network:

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
[this request] api calls: 3 · in 7,104 · out 412 · total 7,516 tokens · est. cost $0.04582
```

Two things this makes visible that are otherwise invisible:

- **One request ≠ one API call.** A search plus a ticket is three calls.
- **Input tokens grow with every step**, because each call resends the whole
  conversation and every tool result so far. Cached input is priced at ~10% and
  cache writes at ~125%, so those are tracked in their own buckets.

Rates are a snapshot in `PRICING`. It's an estimate, not a bill.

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
tests/
  test_tools.py       the tools, in isolation
  test_agent_loop.py  the loop, driven by a fake Claude client
```

## Examples

<!-- EXAMPLES -->

## License

MIT — see [LICENSE](LICENSE).
