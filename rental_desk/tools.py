"""The two tools the rental desk agent can call.

Each tool is a plain Python function. `TOOLS` holds the JSON schemas we send to
Claude, and `run_tool` dispatches a tool_use block to the right function.

Tools raise `ToolError` for anything the *user* (or Claude) got wrong — a bad
unit number, a nonsense priority. The agent loop turns a ToolError into a
`tool_result` with `is_error: True` so Claude sees the message and can recover,
instead of the process crashing.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_DIR = Path(os.environ.get("RENTAL_DESK_DATA", Path(__file__).resolve().parent.parent / "data"))
LISTINGS_FILE = DATA_DIR / "listings.json"
TICKETS_FILE = DATA_DIR / "tickets.jsonl"

VALID_PRIORITIES = ("low", "medium", "high", "urgent")


class ToolError(Exception):
    """A tool failed in a way Claude should see and recover from."""


# --------------------------------------------------------------------------- #
# Tool 1: search_listings
# --------------------------------------------------------------------------- #

def load_listings() -> list[dict[str, Any]]:
    try:
        with open(LISTINGS_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        raise ToolError(f"Listings file not found at {LISTINGS_FILE}.")
    except json.JSONDecodeError as exc:
        raise ToolError(f"Listings file is not valid JSON: {exc}")


def search_listings(
    area: str | None = None,
    max_price: float | None = None,
    min_price: float | None = None,
    rooms: int | None = None,
    min_rooms: int | None = None,
    furnished: bool | None = None,
    include_unavailable: bool = False,
    limit: int = 10,
) -> dict[str, Any]:
    """Search the local listings file. Returns a dict (serialised to JSON for Claude)."""
    listings = load_listings()

    if max_price is not None and min_price is not None and max_price < min_price:
        raise ToolError(
            f"max_price ({max_price}) is below min_price ({min_price}) — nothing can match. "
            "Re-check the numbers with the user."
        )

    results = []
    for item in listings:
        if not include_unavailable and not item["available"]:
            continue
        if area and area.strip().lower() not in item["area"].lower():
            continue
        if max_price is not None and item["price_egp"] > max_price:
            continue
        if min_price is not None and item["price_egp"] < min_price:
            continue
        if rooms is not None and item["rooms"] != rooms:
            continue
        if min_rooms is not None and item["rooms"] < min_rooms:
            continue
        if furnished is not None and item["furnished"] is not furnished:
            continue
        results.append(item)

    results.sort(key=lambda i: i["price_egp"])
    truncated = results[: max(1, int(limit))]

    payload: dict[str, Any] = {
        "match_count": len(results),
        "returned": len(truncated),
        "currency": "EGP/month",
        "listings": truncated,
    }
    if not results:
        payload["hint"] = (
            "No listings matched. Known areas: "
            + ", ".join(sorted({i["area"] for i in listings}))
            + ". Try a wider price range or fewer filters."
        )
    return payload


# --------------------------------------------------------------------------- #
# Tool 2: create_maintenance_ticket
# --------------------------------------------------------------------------- #

def known_units() -> list[str]:
    return [str(item["unit"]) for item in load_listings()]


def create_maintenance_ticket(unit: str, issue: str, priority: str = "medium") -> dict[str, Any]:
    """Append a maintenance ticket to data/tickets.jsonl."""
    unit = str(unit).strip()
    units = known_units()
    if unit not in units:
        raise ToolError(
            f"Unknown unit {unit!r}. No ticket was created. "
            f"Valid units are: {', '.join(units)}. "
            "Ask the user which unit they meant, or search the listings first."
        )

    issue = (issue or "").strip()
    if not issue:
        raise ToolError("The 'issue' field was empty. Ask the user what is actually broken.")

    priority = (priority or "medium").strip().lower()
    if priority not in VALID_PRIORITIES:
        raise ToolError(
            f"Invalid priority {priority!r}. No ticket was created. "
            f"Use one of: {', '.join(VALID_PRIORITIES)}."
        )

    TICKETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = 0
    if TICKETS_FILE.exists():
        with open(TICKETS_FILE, encoding="utf-8") as fh:
            existing = sum(1 for line in fh if line.strip())

    ticket = {
        "ticket_id": f"MT-{existing + 1:04d}",
        "unit": unit,
        "issue": issue,
        "priority": priority,
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(TICKETS_FILE, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(ticket, ensure_ascii=False) + "\n")

    return {"created": True, "file": str(TICKETS_FILE), "ticket": ticket}


# --------------------------------------------------------------------------- #
# Schemas sent to Claude
# --------------------------------------------------------------------------- #

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_listings",
        "description": (
            "Search the rental desk's apartment inventory. Filter by area, monthly rent in "
            "Egyptian pounds, and number of rooms. Returns matching listings sorted by price, "
            "cheapest first. Use this before answering any question about what is available."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "area": {
                    "type": "string",
                    "description": "Neighbourhood name, e.g. 'Nasr City', 'Maadi', 'Zamalek'. Partial names match.",
                },
                "max_price": {"type": "number", "description": "Maximum monthly rent in EGP."},
                "min_price": {"type": "number", "description": "Minimum monthly rent in EGP."},
                "rooms": {"type": "integer", "description": "Exact number of bedrooms."},
                "min_rooms": {"type": "integer", "description": "Minimum number of bedrooms."},
                "furnished": {"type": "boolean", "description": "True for furnished only, false for unfurnished only."},
                "include_unavailable": {
                    "type": "boolean",
                    "description": "Include units that are already rented. Defaults to false.",
                },
                "limit": {"type": "integer", "description": "Max listings to return. Defaults to 10."},
            },
            "required": [],
        },
    },
    {
        "name": "create_maintenance_ticket",
        "description": (
            "File a maintenance ticket for a unit the desk manages. Only use this once you know "
            "the unit number and what is wrong. The unit must be a real unit in the inventory."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "unit": {"type": "string", "description": "Unit number, e.g. '3'."},
                "issue": {"type": "string", "description": "What is broken, in one sentence."},
                "priority": {
                    "type": "string",
                    "enum": list(VALID_PRIORITIES),
                    "description": "How urgent the repair is. Defaults to 'medium'.",
                },
            },
            "required": ["unit", "issue"],
        },
    },
]

TOOL_FUNCTIONS = {
    "search_listings": search_listings,
    "create_maintenance_ticket": create_maintenance_ticket,
}


def run_tool(name: str, tool_input: dict[str, Any]) -> tuple[str, bool]:
    """Run a tool. Returns (content_for_claude, is_error).

    Never raises: every failure mode comes back as (message, True) so the agent
    loop can hand it to Claude as an error tool_result.
    """
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return (f"Unknown tool {name!r}. Available tools: {', '.join(TOOL_FUNCTIONS)}.", True)

    try:
        result = func(**tool_input)
    except ToolError as exc:
        return (f"ERROR: {exc}", True)
    except TypeError as exc:
        # Wrong/extra argument names coming out of the model.
        return (f"ERROR: bad arguments for {name}: {exc}", True)
    except Exception as exc:  # noqa: BLE001 - last resort, keep the REPL alive
        return (f"ERROR: {name} failed unexpectedly: {type(exc).__name__}: {exc}", True)

    return (json.dumps(result, ensure_ascii=False, indent=None), False)
