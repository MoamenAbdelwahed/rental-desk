"""Tests for the two tools and the cost accounting.

These never touch the network. The tools are plain functions, which is exactly
why they are testable — that separation is the point.
"""

import json

import pytest

from rental_desk import pricing, tools


# --------------------------------------------------------------------------- #
# search_listings
# --------------------------------------------------------------------------- #

def test_listings_file_loads():
    listings = tools.load_listings()
    assert 10 <= len(listings) <= 15
    for item in listings:
        assert {"unit", "area", "rooms", "price_egp", "available"} <= set(item)


def test_search_filters_by_area_price_and_rooms():
    result = tools.search_listings(area="Nasr City", max_price=15000, rooms=2)
    assert result["match_count"] == 2
    for item in result["listings"]:
        assert item["area"] == "Nasr City"
        assert item["price_egp"] <= 15000
        assert item["rooms"] == 2


def test_search_is_case_insensitive_and_partial():
    assert tools.search_listings(area="nasr")["match_count"] == 3
    assert tools.search_listings(area="ZAMALEK")["match_count"] == 2


def test_search_sorts_cheapest_first():
    prices = [i["price_egp"] for i in tools.search_listings(limit=99)["listings"]]
    assert prices == sorted(prices)


def test_search_hides_unavailable_units_by_default():
    units = {i["unit"] for i in tools.search_listings(area="Maadi", limit=99)["listings"]}
    assert "5" not in units  # unit 5 is rented
    with_rented = tools.search_listings(area="Maadi", include_unavailable=True, limit=99)
    assert "5" in {i["unit"] for i in with_rented["listings"]}


def test_search_respects_limit():
    result = tools.search_listings(limit=2)
    assert result["returned"] == 2
    assert result["match_count"] > 2


def test_empty_search_returns_a_hint_not_an_error():
    result = tools.search_listings(area="Alexandria")
    assert result["match_count"] == 0
    assert "Known areas" in result["hint"]


def test_impossible_price_range_is_a_tool_error():
    with pytest.raises(tools.ToolError, match="below min_price"):
        tools.search_listings(min_price=20000, max_price=5000)


# --------------------------------------------------------------------------- #
# create_maintenance_ticket
# --------------------------------------------------------------------------- #

@pytest.fixture
def tmp_tickets(tmp_path, monkeypatch):
    """Point the tickets file at a temp dir so tests never touch real data."""
    path = tmp_path / "tickets.jsonl"
    monkeypatch.setattr(tools, "TICKETS_FILE", path)
    return path


def test_ticket_is_written_to_file(tmp_tickets):
    result = tools.create_maintenance_ticket(unit="3", issue="AC not cooling", priority="high")
    assert result["created"] is True

    lines = tmp_tickets.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["unit"] == "3"
    assert saved["issue"] == "AC not cooling"
    assert saved["priority"] == "high"
    assert saved["status"] == "open"
    assert saved["ticket_id"] == "MT-0001"


def test_ticket_ids_increment(tmp_tickets):
    tools.create_maintenance_ticket(unit="1", issue="leaky tap")
    second = tools.create_maintenance_ticket(unit="2", issue="broken lock")
    assert second["ticket"]["ticket_id"] == "MT-0002"
    assert len(tmp_tickets.read_text().strip().splitlines()) == 2


def test_default_priority_is_medium(tmp_tickets):
    result = tools.create_maintenance_ticket(unit="1", issue="squeaky door")
    assert result["ticket"]["priority"] == "medium"


def test_bad_unit_raises_and_writes_nothing(tmp_tickets):
    with pytest.raises(tools.ToolError) as exc:
        tools.create_maintenance_ticket(unit="99", issue="AC broken")
    # The message must tell Claude how to recover.
    assert "Valid units are" in str(exc.value)
    assert not tmp_tickets.exists()


def test_bad_priority_raises(tmp_tickets):
    with pytest.raises(tools.ToolError, match="Invalid priority"):
        tools.create_maintenance_ticket(unit="1", issue="AC broken", priority="catastrophic")
    assert not tmp_tickets.exists()


def test_empty_issue_raises(tmp_tickets):
    with pytest.raises(tools.ToolError, match="empty"):
        tools.create_maintenance_ticket(unit="1", issue="   ")


# --------------------------------------------------------------------------- #
# run_tool: the bridge the agent loop uses — must never raise
# --------------------------------------------------------------------------- #

def test_run_tool_returns_json_on_success():
    content, is_error = tools.run_tool("search_listings", {"area": "Maadi"})
    assert is_error is False
    assert json.loads(content)["match_count"] >= 1


def test_run_tool_converts_bad_unit_into_an_error_string(tmp_tickets):
    content, is_error = tools.run_tool(
        "create_maintenance_ticket", {"unit": "99", "issue": "AC broken"}
    )
    assert is_error is True
    assert content.startswith("ERROR:")
    assert "Valid units are" in content


def test_run_tool_handles_unknown_tool_name():
    content, is_error = tools.run_tool("delete_everything", {})
    assert is_error is True
    assert "Unknown tool" in content


def test_run_tool_handles_bad_argument_names():
    content, is_error = tools.run_tool("search_listings", {"neighbourhood": "Maadi"})
    assert is_error is True
    assert "bad arguments" in content


def test_run_tool_never_raises_on_garbage():
    # Whatever the model sends, the REPL must survive.
    for name, args in [
        ("search_listings", {"max_price": "not a number"}),
        ("create_maintenance_ticket", {}),
        ("search_listings", {"limit": 0}),
    ]:
        content, is_error = tools.run_tool(name, args)
        assert isinstance(content, str)
        assert isinstance(is_error, bool)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

def test_every_schema_has_a_matching_function():
    assert {t["name"] for t in tools.TOOLS} == set(tools.TOOL_FUNCTIONS)


def test_schemas_are_well_formed():
    for tool in tools.TOOLS:
        assert tool["description"].strip()
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert schema["properties"]
        for required in schema["required"]:
            assert required in schema["properties"]


# --------------------------------------------------------------------------- #
# Cost accounting
# --------------------------------------------------------------------------- #

def test_usage_adds_up():
    total = pricing.Usage(input_tokens=100, output_tokens=10, api_calls=1) + pricing.Usage(
        input_tokens=250, output_tokens=40, api_calls=1
    )
    assert total.input_tokens == 350
    assert total.output_tokens == 50
    assert total.api_calls == 2
    assert total.total_tokens == 400


def test_cost_matches_published_rates():
    # 1M input + 1M output on Opus 5 = $5 + $25
    usage = pricing.Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert usage.cost_usd("claude-opus-5") == pytest.approx(30.0)


def test_cached_input_is_cheaper_than_fresh_input():
    fresh = pricing.Usage(input_tokens=1_000_000).cost_usd("claude-opus-5")
    cached = pricing.Usage(cache_read_tokens=1_000_000).cost_usd("claude-opus-5")
    written = pricing.Usage(cache_write_tokens=1_000_000).cost_usd("claude-opus-5")
    assert cached == pytest.approx(fresh * 0.1)
    assert written == pytest.approx(fresh * 1.25)


def test_unknown_model_has_no_cost_estimate():
    assert pricing.Usage(input_tokens=10).cost_usd("claude-made-up-9") is None


def test_summary_mentions_calls_tokens_and_cost():
    usage = pricing.Usage(input_tokens=1842, output_tokens=312, api_calls=2,
                          tool_calls=["search_listings"])
    text = usage.summary("claude-opus-5")
    assert "api calls: 2" in text
    assert "1,842" in text
    assert "$0.01701" in text
    assert "search_listings" in text


def test_usage_reads_sdk_response_shape():
    class FakeUsage:
        input_tokens = 500
        output_tokens = 20
        cache_read_input_tokens = 0
        cache_creation_input_tokens = 0

    class FakeResponse:
        usage = FakeUsage()

    usage = pricing.Usage.from_response(FakeResponse())
    assert usage.input_tokens == 500
    assert usage.api_calls == 1
