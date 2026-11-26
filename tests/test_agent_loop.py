"""Tests for the agent loop, using a fake Claude client.

No network. We hand the loop a scripted sequence of responses and check that it
runs the tools, shapes the messages correctly, and recovers from tool errors.
"""

import json
from dataclasses import dataclass, field

import pytest

from rental_desk.agent import RentalDeskAgent


# --- minimal stand-ins for the SDK's response objects --------------------- #

@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    name: str
    input: dict
    id: str = "toolu_test"
    type: str = "tool_use"


@dataclass
class FakeUsage:
    input_tokens: int = 100
    output_tokens: int = 20
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


@dataclass
class FakeResponse:
    content: list
    stop_reason: str
    usage: FakeUsage = field(default_factory=FakeUsage)
    stop_details: object = None


class FakeMessages:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("loop made more API calls than the script provided")
        return self.script.pop(0)


class FakeClient:
    def __init__(self, script):
        self.messages = FakeMessages(script)


def agent_with(script, monkeypatch, **kwargs):
    agent = object.__new__(RentalDeskAgent)   # skip __init__ (it builds a real client)
    agent.client = FakeClient(script)
    agent.model = kwargs.get("model", "claude-opus-5")
    agent.effort = kwargs.get("effort", "medium")
    agent.verbose = False
    agent.messages = []
    from rental_desk.pricing import Usage
    agent.session_usage = Usage()
    return agent


# --- tests ---------------------------------------------------------------- #

def test_plain_answer_makes_one_api_call(monkeypatch):
    agent = agent_with([FakeResponse([TextBlock("Hello.")], "end_turn")], monkeypatch)
    answer, usage = agent.send("hi")
    assert answer == "Hello."
    assert usage.api_calls == 1
    assert usage.tool_calls == []


def test_one_tool_call_round_trip(monkeypatch):
    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {"area": "Maadi", "rooms": 1})], "tool_use"),
        FakeResponse([TextBlock("Unit 6 is 9,000 EGP/month.")], "end_turn"),
    ], monkeypatch)

    answer, usage = agent.send("anything 1-bed in Maadi?")

    assert "Unit 6" in answer
    assert usage.api_calls == 2
    assert usage.tool_calls == ["search_listings"]

    # Message shape: user, assistant(tool_use), user(tool_result), assistant(text)
    roles = [m["role"] for m in agent.messages]
    assert roles == ["user", "assistant", "user", "assistant"]

    result_block = agent.messages[2]["content"][0]
    assert result_block["type"] == "tool_result"
    assert result_block["tool_use_id"] == "toolu_test"
    assert result_block["is_error"] is False
    assert json.loads(result_block["content"])["match_count"] == 1


def test_multi_step_search_then_ticket(monkeypatch, tmp_path):
    from rental_desk import tools
    monkeypatch.setattr(tools, "TICKETS_FILE", tmp_path / "tickets.jsonl")

    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {"area": "Nasr City"})], "tool_use"),
        FakeResponse([ToolUseBlock("create_maintenance_ticket",
                                   {"unit": "3", "issue": "AC not cooling", "priority": "high"})], "tool_use"),
        FakeResponse([TextBlock("Filed MT-0001 for unit 3.")], "end_turn"),
    ], monkeypatch)

    answer, usage = agent.send("the AC in the Makram Ebeid flat is broken")

    assert usage.api_calls == 3
    assert usage.tool_calls == ["search_listings", "create_maintenance_ticket"]
    assert "MT-0001" in answer
    assert (tmp_path / "tickets.jsonl").exists()


def test_tool_error_is_passed_back_and_loop_continues(monkeypatch, tmp_path):
    from rental_desk import tools
    monkeypatch.setattr(tools, "TICKETS_FILE", tmp_path / "tickets.jsonl")

    agent = agent_with([
        # Claude guesses a unit that doesn't exist.
        FakeResponse([ToolUseBlock("create_maintenance_ticket",
                                   {"unit": "99", "issue": "AC broken"})], "tool_use"),
        # It reads the error and asks instead of crashing.
        FakeResponse([TextBlock("There's no unit 99. Which unit did you mean?")], "end_turn"),
    ], monkeypatch)

    answer, usage = agent.send("AC in unit 99 is broken")

    assert "unit 99" in answer
    assert usage.tool_calls == ["create_maintenance_ticket!"]   # ! marks an error

    error_result = agent.messages[2]["content"][0]
    assert error_result["is_error"] is True
    assert "Valid units are" in error_result["content"]
    assert not (tmp_path / "tickets.jsonl").exists()


def test_parallel_tool_calls_return_in_one_message(monkeypatch):
    agent = agent_with([
        FakeResponse([
            ToolUseBlock("search_listings", {"area": "Maadi"}, id="toolu_a"),
            ToolUseBlock("search_listings", {"area": "Zamalek"}, id="toolu_b"),
        ], "tool_use"),
        FakeResponse([TextBlock("Compared both areas.")], "end_turn"),
    ], monkeypatch)

    agent.send("compare Maadi and Zamalek")

    results = agent.messages[2]["content"]
    assert len(results) == 2                                  # both in ONE message
    assert [r["tool_use_id"] for r in results] == ["toolu_a", "toolu_b"]


def test_assistant_message_keeps_the_whole_block_list(monkeypatch):
    """If we stored only the text, the tool_use block would be lost -> HTTP 400."""
    tool_block = ToolUseBlock("search_listings", {"area": "Dokki"})
    agent = agent_with([
        FakeResponse([TextBlock("Let me check."), tool_block], "tool_use"),
        FakeResponse([TextBlock("Two flats in Dokki.")], "end_turn"),
    ], monkeypatch)

    agent.send("flats in Dokki?")

    stored = agent.messages[1]["content"]
    assert tool_block in stored
    assert len(stored) == 2


def test_runaway_loop_is_capped(monkeypatch):
    from rental_desk import agent as agent_module
    monkeypatch.setattr(agent_module, "MAX_TURNS", 3)

    agent = agent_with(
        [FakeResponse([ToolUseBlock("search_listings", {})], "tool_use") for _ in range(3)],
        monkeypatch,
    )
    answer, usage = agent.send("loop forever")
    assert "gave up" in answer
    assert usage.api_calls == 3


def test_refusal_stops_cleanly(monkeypatch):
    @dataclass
    class Details:
        explanation: str = "not something I can help with"

    agent = agent_with(
        [FakeResponse([], "refusal", stop_details=Details())], monkeypatch
    )
    answer, _ = agent.send("...")
    assert "declined" in answer


def test_api_error_does_not_leave_a_dangling_user_message(monkeypatch):
    import anthropic

    class ExplodingMessages:
        def create(self, **kwargs):
            raise anthropic.APIConnectionError(request=None)

    class ExplodingClient:
        messages = ExplodingMessages()

    agent = agent_with([], monkeypatch)
    agent.client = ExplodingClient()

    answer, usage = agent.send("hi")
    assert "Connection error" in answer
    assert agent.messages == []          # conversation stays valid for a retry
    assert usage.api_calls == 0


def test_effort_and_tools_are_sent_on_every_call(monkeypatch):
    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {})], "tool_use"),
        FakeResponse([TextBlock("done")], "end_turn"),
    ], monkeypatch, effort="low")

    agent.send("what's available?")

    for call in agent.client.messages.calls:
        assert call["output_config"] == {"effort": "low"}
        assert [t["name"] for t in call["tools"]] == ["search_listings", "create_maintenance_ticket"]
        assert "front desk agent" in call["system"].lower()


def test_session_usage_accumulates_across_requests(monkeypatch):
    agent = agent_with([
        FakeResponse([TextBlock("a")], "end_turn"),
        FakeResponse([TextBlock("b")], "end_turn"),
    ], monkeypatch)

    agent.send("one")
    agent.send("two")
    assert agent.session_usage.api_calls == 2
    assert agent.session_usage.input_tokens == 200
