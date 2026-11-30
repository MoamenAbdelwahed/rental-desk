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
class FakeHTTPResponse:
    """Just enough of an httpx response for anthropic.APIStatusError."""
    status_code: int
    headers: dict = field(default_factory=dict)
    request: object = None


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
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item          # lets a failure land on the 2nd call, not just the 1st
        return item

    def queue(self, *responses):
        """Append more responses, to continue a conversation after a failure."""
        self.script.extend(responses)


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


def assert_history_is_sendable(messages):
    """Every tool_use is answered by a matching tool_result in the next message.

    Note this is STRICTER than the API, measured 2026-11-30 (see NOTES.md, E2):
    the API accepts results spread across consecutive user messages, and only
    rejects a tool_use that is never answered before the next assistant turn.
    This checks the convention *this repo* follows — one message, all results —
    because that is what keeps Claude willing to request parallel calls.

    A history with a genuinely unanswered tool_use is rejected with HTTP 400,
    and stays rejected for every later request until the conversation is cleared.
    """
    pending: list[str] = []
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            assert not pending, f"tool_use ids never answered: {pending}"
            pending = [b.id for b in content if getattr(b, "type", None) == "tool_use"]
        elif isinstance(content, list):
            answered = [b["tool_use_id"] for b in content if b.get("type") == "tool_result"]
            assert answered == pending, f"expected results for {pending}, got {answered}"
            pending = []
        else:
            # A plain text user message may not follow an unanswered tool_use.
            assert not pending, f"text message sent while {pending} was unanswered"
    assert not pending, f"history ends on an unanswered tool_use: {pending}"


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


def test_api_error_on_the_very_first_call_leaves_nothing_behind(monkeypatch):
    """Narrow case: the request failed before anything was appended but the user
    message. See the mid-request tests at the bottom for the harder case."""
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


# --------------------------------------------------------------------------- #
# Regression: an API failure PART WAY THROUGH a request must not corrupt the
# conversation. The old code did `self.messages.pop()`, which removed the tool
# results instead of the user message, leaving a dangling tool_use — and every
# later request then failed with a 400 until you typed `reset`.
# --------------------------------------------------------------------------- #

def test_failure_on_the_second_call_rolls_back_the_whole_request(monkeypatch):
    import anthropic

    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {"area": "Maadi"})], "tool_use"),
        anthropic.APIConnectionError(request=None),      # fails AFTER a tool ran
    ], monkeypatch)

    answer, usage = agent.send("anything in Maadi?")

    assert "Connection error" in answer
    assert usage.api_calls == 1                # the first call was billed
    assert agent.messages == []                # nothing partial left behind
    assert_history_is_sendable(agent.messages)


def test_conversation_still_usable_after_a_midrequest_failure(monkeypatch):
    """The bug's real symptom: every LATER request broke, not just the failed one."""
    import anthropic

    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {"area": "Maadi"})], "tool_use"),
        anthropic.APIConnectionError(request=None),
    ], monkeypatch)
    agent.send("anything in Maadi?")

    # Next request, on the same agent — this is what used to 400 forever.
    agent.client.messages.queue(FakeResponse([TextBlock("Unit 6 is 9,000 EGP/month.")], "end_turn"))
    answer, _ = agent.send("what about a 1-bed?")

    assert "Unit 6" in answer
    assert [m["role"] for m in agent.messages] == ["user", "assistant"]
    assert_history_is_sendable(agent.messages)


def test_midrequest_failure_keeps_earlier_successful_turns(monkeypatch):
    """Rollback must cut to the start of THIS request, not wipe the history."""
    import anthropic

    agent = agent_with([
        FakeResponse([TextBlock("Hello.")], "end_turn"),
        FakeResponse([ToolUseBlock("search_listings", {"area": "Dokki"})], "tool_use"),
        anthropic.APIStatusError("overloaded", response=FakeHTTPResponse(529), body=None),
    ], monkeypatch)

    agent.send("hi")                               # succeeds: 2 messages
    good_history = list(agent.messages)
    answer, _ = agent.send("flats in Dokki?")      # fails on its 2nd call

    assert "529" in answer
    assert agent.messages == good_history          # earlier turn untouched
    assert_history_is_sendable(agent.messages)


def test_failure_after_two_tool_rounds_rolls_all_of_it_back(monkeypatch):
    import anthropic

    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {"rooms": 3}, id="toolu_a")], "tool_use"),
        FakeResponse([ToolUseBlock("search_listings", {"rooms": 2}, id="toolu_b")], "tool_use"),
        anthropic.APIConnectionError(request=None),
    ], monkeypatch)

    agent.send("compare 3-beds and 2-beds")

    assert agent.messages == []
    assert_history_is_sendable(agent.messages)


def test_every_successful_run_leaves_a_sendable_history(monkeypatch, tmp_path):
    """The invariant checker should also pass on the happy paths."""
    from rental_desk import tools
    monkeypatch.setattr(tools, "TICKETS_FILE", tmp_path / "tickets.jsonl")

    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {"area": "Nasr City"}, id="toolu_1")], "tool_use"),
        FakeResponse([
            ToolUseBlock("search_listings", {"area": "Maadi"}, id="toolu_2"),
            ToolUseBlock("create_maintenance_ticket", {"unit": "3", "issue": "AC"}, id="toolu_3"),
        ], "tool_use"),
        FakeResponse([TextBlock("Done.")], "end_turn"),
    ], monkeypatch)

    agent.send("search, then search and file a ticket")
    assert_history_is_sendable(agent.messages)


# --------------------------------------------------------------------------- #
# Regression: tokens billed on the refusal and API-error paths were missing from
# the session total.
# --------------------------------------------------------------------------- #

def test_session_total_includes_tokens_spent_before_an_api_error(monkeypatch):
    import anthropic

    agent = agent_with([
        FakeResponse([ToolUseBlock("search_listings", {})], "tool_use"),   # 100 in / 20 out
        anthropic.APIConnectionError(request=None),
    ], monkeypatch)

    _, usage = agent.send("anything?")

    assert usage.input_tokens == 100
    assert agent.session_usage.input_tokens == 100      # was 0 before the fix
    assert agent.session_usage.output_tokens == 20
    assert agent.session_usage.api_calls == 1


def test_session_total_includes_tokens_spent_on_a_refusal(monkeypatch):
    @dataclass
    class Details:
        explanation: str = "not something I can help with"

    agent = agent_with([FakeResponse([], "refusal", stop_details=Details())], monkeypatch)
    _, usage = agent.send("...")

    assert agent.session_usage.api_calls == 1
    assert agent.session_usage.input_tokens == usage.input_tokens == 100


def test_session_total_matches_the_sum_of_every_request(monkeypatch):
    """Whatever the mix of outcomes, the session total is the sum of the parts."""
    import anthropic

    agent = agent_with([
        FakeResponse([TextBlock("a")], "end_turn"),
        FakeResponse([ToolUseBlock("search_listings", {})], "tool_use"),
        anthropic.APIConnectionError(request=None),
        FakeResponse([TextBlock("c")], "end_turn"),
    ], monkeypatch)

    total = 0
    for text in ("one", "two", "three"):
        _, usage = agent.send(text)
        total += usage.input_tokens

    assert agent.session_usage.input_tokens == total
    assert agent.session_usage.api_calls == 3
