import pytest

from durable_agent import (
    Agent,
    FileStore,
    ManualClock,
    MemoryStore,
    NeedsApproval,
    Phase,
    ToolPolicy,
)

from .conftest import Ledger


def test_a_run_gets_an_id(agent):
    assert len(agent.start()) == 12


def test_an_explicit_id_is_used(agent):
    assert agent.start("my-run") == "my-run"


def test_starting_the_same_run_twice_is_refused(agent):
    agent.start("r1")
    with pytest.raises(ValueError, match="already exists"):
        agent.start("r1")


def test_inputs_are_written_into_the_log(agent):
    agent.start("r1", customer="C-9")
    assert agent.store.read("r1")[0].payload["customer"] == "C-9"


def test_a_call_runs_the_tool(agent, search):
    agent.start("r1")
    assert agent.call("r1", "search", q="refund") == ["T-1", "T-2"]
    assert search.count == 1


def test_a_call_is_written_down_before_and_after(agent):
    agent.start("r1")
    agent.call("r1", "search", q="x")
    types = [event.type.value for event in agent.store.read("r1")]
    assert types == ["run_started", "call_requested", "call_succeeded"]


def test_a_repeated_call_returns_the_recorded_result_without_calling(agent, search):
    agent.start("r1")
    first = agent.call("r1", "search", q="x")
    second = agent.call("r1", "search", q="x")
    assert first == second
    assert search.count == 1


def test_the_tool_receives_the_idempotency_key(agent, search):
    agent.start("r1")
    agent.call("r1", "search", q="x")
    assert search.keys[0] == "r1:0:search"


def test_the_key_is_stable_across_replays(agent, search):
    agent.start("r1")
    agent.begin_step("r1", 3)
    agent.call("r1", "search", q="x")
    assert search.keys == ["r1:3:search"]


def test_calls_at_different_steps_are_distinct(agent, search):
    agent.start("r1")
    agent.begin_step("r1", 1)
    agent.call("r1", "search", q="x")
    agent.begin_step("r1", 2)
    agent.call("r1", "search", q="x")
    assert search.count == 2


def test_an_unknown_tool_is_an_error(agent):
    agent.start("r1")
    with pytest.raises(KeyError, match="no tool named"):
        agent.call("r1", "telepathy")


def test_a_failing_tool_is_recorded_and_re_raised(agent):
    agent.register("flaky", Ledger("flaky", fail_times=5))
    agent.start("r1")
    with pytest.raises(RuntimeError, match="flaky is down"):
        agent.call("r1", "flaky")
    state = agent.state("r1")
    assert state.calls["r1:0:flaky"].failed
    assert "RuntimeError" in state.calls["r1:0:flaky"].error


def test_a_failure_is_not_in_doubt(agent):
    agent.register("flaky", Ledger("flaky", fail_times=5))
    agent.start("r1")
    with pytest.raises(RuntimeError):
        agent.call("r1", "flaky")
    assert agent.state("r1").in_doubt == ()


def test_a_finished_run_rejects_more_calls(agent):
    agent.start("r1")
    agent.finish("r1", {"ok": True})
    with pytest.raises(RuntimeError, match="already ended"):
        agent.call("r1", "search", q="x")


def test_finishing_records_the_result(agent):
    agent.start("r1")
    state = agent.finish("r1", {"tickets": 2})
    assert state.phase is Phase.FINISHED
    assert state.result == {"tickets": 2}


def test_failing_records_the_error(agent):
    agent.start("r1")
    state = agent.fail("r1", "gave up after 5 steps")
    assert state.phase is Phase.FAILED
    assert "gave up" in state.error


def test_notes_land_in_the_log(agent):
    agent.start("r1")
    agent.note("r1", "the customer is in Lahore")
    assert agent.state("r1").notes == ["the customer is in Lahore"]


def test_a_tool_needing_approval_stops_the_run(agent):
    agent.require_approval = frozenset({"charge"})
    agent.start("r1")
    with pytest.raises(NeedsApproval) as caught:
        agent.call("r1", "charge", amount=5000)
    assert caught.value.state.phase is Phase.WAITING_FOR_APPROVAL


def test_an_approval_request_makes_no_call(agent, charge):
    agent.require_approval = frozenset({"charge"})
    agent.start("r1")
    with pytest.raises(NeedsApproval):
        agent.call("r1", "charge", amount=5000)
    assert charge.count == 0


def test_the_call_goes_through_once_approved(agent, charge):
    agent.require_approval = frozenset({"charge"})
    agent.start("r1")
    with pytest.raises(NeedsApproval) as caught:
        agent.call("r1", "charge", amount=5000)
    agent.approve("r1", caught.value.name)
    assert agent.call("r1", "charge", amount=5000) == {"id": "ch_1"}
    assert charge.count == 1


def test_approval_is_per_call_not_per_tool(agent, charge):
    agent.require_approval = frozenset({"charge"})
    agent.start("r1")
    agent.begin_step("r1", 1)
    with pytest.raises(NeedsApproval) as caught:
        agent.call("r1", "charge", amount=10)
    agent.approve("r1", caught.value.name)
    agent.call("r1", "charge", amount=10)
    agent.begin_step("r1", 2)
    with pytest.raises(NeedsApproval):
        agent.call("r1", "charge", amount=999999)
    assert charge.count == 1


def test_an_approved_call_still_replays_without_re_running(agent, charge):
    agent.require_approval = frozenset({"charge"})
    agent.start("r1")
    with pytest.raises(NeedsApproval) as caught:
        agent.call("r1", "charge", amount=10)
    agent.approve("r1", caught.value.name)
    agent.call("r1", "charge", amount=10)
    agent.call("r1", "charge", amount=10)
    assert charge.count == 1


def test_unfinished_lists_runs_that_stopped(agent):
    agent.start("done")
    agent.finish("done")
    agent.start("stuck")
    assert agent.unfinished() == ["stuck"]


def test_unfinished_is_empty_when_everything_ended(agent):
    agent.start("a")
    agent.finish("a")
    assert agent.unfinished() == []


def test_results_that_json_cannot_hold_are_kept_as_a_repr(agent):
    agent.register("weird", lambda idempotency_key: object())
    agent.start("r1")
    agent.call("r1", "weird")
    assert "object object at" in agent.state("r1").result_for("r1:0:weird")


def test_a_tuple_result_comes_back_as_a_list_on_replay(agent):
    # An honest limitation of a JSON log: the first call returns a tuple and
    # the replay returns a list. Documented rather than hidden, because a
    # caller that does `a, b = result` will not notice until it crashes.
    agent.register("pair", lambda idempotency_key: (1, 2))
    agent.start("r1")
    assert agent.call("r1", "pair") == (1, 2)
    assert agent.call("r1", "pair") == [1, 2]


def test_nested_structures_survive(agent):
    agent.register("deep", lambda idempotency_key: {"a": [{"b": 1}]})
    agent.start("r1")
    agent.call("r1", "deep")
    assert agent.state("r1").result_for("r1:0:deep") == {"a": [{"b": 1}]}


def test_a_run_survives_a_new_agent_object(tmp_path, search):
    store = FileStore(tmp_path / "runs")
    first = Agent(store=store, clock=ManualClock())
    first.register("search", search, policy=ToolPolicy("search", idempotent=True))
    first.start("r1")
    first.call("r1", "search", q="x")

    second = Agent(store=FileStore(tmp_path / "runs"), clock=ManualClock())
    second.register("search", search, policy=ToolPolicy("search", idempotent=True))
    assert second.call("r1", "search", q="x") == ["T-1", "T-2"]
    assert search.count == 1


def test_registering_a_policy_updates_recovery():
    agent = Agent(store=MemoryStore())
    agent.register("x", lambda idempotency_key: 1, policy=ToolPolicy("x", idempotent=True))
    assert agent.recovery.policy_for("x").idempotent


def test_require_approval_accepts_a_plain_collection():
    agent = Agent(store=MemoryStore(), require_approval=["charge"])
    assert agent.require_approval == frozenset({"charge"})


def test_resuming_a_run_that_never_existed_is_an_error(agent):
    with pytest.raises(KeyError, match="no run named"):
        agent.resume("ghost")


def test_resuming_a_finished_run_returns_it_unchanged(agent):
    agent.start("r1")
    agent.finish("r1")
    before = len(agent.store.read("r1"))
    agent.resume("r1")
    assert len(agent.store.read("r1")) == before


def test_resuming_a_clean_run_changes_nothing(agent):
    agent.start("r1")
    agent.call("r1", "search", q="x")
    before = len(agent.store.read("r1"))
    agent.resume("r1")
    assert len(agent.store.read("r1")) == before
