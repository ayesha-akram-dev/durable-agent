"""Crash the run at every point and check what the restart does."""

import pytest

from durable_agent import (
    Agent,
    Event,
    EventType,
    FileStore,
    ManualClock,
    NeedsDecision,
    OnDoubt,
    Phase,
    ToolPolicy,
)

from .conftest import Ledger


def build(tmp_path, ledgers=None):
    """An agent whose log is on disk, so a 'crash' is just a new object."""
    ledgers = ledgers or {}
    agent = Agent(store=FileStore(tmp_path / "runs"), clock=ManualClock())
    for name, (ledger, policy) in ledgers.items():
        agent.register(name, ledger, policy=policy)
    return agent


def ledgers():
    return {
        "search": (
            Ledger("search", result=["T-1"]),
            ToolPolicy("search", idempotent=True),
        ),
        "charge": (Ledger("charge", result={"id": "ch_1"}), ToolPolicy("charge")),
        "metric": (Ledger("metric"), ToolPolicy("metric", on_doubt=OnDoubt.ABANDON)),
    }


def crash(tmp_path, after_sequence):
    """Truncate the log to the first n events: what a crash leaves behind."""
    path = FileStore(tmp_path / "runs").path_for("r1")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:after_sequence]) + "\n", encoding="utf-8")


def test_a_crash_before_the_call_leaves_nothing_in_doubt(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 1)  # only run_started survives

    restarted = build(tmp_path, shared)
    state = restarted.resume("r1")
    assert state.in_doubt == ()
    assert state.phase is Phase.RUNNING


def test_a_crash_between_request_and_outcome_is_the_case_that_matters(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 2)  # run_started, call_requested

    restarted = build(tmp_path, shared)
    assert len(restarted.state("r1").in_doubt) == 1


def test_a_crash_after_the_call_completed_replays_without_repeating(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    charge = shared["charge"][0]
    assert charge.count == 1

    restarted = build(tmp_path, shared)
    restarted.resume("r1")
    assert restarted.call("r1", "charge", amount=100) == {"id": "ch_1"}
    assert charge.count == 1


def test_an_in_doubt_payment_stops_the_restart(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    with pytest.raises(NeedsDecision) as caught:
        restarted.resume("r1")
    assert caught.value.resolutions[0].action is OnDoubt.ASK
    assert "charge" in str(caught.value)


def test_an_in_doubt_payment_is_not_repeated_while_undecided(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    with pytest.raises(NeedsDecision):
        restarted.resume("r1")
    assert shared["charge"][0].count == 1


def test_a_human_saying_yes_lets_the_call_happen_again(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    restarted.resume("r1", ask=lambda resolution: True)
    restarted.call("r1", "charge", amount=100)
    assert shared["charge"][0].count == 2


def test_a_human_saying_no_marks_the_call_failed_and_does_not_repeat_it(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    state = restarted.resume("r1", ask=lambda resolution: False)
    assert state.in_doubt == ()
    assert "declined" in state.calls["r1:0:charge"].error
    assert shared["charge"][0].count == 1


def test_the_human_is_shown_what_the_call_was(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 2)

    seen = []
    build(tmp_path, shared).resume("r1", ask=lambda r: seen.append(r) or True)
    assert seen[0].call.name == "charge"
    assert "not declared idempotent" in seen[0].reason


def test_an_idempotent_call_is_retried_without_asking(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "search", q="x")
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    state = restarted.resume("r1")
    assert state.in_doubt  # still in doubt: the retry has not happened yet
    assert any("will be retried" in note for note in state.notes)


def test_the_retry_actually_re_runs_the_tool(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "search", q="x")
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    restarted.resume("r1")
    assert restarted.call("r1", "search", q="x") == ["T-1"]
    assert shared["search"][0].count == 2


def test_the_retry_reuses_the_same_idempotency_key(tmp_path):
    # The whole point: the remote service can recognise the duplicate.
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "search", q="x")
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    restarted.resume("r1")
    restarted.call("r1", "search", q="x")
    search = shared["search"][0]
    assert search.count == 2
    assert search.distinct_keys == 1


def test_an_abandonable_call_is_dropped_and_the_run_goes_on(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "metric", value=1)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    state = restarted.resume("r1")
    assert state.in_doubt == ()
    assert "abandoned" in state.calls["r1:0:metric"].error
    assert state.phase is Phase.RUNNING


def test_abandoning_leaves_a_record_of_the_gap(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "metric", value=1)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    restarted.resume("r1")
    types = [e.type for e in restarted.store.read("r1")]
    assert EventType.CALL_FAILED in types


def test_several_in_doubt_calls_are_each_decided(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.begin_step("r1", 1)
    agent.call("r1", "search", q="x")
    agent.begin_step("r1", 2)
    agent.call("r1", "metric", value=1)
    # Drop both outcomes: run_started, step, request, success, step, request
    crash(tmp_path, 6)
    path = FileStore(tmp_path / "runs").path_for("r1")
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(
        "\n".join(line for line in lines if '"call_succeeded"' not in line) + "\n",
        encoding="utf-8",
    )

    restarted = build(tmp_path, shared)
    state = restarted.resume("r1")
    assert state.in_doubt  # search retried, still unresolved
    assert "abandoned" in state.calls["r1:2:metric"].error


def test_resuming_twice_is_safe(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "metric", value=1)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    restarted.resume("r1")
    state = restarted.resume("r1")
    assert state.in_doubt == ()
    assert shared["metric"][0].count == 1


def test_a_crash_at_every_single_point_leaves_a_loadable_log(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.begin_step("r1", 1)
    agent.call("r1", "search", q="x")
    agent.begin_step("r1", 2)
    agent.call("r1", "charge", amount=10)
    agent.finish("r1", {"ok": True})
    full = FileStore(tmp_path / "runs").path_for("r1").read_text(encoding="utf-8")
    lines = full.splitlines()

    for cut in range(len(lines) + 1):
        path = FileStore(tmp_path / "runs").path_for("r1")
        path.write_text("\n".join(lines[:cut]) + ("\n" if cut else ""), encoding="utf-8")
        state = build(tmp_path, shared).state("r1")
        assert isinstance(state.summary(), str)
        assert state.phase in set(Phase)


def test_a_crash_mid_write_at_every_point_still_loads(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "search", q="x")
    agent.finish("r1")
    raw = FileStore(tmp_path / "runs").path_for("r1").read_bytes()

    for cut in range(1, len(raw)):
        path = FileStore(tmp_path / "runs").path_for("r1")
        path.write_bytes(raw[:cut])
        # Must not raise, whatever byte the power cut landed on.
        state = build(tmp_path, shared).state("r1")
        assert isinstance(state.summary(), str)


def test_a_run_interrupted_mid_write_can_still_be_appended_to(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "search", q="x")
    path = FileStore(tmp_path / "runs").path_for("r1")
    path.write_bytes(path.read_bytes()[:-20])

    restarted = build(tmp_path, shared)
    restarted.note("r1", "recovered")
    assert "recovered" in restarted.state("r1").notes


def test_the_log_is_the_only_state_needed(tmp_path):
    # No snapshot, no sidecar: a brand-new process with nothing but the
    # directory reaches the same conclusion.
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.begin_step("r1", 1)
    agent.call("r1", "search", q="x")
    expected = agent.state("r1").summary()
    assert build(tmp_path, ledgers()).state("r1").summary() == expected


def test_an_in_doubt_call_that_already_hit_its_attempt_limit_asks(tmp_path):
    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    store = agent.store
    for _ in range(3):
        store.append(
            "r1",
            Event(EventType.CALL_REQUESTED, name="search", payload={"key": "k"}),
        )
        store.append(
            "r1", Event(EventType.CALL_FAILED, name="search", payload={"key": "k"})
        )
    store.append(
        "r1", Event(EventType.CALL_REQUESTED, name="search", payload={"key": "k"})
    )
    restarted = build(tmp_path, shared)
    with pytest.raises(NeedsDecision, match="attempts"):
        restarted.resume("r1")


def test_a_denial_is_binding_not_advisory(tmp_path):
    # Without this the workflow simply reaches the same line again,
    # has_completed is false because the call failed rather than succeeded,
    # and the effect happens anyway. A "no" that the next loop iteration
    # overrules is not a no.
    from durable_agent import Declined

    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.start("r1")
    agent.call("r1", "charge", amount=100)
    crash(tmp_path, 2)

    restarted = build(tmp_path, shared)
    restarted.resume("r1", ask=lambda resolution: False)
    with pytest.raises(Declined, match="declined by a human"):
        restarted.call("r1", "charge", amount=100)
    assert shared["charge"][0].count == 1


def test_a_denied_approval_also_blocks_the_call(tmp_path):
    from durable_agent import Declined, NeedsApproval

    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.require_approval = frozenset({"charge"})
    agent.start("r1")
    with pytest.raises(NeedsApproval) as caught:
        agent.call("r1", "charge", amount=100)
    agent.deny("r1", caught.value.name, reason="too large")
    with pytest.raises(Declined):
        agent.call("r1", "charge", amount=100)
    assert shared["charge"][0].count == 0


def test_a_grant_after_a_denial_wins(tmp_path):
    # The log is ordered, so the last word is the one that counts.
    from durable_agent import NeedsApproval

    shared = ledgers()
    agent = build(tmp_path, shared)
    agent.require_approval = frozenset({"charge"})
    agent.start("r1")
    with pytest.raises(NeedsApproval):
        agent.call("r1", "charge", amount=100)
    agent.deny("r1", "r1:0:charge")
    agent.approve("r1", "r1:0:charge")
    assert agent.call("r1", "charge", amount=100) == {"id": "ch_1"}
