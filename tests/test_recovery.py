import pytest

from durable_agent import (
    Event,
    EventType,
    OnDoubt,
    Recovery,
    ToolPolicy,
    fold,
    idempotency_key,
)


def in_doubt(name="charge", key="k1", attempts=1, step=1):
    log = []
    for index in range(attempts):
        log.append(
            Event(EventType.CALL_REQUESTED, index * 2 + 1, "r1", step, name, {"key": key})
        )
        if index < attempts - 1:
            log.append(
                Event(EventType.CALL_FAILED, index * 2 + 2, "r1", step, name, {"key": key})
            )
    return fold(log)


def test_a_tool_declared_idempotent_is_retried():
    recovery = Recovery({"search": ToolPolicy("search", idempotent=True)})
    resolutions = recovery.resolve(in_doubt("search"))
    assert resolutions[0].action is OnDoubt.RETRY


def test_a_tool_not_declared_idempotent_asks_a_human():
    # The default is deliberately the expensive one: a needless question
    # wastes a minute, a duplicated refund costs money and trust.
    recovery = Recovery({"charge": ToolPolicy("charge", idempotent=False)})
    assert recovery.resolve(in_doubt("charge"))[0].action is OnDoubt.ASK


def test_an_unknown_tool_asks_a_human():
    assert Recovery().resolve(in_doubt("never-seen"))[0].action is OnDoubt.ASK


def test_an_explicit_on_doubt_overrides_idempotency():
    recovery = Recovery(
        {"email": ToolPolicy("email", idempotent=True, on_doubt=OnDoubt.ABANDON)}
    )
    assert recovery.resolve(in_doubt("email"))[0].action is OnDoubt.ABANDON


def test_abandon_is_available_for_effects_that_do_not_matter():
    recovery = Recovery({"log_metric": ToolPolicy("log_metric", on_doubt=OnDoubt.ABANDON)})
    assert recovery.resolve(in_doubt("log_metric"))[0].action is OnDoubt.ABANDON


def test_too_many_attempts_escalates_to_a_human_whatever_the_policy():
    # An idempotent call that has already failed three times is not a
    # retrying problem any more.
    recovery = Recovery({"search": ToolPolicy("search", idempotent=True, max_attempts=3)})
    resolution = recovery.resolve(in_doubt("search", attempts=3))[0]
    assert resolution.action is OnDoubt.ASK
    assert "3 attempts" in resolution.reason


def test_under_the_attempt_limit_the_policy_still_applies():
    recovery = Recovery({"search": ToolPolicy("search", idempotent=True, max_attempts=3)})
    assert recovery.resolve(in_doubt("search", attempts=2))[0].action is OnDoubt.RETRY


def test_a_clean_run_needs_no_decisions():
    log = [
        Event(EventType.CALL_REQUESTED, 1, "r1", 1, "a", {"key": "k"}),
        Event(EventType.CALL_SUCCEEDED, 2, "r1", 1, "a", {"key": "k"}),
    ]
    assert Recovery().resolve(fold(log)) == ()


def test_resolutions_come_back_in_step_order():
    log = [
        Event(EventType.CALL_REQUESTED, 1, "r1", 2, "b", {"key": "k2"}),
        Event(EventType.CALL_REQUESTED, 2, "r1", 1, "a", {"key": "k1"}),
    ]
    keys = [r.call.key for r in Recovery().resolve(fold(log))]
    assert keys == ["k1", "k2"]


def test_needs_a_human_filters_to_the_ask_rows():
    recovery = Recovery(
        {
            "search": ToolPolicy("search", idempotent=True),
            "charge": ToolPolicy("charge", idempotent=False),
        }
    )
    log = [
        Event(EventType.CALL_REQUESTED, 1, "r1", 1, "search", {"key": "k1"}),
        Event(EventType.CALL_REQUESTED, 2, "r1", 2, "charge", {"key": "k2"}),
    ]
    asked = recovery.needs_a_human(fold(log))
    assert [r.call.key for r in asked] == ["k2"]


def test_a_resolution_explains_itself():
    recovery = Recovery({"search": ToolPolicy("search", idempotent=True)})
    text = str(recovery.resolve(in_doubt("search"))[0])
    assert "retry" in text
    assert "idempotent" in text


def test_the_reason_for_asking_names_the_missing_guarantee():
    recovery = Recovery({"charge": ToolPolicy("charge", idempotent=False)})
    assert "not declared idempotent" in recovery.resolve(in_doubt())[0].reason


def test_an_undeclared_tool_says_so_rather_than_inventing_a_declaration():
    # Both reach ASK, but only one of them can honestly say why.
    reason = Recovery().resolve(in_doubt("mystery"))[0].reason
    assert "no policy declared" in reason


def test_the_same_logical_call_gets_the_same_key():
    assert idempotency_key("r1", 2, "charge") == idempotency_key("r1", 2, "charge")


def test_different_steps_get_different_keys():
    assert idempotency_key("r1", 1, "charge") != idempotency_key("r1", 2, "charge")


def test_different_runs_get_different_keys():
    assert idempotency_key("r1", 1, "charge") != idempotency_key("r2", 1, "charge")


def test_an_explicit_attempt_makes_a_new_key():
    # For the deliberate "do it again for real" case, which is not a replay.
    assert idempotency_key("r1", 1, "c") != idempotency_key("r1", 1, "c", attempt=1)


def test_the_key_does_not_depend_on_a_clock_or_a_counter():
    # A key that changes between attempts gives a remote service no way to
    # recognise the duplicate, which is why "we send an idempotency key"
    # so often prevents nothing.
    keys = {idempotency_key("r1", 3, "charge") for _ in range(100)}
    assert len(keys) == 1


def test_a_policy_is_frozen():
    with pytest.raises(AttributeError):
        ToolPolicy("x").idempotent = True
