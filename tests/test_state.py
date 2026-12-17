from durable_agent import Event, EventType, Phase, fold


def events(*specs):
    out = []
    for index, (type_, name, payload) in enumerate(specs, start=1):
        out.append(
            Event(type_, index, "r1", payload.get("step", 0), name, payload)
        )
    return out


def test_an_empty_log_folds_to_a_new_run():
    state = fold([])
    assert state.phase is Phase.NEW
    assert state.step == 0


def test_a_started_run_is_running():
    assert fold(events((EventType.RUN_STARTED, "", {}))).phase is Phase.RUNNING


def test_the_step_tracks_the_last_step_started():
    state = fold(
        events(
            (EventType.RUN_STARTED, "", {}),
            (EventType.STEP_STARTED, "", {"step": 1}),
            (EventType.STEP_STARTED, "", {"step": 2}),
        )
    )
    assert state.step == 2


def test_a_completed_call_is_recorded_with_its_result():
    state = fold(
        events(
            (EventType.CALL_REQUESTED, "search", {"key": "k1"}),
            (EventType.CALL_SUCCEEDED, "search", {"key": "k1", "result": [1, 2]}),
        )
    )
    assert state.has_completed("k1")
    assert state.result_for("k1") == [1, 2]


def test_a_requested_call_with_no_outcome_is_in_doubt():
    # The only interesting state in the library: the log says the call was
    # about to happen and nothing says whether it did.
    state = fold(events((EventType.CALL_REQUESTED, "charge", {"key": "k1"})))
    assert len(state.in_doubt) == 1
    assert state.in_doubt[0].key == "k1"


def test_a_completed_call_is_not_in_doubt():
    state = fold(
        events(
            (EventType.CALL_REQUESTED, "charge", {"key": "k1"}),
            (EventType.CALL_SUCCEEDED, "charge", {"key": "k1"}),
        )
    )
    assert state.in_doubt == ()


def test_a_failed_call_is_not_in_doubt():
    # Failure is an answer. Only silence is doubt.
    state = fold(
        events(
            (EventType.CALL_REQUESTED, "charge", {"key": "k1"}),
            (EventType.CALL_FAILED, "charge", {"key": "k1", "error": "boom"}),
        )
    )
    assert state.in_doubt == ()
    assert state.calls["k1"].error == "boom"


def test_a_retry_after_a_failure_puts_the_call_back_in_doubt():
    state = fold(
        events(
            (EventType.CALL_REQUESTED, "charge", {"key": "k1"}),
            (EventType.CALL_FAILED, "charge", {"key": "k1", "error": "boom"}),
            (EventType.CALL_REQUESTED, "charge", {"key": "k1"}),
        )
    )
    assert len(state.in_doubt) == 1
    assert state.calls["k1"].attempts == 2


def test_attempts_are_counted():
    state = fold(
        events(
            (EventType.CALL_REQUESTED, "charge", {"key": "k1"}),
            (EventType.CALL_FAILED, "charge", {"key": "k1"}),
            (EventType.CALL_REQUESTED, "charge", {"key": "k1"}),
            (EventType.CALL_FAILED, "charge", {"key": "k1"}),
            (EventType.CALL_REQUESTED, "charge", {"key": "k1"}),
        )
    )
    assert state.calls["k1"].attempts == 3


def test_a_success_arriving_without_a_request_is_still_recorded():
    # Logs can be assembled from more than one writer; folding must not
    # depend on having seen the request.
    state = fold(events((EventType.CALL_SUCCEEDED, "x", {"key": "k1", "result": 1})))
    assert state.result_for("k1") == 1


def test_calls_default_their_key_to_the_tool_name():
    state = fold(events((EventType.CALL_REQUESTED, "search", {})))
    assert "search" in state.calls


def test_an_approval_request_pauses_the_run():
    state = fold(events((EventType.APPROVAL_REQUESTED, "refund:1", {})))
    assert state.phase is Phase.WAITING_FOR_APPROVAL
    assert state.pending_approval == "refund:1"


def test_granting_approval_resumes_the_run():
    state = fold(
        events(
            (EventType.APPROVAL_REQUESTED, "refund:1", {}),
            (EventType.APPROVAL_GRANTED, "refund:1", {}),
        )
    )
    assert state.phase is Phase.RUNNING
    assert state.approvals["refund:1"] is True
    assert state.pending_approval == ""


def test_denying_approval_also_resumes_but_records_the_no():
    state = fold(
        events(
            (EventType.APPROVAL_REQUESTED, "refund:1", {}),
            (EventType.APPROVAL_DENIED, "refund:1", {}),
        )
    )
    assert state.approvals["refund:1"] is False
    assert state.phase is Phase.RUNNING


def test_notes_are_kept_in_order():
    state = fold(
        events(
            (EventType.NOTE, "", {"text": "first"}),
            (EventType.NOTE, "", {"text": "second"}),
        )
    )
    assert state.notes == ["first", "second"]


def test_a_finished_run_carries_its_result():
    state = fold(events((EventType.RUN_FINISHED, "", {"result": {"ok": True}})))
    assert state.phase is Phase.FINISHED
    assert state.result == {"ok": True}
    assert state.finished


def test_a_failed_run_carries_its_error():
    state = fold(events((EventType.RUN_FAILED, "", {"error": "gave up"})))
    assert state.phase is Phase.FAILED
    assert state.error == "gave up"
    assert state.finished


def test_folding_is_deterministic():
    log = events(
        (EventType.RUN_STARTED, "", {}),
        (EventType.CALL_REQUESTED, "a", {"key": "k"}),
        (EventType.CALL_SUCCEEDED, "a", {"key": "k", "result": 1}),
    )
    assert fold(log).summary() == fold(log).summary()


def test_folding_a_prefix_gives_the_state_at_that_point():
    # Replaying the first n events is exactly what a crash leaves behind, so
    # every prefix has to fold to something sensible.
    log = events(
        (EventType.RUN_STARTED, "", {}),
        (EventType.CALL_REQUESTED, "a", {"key": "k"}),
        (EventType.CALL_SUCCEEDED, "a", {"key": "k", "result": 1}),
        (EventType.RUN_FINISHED, "", {}),
    )
    for cut in range(len(log) + 1):
        state = fold(log[:cut])
        assert isinstance(state.summary(), str)
    assert fold(log[:2]).in_doubt
    assert not fold(log[:3]).in_doubt


def test_the_sequence_follows_the_last_event():
    log = events((EventType.NOTE, "", {}), (EventType.NOTE, "", {}))
    assert fold(log).sequence == 2


def test_result_for_an_unknown_key_is_none():
    assert fold([]).result_for("nope") is None


def test_result_for_an_incomplete_call_is_none():
    state = fold(events((EventType.CALL_REQUESTED, "a", {"key": "k"})))
    assert state.result_for("k") is None


def test_the_summary_names_the_phase_and_the_counts():
    state = fold(
        events(
            (EventType.RUN_STARTED, "", {}),
            (EventType.CALL_SUCCEEDED, "a", {"key": "k"}),
            (EventType.CALL_REQUESTED, "b", {"key": "k2"}),
        )
    )
    text = state.summary()
    assert "running" in text
    assert "1 calls done" in text
    assert "1 in doubt" in text
