import json

import pytest

from durable_agent import (
    ClosedRun,
    Event,
    EventType,
    FileStore,
    MemoryStore,
    StoreError,
)


@pytest.fixture(params=["memory", "file"])
def store(request, tmp_path):
    if request.param == "memory":
        return MemoryStore()
    return FileStore(tmp_path / "runs")


def test_an_event_round_trips():
    event = Event(EventType.CALL_SUCCEEDED, 3, "r1", 2, "charge", {"id": "x"}, 1.5)
    assert Event.from_dict(event.to_dict()) == event


def test_an_event_round_trips_through_json():
    event = Event(EventType.NOTE, 1, "r1", payload={"text": "hello"})
    assert Event.from_json(event.to_json()) == event


def test_event_json_keys_are_sorted_so_diffs_are_readable():
    keys = list(json.loads(Event(EventType.NOTE).to_json()))
    assert keys == sorted(keys)


def test_an_unknown_event_type_is_rejected():
    with pytest.raises(ValueError):
        Event.from_dict({"type": "telepathy"})


def test_events_are_frozen():
    with pytest.raises(AttributeError):
        Event(EventType.NOTE).type = EventType.RUN_FAILED


def test_appending_assigns_sequence_numbers(store):
    for _ in range(3):
        store.append("r1", Event(EventType.NOTE))
    assert [event.sequence for event in store.read("r1")] == [1, 2, 3]


def test_appending_stamps_the_run_id(store):
    stored = store.append("r1", Event(EventType.NOTE))
    assert stored.run_id == "r1"


def test_reading_an_unknown_run_is_empty_not_an_error(store):
    assert store.read("never-existed") == []


def test_runs_are_listed(store):
    store.append("b", Event(EventType.NOTE))
    store.append("a", Event(EventType.NOTE))
    assert store.runs() == ["a", "b"]


def test_runs_of_an_empty_store_is_empty(store):
    assert store.runs() == []


def test_a_run_is_not_finished_until_it_ends(store):
    store.append("r1", Event(EventType.RUN_STARTED))
    assert not store.is_finished("r1")
    store.append("r1", Event(EventType.RUN_FINISHED))
    assert store.is_finished("r1")


def test_a_failed_run_counts_as_finished(store):
    store.append("r1", Event(EventType.RUN_FAILED))
    assert store.is_finished("r1")


def test_nothing_may_be_appended_after_the_run_ends(store):
    store.append("r1", Event(EventType.RUN_FINISHED))
    with pytest.raises(ClosedRun, match="already ended"):
        store.append("r1", Event(EventType.NOTE))


def test_the_closed_message_names_the_run_and_the_event(store):
    store.append("r1", Event(EventType.RUN_FINISHED))
    with pytest.raises(ClosedRun) as caught:
        store.append("r1", Event(EventType.CALL_REQUESTED))
    assert "r1" in str(caught.value)
    assert "call_requested" in str(caught.value)


def test_runs_do_not_interfere(store):
    store.append("a", Event(EventType.NOTE, name="first"))
    store.append("b", Event(EventType.NOTE, name="second"))
    assert [e.name for e in store.read("a")] == ["first"]


def test_last_sequence_of_an_empty_run_is_zero(store):
    assert store.last_sequence("nothing") == 0


def test_last_sequence_tracks_appends(store):
    store.append("r1", Event(EventType.NOTE))
    store.append("r1", Event(EventType.NOTE))
    assert store.last_sequence("r1") == 2


def test_a_file_store_survives_being_reopened(tmp_path):
    first = FileStore(tmp_path / "runs")
    first.append("r1", Event(EventType.RUN_STARTED))
    first.append("r1", Event(EventType.NOTE, name="hello"))
    second = FileStore(tmp_path / "runs")
    assert [event.name for event in second.read("r1")] == ["", "hello"]


def test_a_file_store_creates_its_directory(tmp_path):
    FileStore(tmp_path / "deep" / "nested")
    assert (tmp_path / "deep" / "nested").is_dir()


def test_a_torn_last_line_does_not_lose_the_rest(tmp_path):
    # The normal shape of a crash during a write. Everything before the torn
    # line is still true, so the run resumes from there rather than refusing
    # to load at all.
    store = FileStore(tmp_path / "runs")
    store.append("r1", Event(EventType.RUN_STARTED))
    store.append("r1", Event(EventType.NOTE, name="kept"))
    path = store.path_for("r1")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "note", "seq')
    events = FileStore(tmp_path / "runs").read("r1")
    assert [event.name for event in events] == ["", "kept"]


def test_a_torn_line_does_not_stop_appending(tmp_path):
    store = FileStore(tmp_path / "runs")
    store.append("r1", Event(EventType.RUN_STARTED))
    with store.path_for("r1").open("a", encoding="utf-8") as handle:
        handle.write("{broken")
    store.append("r1", Event(EventType.NOTE, name="after"))
    assert "after" in [event.name for event in store.read("r1")]


def test_blank_lines_are_ignored(tmp_path):
    store = FileStore(tmp_path / "runs")
    store.append("r1", Event(EventType.NOTE))
    with store.path_for("r1").open("a", encoding="utf-8") as handle:
        handle.write("\n\n")
    assert len(store.read("r1")) == 1


def test_a_run_id_that_is_not_a_safe_filename_is_rejected(tmp_path):
    store = FileStore(tmp_path / "runs")
    for bad in ("../escape", "a/b", "", 'q"uote'):
        with pytest.raises(StoreError, match="file name"):
            store.append(bad, Event(EventType.NOTE))


def test_fsync_can_be_switched_off(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    store.append("r1", Event(EventType.NOTE))
    assert len(store.read("r1")) == 1


def test_the_file_is_one_json_object_per_line(tmp_path):
    store = FileStore(tmp_path / "runs")
    for _ in range(3):
        store.append("r1", Event(EventType.NOTE))
    lines = store.path_for("r1").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert all(json.loads(line)["type"] == "note" for line in lines)


def test_healing_drops_only_the_torn_line(tmp_path):
    store = FileStore(tmp_path / "runs")
    for index in range(3):
        store.append("r1", Event(EventType.NOTE, name=f"n{index}"))
    with store.path_for("r1").open("a", encoding="utf-8") as handle:
        handle.write('{"type": "note", "seq')
    store.append("r1", Event(EventType.NOTE, name="after"))
    assert [e.name for e in store.read("r1")] == ["n0", "n1", "n2", "after"]


def test_healing_handles_a_write_cut_mid_line_without_a_newline(tmp_path):
    store = FileStore(tmp_path / "runs")
    store.append("r1", Event(EventType.NOTE, name="kept"))
    path = store.path_for("r1")
    raw = path.read_bytes()
    path.write_bytes(raw + b'{"type": "no')
    store.append("r1", Event(EventType.NOTE, name="after"))
    assert [e.name for e in store.read("r1")] == ["kept", "after"]


def test_healing_a_file_that_is_only_a_torn_line_leaves_nothing(tmp_path):
    store = FileStore(tmp_path / "runs")
    store.path_for("r1").write_bytes(b'{"type": "no')
    store.append("r1", Event(EventType.NOTE, name="first"))
    assert [e.name for e in store.read("r1")] == ["first"]


def test_sequence_numbers_stay_contiguous_after_healing(tmp_path):
    store = FileStore(tmp_path / "runs")
    store.append("r1", Event(EventType.NOTE))
    with store.path_for("r1").open("a", encoding="utf-8") as handle:
        handle.write("{torn")
    store.append("r1", Event(EventType.NOTE))
    assert [e.sequence for e in store.read("r1")] == [1, 2]


def test_a_clean_file_is_not_rewritten(tmp_path):
    store = FileStore(tmp_path / "runs")
    store.append("r1", Event(EventType.NOTE))
    before = store.path_for("r1").read_bytes()
    assert store._heal(store.path_for("r1")) == 0
    assert store.path_for("r1").read_bytes() == before
