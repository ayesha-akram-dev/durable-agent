"""The properties that stop a durable log being quadratic in its own history.

Each of these was a real defect. The first version re-read and re-parsed the
whole file on every append; the second folded the entire log on every call;
the third reopened the file to find out what it had just written. Together
they made a 200-step run take 6.4 seconds and hid the cost of fsync
completely. The tests below pin the fixes rather than the timings.
"""


import pytest

from durable_agent import (
    Agent,
    Event,
    EventType,
    FileStore,
    ManualClock,
    MemoryStore,
    ToolPolicy,
)


def tool(idempotency_key=None, **arguments):
    return {"ok": True}


@pytest.fixture
def counted(tmp_path, monkeypatch):
    """A FileStore that counts how often it reads the whole log."""
    store = FileStore(tmp_path / "runs", fsync=False)
    store.full_reads = 0
    original = FileStore._read_unlocked

    def counting(self, run_id):
        self.full_reads += 1
        return original(self, run_id)

    monkeypatch.setattr(FileStore, "_read_unlocked", counting)
    return store


def run_steps(store, steps):
    agent = Agent(store=store, clock=ManualClock())
    agent.register("work", tool, policy=ToolPolicy("work", idempotent=True))
    run_id = agent.start("r1")
    for step in range(steps):
        agent.begin_step(run_id, step)
        agent.call(run_id, "work", n=step)
    agent.finish(run_id)
    return agent, run_id


def test_a_long_run_does_not_re_read_its_own_log(counted):
    run_steps(counted, 200)
    # A few cold reads at the start are fine. Two hundred is the bug.
    assert counted.full_reads <= 4


def test_whole_log_reads_do_not_grow_with_the_run(tmp_path, monkeypatch):
    # The property, not a magic number: a run four times as long must not
    # read its own log four times as often.
    original = FileStore._read_unlocked
    counts = {}

    def measure(steps, label):
        store = FileStore(tmp_path / label, fsync=False)
        store.full_reads = 0

        def counting(self, run_id):
            self.full_reads += 1
            return original(self, run_id)

        monkeypatch.setattr(FileStore, "_read_unlocked", counting)
        run_steps(store, steps)
        counts[label] = store.full_reads

    measure(50, "short")
    measure(200, "long")
    assert counts["short"] == counts["long"]


def test_appending_does_not_grow_the_offset_scan(counted):
    for _ in range(100):
        counted.append("r1", Event(EventType.NOTE))
    assert counted.full_reads <= 1


@pytest.mark.parametrize("steps", [10, 50, 200])
def test_the_event_count_is_the_same_shape_at_every_size(steps):
    store = MemoryStore()
    _, run_id = run_steps(store, steps)
    # run_started + 3 per step + run_finished
    assert len(store.read(run_id)) == 2 + 3 * steps


def test_reading_since_the_end_returns_nothing(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    for _ in range(5):
        store.append("r1", Event(EventType.NOTE))
    assert store.read("r1", since=5) == []


def test_reading_since_a_point_matches_slicing_the_whole_log(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    for index in range(20):
        store.append("r1", Event(EventType.NOTE, name=f"n{index}"))
    everything = store.read("r1")
    for since in range(21):
        assert store.read("r1", since=since) == everything[since:]


def test_reading_since_a_point_works_on_a_cold_store(tmp_path):
    first = FileStore(tmp_path / "runs", fsync=False)
    for index in range(20):
        first.append("r1", Event(EventType.NOTE, name=f"n{index}"))
    first.close()
    second = FileStore(tmp_path / "runs", fsync=False)
    assert [e.name for e in second.read("r1", since=18)] == ["n18", "n19"]


def test_reading_since_works_past_the_recent_cap(tmp_path):
    # Beyond the in-memory tail the store must fall back to seeking, and the
    # answer has to be identical either way.
    store = FileStore(tmp_path / "runs", fsync=False)
    store._recent_cap = 4
    for index in range(30):
        store.append("r1", Event(EventType.NOTE, name=f"n{index}"))
    assert [e.name for e in store.read("r1", since=5)][:2] == ["n5", "n6"]
    assert len(store.read("r1", since=5)) == 25


def test_count_matches_the_log_length(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    assert store.count("r1") == 0
    for expected in range(1, 6):
        store.append("r1", Event(EventType.NOTE))
        assert store.count("r1") == expected


def test_count_is_right_after_the_log_is_rewritten(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    for _ in range(5):
        store.append("r1", Event(EventType.NOTE))
    store.close()
    lines = store.path_for("r1").read_text(encoding="utf-8").splitlines()
    store.path_for("r1").write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    assert store.count("r1") == 2


def test_a_truncated_log_invalidates_the_cached_tail(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    for index in range(5):
        store.append("r1", Event(EventType.NOTE, name=f"n{index}"))
    store.close()
    lines = store.path_for("r1").read_text(encoding="utf-8").splitlines()
    store.path_for("r1").write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")
    stored = store.append("r1", Event(EventType.NOTE, name="after"))
    assert stored.sequence == 3
    assert [e.name for e in store.read("r1")] == ["n0", "n1", "after"]


def test_the_projection_is_dropped_when_the_log_shrinks(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    agent = Agent(store=store, clock=ManualClock())
    agent.register("work", tool, policy=ToolPolicy("work", idempotent=True))
    agent.start("r1")
    agent.begin_step("r1", 1)
    agent.call("r1", "work", n=1)
    assert agent.state("r1").sequence == 4
    store.close()
    lines = store.path_for("r1").read_text(encoding="utf-8").splitlines()
    store.path_for("r1").write_text(lines[0] + "\n", encoding="utf-8")
    assert agent.state("r1").sequence == 1


def test_forget_drops_the_projection(tmp_path):
    agent = Agent(store=MemoryStore(), clock=ManualClock())
    agent.register("work", tool, policy=ToolPolicy("work", idempotent=True))
    agent.start("r1")
    before = agent.state("r1")
    agent.forget("r1")
    assert agent.state("r1") is not before


def test_the_projection_matches_a_cold_fold_at_every_point(tmp_path):
    from durable_agent import fold

    store = FileStore(tmp_path / "runs", fsync=False)
    agent = Agent(store=store, clock=ManualClock())
    agent.register("work", tool, policy=ToolPolicy("work", idempotent=True))
    agent.start("r1")
    for step in range(20):
        agent.begin_step("r1", step)
        agent.call("r1", "work", n=step)
        incremental = agent.state("r1")
        cold = fold(store.read("r1"))
        assert incremental.summary() == cold.summary()
        assert incremental.sequence == cold.sequence


def test_a_store_can_be_closed_and_reused(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    store.append("r1", Event(EventType.NOTE, name="before"))
    store.close()
    store.close()  # idempotent
    store.append("r1", Event(EventType.NOTE, name="after"))
    assert [e.name for e in store.read("r1")] == ["before", "after"]


def test_a_store_works_as_a_context_manager(tmp_path):
    with FileStore(tmp_path / "runs", fsync=False) as store:
        store.append("r1", Event(EventType.NOTE, name="inside"))
    assert [e.name for e in FileStore(tmp_path / "runs").read("r1")] == ["inside"]


def test_finishing_a_run_releases_its_handle(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    store.append("r1", Event(EventType.RUN_STARTED))
    store.append("r1", Event(EventType.RUN_FINISHED))
    assert "r1" not in store._handles


def test_two_runs_in_one_store_do_not_share_a_tail(tmp_path):
    store = FileStore(tmp_path / "runs", fsync=False)
    for index in range(5):
        store.append("a", Event(EventType.NOTE, name=f"a{index}"))
        store.append("b", Event(EventType.NOTE, name=f"b{index}"))
    assert [e.name for e in store.read("a")] == [f"a{i}" for i in range(5)]
    assert [e.name for e in store.read("b", since=3)] == ["b3", "b4"]


def test_the_memory_store_answers_since_the_same_way(tmp_path):
    store = MemoryStore()
    for index in range(10):
        store.append("r1", Event(EventType.NOTE, name=f"n{index}"))
    everything = store.read("r1")
    for since in range(11):
        assert store.read("r1", since=since) == everything[since:]
