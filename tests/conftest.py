import pytest

from durable_agent import Agent, ManualClock, MemoryStore, OnDoubt, ToolPolicy


class Ledger:
    """A tool that records every call, so duplicates are visible."""

    def __init__(self, name="charge", fail_times=0, result=None):
        self.name = name
        self.calls = []
        self.keys = []
        self.fail_times = fail_times
        self.result = result if result is not None else {"id": "ok"}

    def __call__(self, idempotency_key=None, **arguments):
        self.calls.append(arguments)
        self.keys.append(idempotency_key)
        if len(self.calls) <= self.fail_times:
            raise RuntimeError(f"{self.name} is down")
        return self.result

    @property
    def count(self):
        return len(self.calls)

    @property
    def distinct_keys(self):
        return len(set(self.keys))


@pytest.fixture
def store():
    return MemoryStore()


@pytest.fixture
def search():
    return Ledger("search", result=["T-1", "T-2"])


@pytest.fixture
def charge():
    return Ledger("charge", result={"id": "ch_1"})


@pytest.fixture
def agent(store, search, charge):
    agent = Agent(store=store, clock=ManualClock())
    agent.register("search", search, policy=ToolPolicy("search", idempotent=True))
    agent.register(
        "charge", charge, policy=ToolPolicy("charge", idempotent=False)
    )
    agent.register(
        "email",
        Ledger("email"),
        policy=ToolPolicy("email", on_doubt=OnDoubt.ABANDON),
    )
    return agent
