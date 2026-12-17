"""Where the log lives.

Two implementations with the same contract, because the interesting
properties -- append-only, crash-safe, resumable -- have to hold for both or
the tests are testing the wrong thing.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .events import TERMINAL, Event


class StoreError(Exception):
    """The log was asked to do something a log cannot do."""


class ClosedRun(StoreError):
    """Something tried to append after the run ended."""


class EventStore(ABC):
    """Append-only, read-all. Deliberately no update and no delete."""

    @abstractmethod
    def append(self, run_id: str, event: Event) -> Event:
        """Add one event and return it with its sequence number filled in."""

    @abstractmethod
    def read(self, run_id: str, since: int = 0) -> list[Event]:
        """Events for a run in order, those after sequence ``since``.

        ``since`` exists so a reader can keep a projection up to date without
        re-reading the whole log. Folding is cheap per event but a fold per
        step makes a run quadratic in its own history, which is the usual
        reason event-sourced systems grow a snapshot they then fail to
        invalidate correctly.
        """

    @abstractmethod
    def count(self, run_id: str) -> int:
        """How many events the run has, without parsing them all."""

    @abstractmethod
    def runs(self) -> list[str]:
        """Every run id the store knows about."""

    def last_sequence(self, run_id: str) -> int:
        events = self.read(run_id)
        return events[-1].sequence if events else 0

    def is_finished(self, run_id: str) -> bool:
        events = self.read(run_id)
        return bool(events) and events[-1].type in TERMINAL

    def _check_open(self, run_id: str, event: Event) -> None:
        if self.is_finished(run_id):
            raise ClosedRun(
                f"run {run_id!r} has already ended; cannot append "
                f"{event.type.value}"
            )


class MemoryStore(EventStore):
    """For tests and for runs that do not need to outlive the process."""

    def __init__(self) -> None:
        self._events: dict[str, list[Event]] = {}
        self._lock = threading.Lock()

    def append(self, run_id: str, event: Event) -> Event:
        with self._lock:
            events = self._events.setdefault(run_id, [])
            if events and events[-1].type in TERMINAL:
                raise ClosedRun(
                    f"run {run_id!r} has already ended; cannot append "
                    f"{event.type.value}"
                )
            stored = _with_sequence(event, run_id, len(events) + 1)
            events.append(stored)
            return stored

    def read(self, run_id: str, since: int = 0) -> list[Event]:
        with self._lock:
            events = self._events.get(run_id, ())
            return list(events[since:]) if since else list(events)

    def count(self, run_id: str) -> int:
        with self._lock:
            return len(self._events.get(run_id, ()))

    def runs(self) -> list[str]:
        with self._lock:
            return sorted(self._events)


class FileStore(EventStore):
    """One JSONL file per run, flushed and fsynced on every append.

    The fsync is the whole point and it is the expensive part. A log that is
    only in the page cache survives a process crash and not a power cut; the
    benchmark measures what that costs and what it buys, so the trade is a
    decision rather than a default.
    """

    def __init__(self, directory: Path | str, *, fsync: bool = True) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self._lock = threading.Lock()
        # run_id -> (size, mtime_ns, event count, ended). Appending needs the
        # next sequence number, and reading the whole log to count the lines
        # makes append O(n) and a run O(n squared): the benchmark measured
        # 6.4s for a 200-step run, with fsync lost in the noise. The cache is
        # keyed on the file's size and mtime, so a log rewritten underneath
        # us -- which is what a crash test does -- invalidates it.
        self._tail: dict[str, tuple[int, int, int, bool]] = {}
        # One open handle per run. Reopening per append costs a syscall pair
        # and, on Windows, a few milliseconds of filter-driver work -- which
        # measured larger than the fsync the handle exists to perform. A log
        # has exactly one writer by construction, so holding it open is safe;
        # the handle is dropped whenever the file changes underneath us.
        self._handles: dict[str, Any] = {}
        # run_id -> byte offset at which each event starts, so that reading
        # "everything after sequence n" can seek instead of parsing the whole
        # file. Without it an incremental read is only incremental in what it
        # returns, not in what it costs, which is most of the way to no
        # incremental read at all.
        self._offsets: dict[str, list[int]] = {}
        # The tail of what this store has written, so that "what is new since
        # sequence n" needs no file access at all. Reopening a file that was
        # just written measured 7 ms on Windows -- 88% of a run's time, and
        # fifteen times the fsync it was there to support. These events are
        # already on disk; this is a read-through cache of bytes we wrote,
        # dropped the moment the file stops matching what we wrote.
        self._recent: dict[str, list[Event]] = {}
        self._recent_cap = 512

    def path_for(self, run_id: str) -> Path:
        if not run_id or any(c in run_id for c in '/\\:*?"<>|'):
            raise StoreError(f"{run_id!r} is not usable as a file name")
        return self.directory / f"{run_id}.jsonl"

    def append(self, run_id: str, event: Event) -> Event:
        with self._lock:
            path = self.path_for(run_id)
            if self._cache_is_valid(run_id, path):
                _, _, count, ended = self._tail[run_id]
            else:
                # Only a log that changed underneath us can be torn, and
                # only then is it worth reading. Healing on every append
                # would put the whole file back in the hot path, which is
                # the O(n squared) the cache exists to remove.
                self._close(run_id)
                self._offsets.pop(run_id, None)
                self._recent.pop(run_id, None)
                self._heal(path)
                count, ended = self._recount(run_id, path)
            if ended:
                raise ClosedRun(
                    f"run {run_id!r} has already ended; cannot append "
                    f"{event.type.value}"
                )
            stored = _with_sequence(event, run_id, count + 1)
            handle = self._handle_for(run_id, path)
            handle.write(stored.to_json() + "\n")
            handle.flush()
            if self.fsync:
                os.fsync(handle.fileno())
            offsets = self._offsets.setdefault(run_id, [0])
            if len(offsets) == count + 1:
                offsets.append(handle.tell())
            recent = self._recent.setdefault(run_id, [])
            recent.append(stored)
            if len(recent) > self._recent_cap:
                del recent[: len(recent) - self._recent_cap]
            self._remember(run_id, path, count + 1, stored.type in TERMINAL)
            if stored.type in TERMINAL:
                self._close(run_id)
            return stored

    def _handle_for(self, run_id: str, path: Path) -> Any:
        handle = self._handles.get(run_id)
        if handle is None or handle.closed:
            handle = path.open("a", encoding="utf-8")
            self._handles[run_id] = handle
        return handle

    def _close(self, run_id: str) -> None:
        handle = self._handles.pop(run_id, None)
        if handle is not None and not handle.closed:
            with contextlib.suppress(OSError, ValueError):
                handle.close()

    def close(self) -> None:
        """Release every open log handle. Safe to call more than once."""
        with self._lock:
            for run_id in list(self._handles):
                self._close(run_id)

    def __enter__(self) -> FileStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _cache_is_valid(self, run_id: str, path: Path) -> bool:
        """True when this store wrote every byte the file currently holds."""
        cached = self._tail.get(run_id)
        if cached is None:
            return False
        size, mtime, _, _ = cached
        return self._stat(path) == (size, mtime)

    def _recount(self, run_id: str, path: Path) -> tuple[int, bool]:
        events = self._read_unlocked(run_id)
        ended = bool(events) and events[-1].type in TERMINAL
        self._offsets[run_id] = self._scan_offsets(path, len(events))
        self._recent[run_id] = events[-self._recent_cap:]
        self._remember(run_id, path, len(events), ended)
        return len(events), ended

    @staticmethod
    def _scan_offsets(path: Path, limit: int) -> list[int]:
        """Byte offset of each event, rebuilt after reading a log cold."""
        offsets = [0]
        if not path.exists():
            return offsets
        position = 0
        for line in path.read_bytes().split(b"\n"):
            if len(offsets) > limit:
                break
            position += len(line) + 1
            if line.strip():
                offsets.append(position)
        return offsets

    def _remember(self, run_id: str, path: Path, count: int, ended: bool) -> None:
        size, mtime = self._stat(path)
        self._tail[run_id] = (size, mtime, count, ended)

    @staticmethod
    def _stat(path: Path) -> tuple[int, int]:
        try:
            info = path.stat()
        except OSError:
            return (-1, -1)
        return (info.st_size, info.st_mtime_ns)

    def _heal(self, path: Path) -> int:
        """Cut a torn final line off before appending to it.

        Appending to a file whose last write was interrupted concatenates
        the new event onto the broken one, so the *new* event is lost as
        well -- a crash during a write would otherwise corrupt the first
        thing the recovered run tries to record. Returns the bytes dropped.
        """
        if not path.exists():
            return 0
        raw = path.read_bytes()
        if not raw or raw.endswith(b"\n") and _parses(raw.rsplit(b"\n", 2)[-2:][0]):
            return 0
        keep = raw.rfind(b"\n") + 1
        while keep > 0:
            previous = raw.rfind(b"\n", 0, keep - 1) + 1
            if _parses(raw[previous:keep - 1]):
                break
            keep = previous
        dropped = len(raw) - keep
        if dropped:
            with path.open("rb+") as handle:
                handle.truncate(keep)
        return dropped

    def read(self, run_id: str, since: int = 0) -> list[Event]:
        with self._lock:
            path = self.path_for(run_id)
            if since and self._cache_is_valid(run_id, path):
                _, _, count, _ = self._tail[run_id]
                if since >= count:
                    # Nothing has been written since the caller last looked,
                    # and this store wrote every byte in the file, so there
                    # is nothing to read and nothing to parse.
                    return []
                recent = self._recent.get(run_id)
                if recent:
                    first = count - len(recent) + 1
                    if since >= first - 1:
                        return list(recent[since + 1 - first:])
                offsets = self._offsets.get(run_id)
                if offsets is not None and since < len(offsets):
                    return self._read_from(run_id, path, offsets[since])
            events = self._read_unlocked(run_id)
            return events[since:] if since else events

    def _read_from(self, run_id: str, path: Path, offset: int) -> list[Event]:
        """Parse only the bytes after ``offset``."""
        handle = self._handles.get(run_id)
        if handle is not None and not handle.closed:
            handle.flush()
        with path.open("rb") as source:
            source.seek(offset)
            raw = source.read()
        events = []
        for line in raw.decode("utf-8", "replace").splitlines():
            if not line.strip():
                continue
            try:
                events.append(Event.from_json(line))
            except (ValueError, KeyError):
                break
        return events

    def count(self, run_id: str) -> int:
        with self._lock:
            path = self.path_for(run_id)
            if self._cache_is_valid(run_id, path):
                return self._tail[run_id][2]
            return self._recount(run_id, path)[0]

    def _read_unlocked(self, run_id: str) -> list[Event]:
        path = self.path_for(run_id)
        handle = self._handles.get(run_id)
        if handle is not None and not handle.closed:
            handle.flush()
        if not path.exists():
            return []
        events = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                events.append(Event.from_json(line))
            except (ValueError, KeyError):
                # A torn final line is the normal shape of a crash during a
                # write. Everything before it is still true, so the run
                # resumes from there rather than refusing to load at all.
                break
        return events

    def runs(self) -> list[str]:
        return sorted(path.stem for path in self.directory.glob("*.jsonl"))


def _parses(line: bytes) -> bool:
    if not line.strip():
        return False
    try:
        Event.from_json(line.decode("utf-8"))
    except (ValueError, KeyError, UnicodeDecodeError):
        return False
    return True


def _with_sequence(event: Event, run_id: str, sequence: int) -> Event:
    return Event(
        type=event.type,
        sequence=sequence,
        run_id=run_id,
        step=event.step,
        name=event.name,
        payload=dict(event.payload),
        at=event.at,
    )


def temporary_store() -> FileStore:  # pragma: no cover - convenience
    return FileStore(tempfile.mkdtemp(prefix="durable-agent-"))
