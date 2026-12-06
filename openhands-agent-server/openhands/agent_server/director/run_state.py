"""What the director is in the middle of, kept beside the org's repository.

The org tree is in git. What changes too fast for commits, or matters only
to the machine that runs the agents, is here: which agents were running,
which teams wait for a run, the steps the director had begun and the
messages it had not delivered yet. Every change is written as it happens,
so a server that stops at any point can take its work up again.
"""

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from openhands.agent_server.director.intents import PAYLOAD, IntentPayload
from openhands.sdk.errors import DomainError


SCHEMA_VERSION = 1

# Marks: one row per (kind, key), kept in the order they were first made.
RUNNING = "running"  # conversation id -> team id
WAITING = "waiting"  # team id, waiting for the server to have room
CHECKS = "checks"  # team id -> what its Manager's checks have counted
HELD = "held"  # team id, its review request waits for the teams beside it
PROGRESS = "progress"  # team id -> when the team last got anywhere
# team id -> since when its writer rests with work owed, and how often it was told
IDLE = "idle"
# team id -> the review its reviewer is on for the teams below, since when,
# and how often it was told that the review takes long
REVIEWING = "reviewing"
# team id -> since when the team has had nothing to do after its work was
# accepted, and whether the IC above was told
FREE = "free"
TASK = "task"  # team id -> what the team was started to do
TOLD = "told"  # conversation id -> the context its agent was last told
# conversation id -> the last shortening of its history it was told again after
CONDENSED = "condensed"
HANDING = "handing"  # team id -> what its hand-over conversation has done
SESSION = "session"  # session id -> the session and what it has at its teams
USE = "use"  # session id -> what each of its conversations had used when last read
JOINED = "joined"  # conversation id, the human has written in it
REPORTS = "reports"  # team id of a session's team -> what its agents recorded
# team id of a session's team -> the documents passed to it to read
SENT = "sent"
# team id of a session's team -> what the team above said to it of the teams
# that were there before
HANDED = "handed"
# session id and a file of team memory -> the text the session wrote there
# and the text it was written over
FILES = "files"
# session id, team id and time -> the record of a team the session removed
FORMER = "former"
SHOWN = "shown"  # team id -> what its reviewer was shown to reconcile
MERGING = "merging"  # team id -> the merge its reviewer finishes
TURN = "turn"  # team id, its reviewer was told to wait for its turn
# team id -> what its reviewer decided, of an acceptance that waits for the human
CLEARING = "clearing"
DECIDED = "decided"  # team id -> what a Manager decided of work sent back
# session id and team id -> what became of the teams below that team there
EVENTS = "events"
# who wrote, to whom and which of the two kinds -> what was written
THREADS = "threads"
# session id and a name -> a request of it that went straight to a team
ROUTED = "routed"
# event key -> the session the event opened, so that it opens one
TRIGGERED = "triggered"

_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS marks (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    UNIQUE (kind, key)
);
CREATE TABLE IF NOT EXISTS intents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    node_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    steps TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outbox (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    text TEXT NOT NULL
);
"""


class RunStateError(DomainError):
    """The run state on disk cannot be used."""


def _stored(payload: IntentPayload) -> str:
    # The kind has a column of its own.
    return payload.model_dump_json(exclude={"kind"})


def _read(kind: str, stored: str) -> IntentPayload:
    try:
        return PAYLOAD.validate_python({**json.loads(stored), "kind": kind})
    except ValidationError as error:
        raise RunStateError(
            f"The run state holds a {kind!r} that this director cannot read: {error}"
        ) from error


@dataclass(frozen=True)
class Intent:
    """Something of several steps the director began for a team."""

    id: int
    node_id: str
    payload: IntentPayload
    steps: frozenset[str]

    @property
    def kind(self) -> str:
        return self.payload.kind

    def of[P: BaseModel](self, kind: type[P]) -> P:
        """What was recorded of it, as the kind its handler expects."""
        if not isinstance(self.payload, kind):
            raise TypeError(f"A {self.kind} is not a {kind.__name__}")
        return self.payload


@dataclass(frozen=True)
class HeldMessage:
    """A message to an agent that has not been delivered."""

    seq: int
    conversation_id: str
    node_id: str
    text: str


class RunState:
    """A small database of the director's unfinished work. Thread-safe."""

    def __init__(self, path: Path | None) -> None:
        """
        Args:
            path: The file to keep it in; None to keep it in memory only.

        Raises:
            RunStateError: The file was written by a newer director.
        """
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(
            str(path) if path else ":memory:",
            check_same_thread=False,
            isolation_level=None,
        )
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_TABLES)
        version = self.get("schema_version")
        if version is None:
            self.put("schema_version", str(SCHEMA_VERSION))
        elif version != str(SCHEMA_VERSION):
            self._db.close()
            raise RunStateError(
                f"{path} has run state of version {version}; this director "
                f"reads version {SCHEMA_VERSION}"
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def get(self, key: str) -> str | None:
        row = self._one("SELECT value FROM meta WHERE key = ?", (key,))
        return row[0] if row else None

    def put(self, key: str, value: str | None) -> None:
        if value is None:
            self._run("DELETE FROM meta WHERE key = ?", (key,))
        else:
            self._run(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def count(self, key: str) -> int:
        """Count one more under ``key`` and return the count."""
        with self._lock:
            row = self._db.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
            counted = int(row[0]) + 1 if row else 1
            self._db.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                (key, str(counted)),
            )
        return counted

    def mark(self, kind: str, key: str, value: str = "") -> None:
        self._run(
            "INSERT INTO marks (kind, key, value) VALUES (?, ?, ?) "
            "ON CONFLICT (kind, key) DO UPDATE SET value = excluded.value",
            (kind, key, value),
        )

    def unmark(self, kind: str, key: str) -> None:
        self._run("DELETE FROM marks WHERE kind = ? AND key = ?", (kind, key))

    def marked(self, kind: str) -> dict[str, str]:
        """The marks of one kind, oldest first."""
        return dict(
            self._all(
                "SELECT key, value FROM marks WHERE kind = ? ORDER BY seq", (kind,)
            )
        )

    def replace_marks(self, kind: str, marks: dict[str, str]) -> None:
        with self._together():
            self._db.execute("DELETE FROM marks WHERE kind = ?", (kind,))
            self._db.executemany(
                "INSERT INTO marks (kind, key, value) VALUES (?, ?, ?)",
                [(kind, key, value) for key, value in marks.items()],
            )

    def begin(self, place_id: str, payload: IntentPayload) -> Intent:
        with self._lock:
            cursor = self._db.execute(
                "INSERT INTO intents (kind, node_id, payload, steps) "
                "VALUES (?, ?, ?, '[]')",
                (payload.kind, place_id, _stored(payload)),
            )
            intent_id = cursor.lastrowid
        assert intent_id is not None
        return Intent(intent_id, place_id, payload, frozenset())

    def step_done(self, intent: Intent, step: str, **learned: Any) -> Intent:
        """Record that a step of ``intent`` is done, with what it found out."""
        payload = intent.payload
        changed = Intent(
            intent.id,
            intent.node_id,
            # Checked as a whole: a step cannot record what the kind has not.
            type(payload).model_validate({**dict(payload), **learned}),
            intent.steps | {step},
        )
        self._run(
            "UPDATE intents SET payload = ?, steps = ? WHERE id = ?",
            (_stored(changed.payload), json.dumps(sorted(changed.steps)), intent.id),
        )
        return changed

    def finish(self, intent_id: int) -> None:
        """Forget an intent: it was carried out, or will never be."""
        self._run("DELETE FROM intents WHERE id = ?", (intent_id,))

    def open_intents(self) -> list[Intent]:
        """What was begun and not finished, oldest first."""
        return [
            Intent(
                intent_id,
                place_id,
                _read(kind, payload),
                frozenset(json.loads(steps)),
            )
            for intent_id, kind, place_id, payload, steps in self._all(
                "SELECT id, kind, node_id, payload, steps FROM intents ORDER BY id"
            )
        ]

    def hold(self, conversation_id: str, place_id: str, text: str) -> int:
        with self._lock:
            cursor = self._db.execute(
                "INSERT INTO outbox (conversation_id, node_id, text) VALUES (?, ?, ?)",
                (conversation_id, place_id, text),
            )
            seq = cursor.lastrowid
        assert seq is not None
        return seq

    def delivered(self, seq: int) -> None:
        """Forget a message: it was delivered, or will never be."""
        self._run("DELETE FROM outbox WHERE seq = ?", (seq,))

    def drop_held(self, conversation_id: str) -> None:
        """Forget the messages held for a conversation that is gone."""
        self._run("DELETE FROM outbox WHERE conversation_id = ?", (conversation_id,))

    def is_held(self, seq: int) -> bool:
        return self._one("SELECT 1 FROM outbox WHERE seq = ?", (seq,)) is not None

    def held(self) -> list[HeldMessage]:
        """The messages not delivered yet, oldest first."""
        return [
            HeldMessage(*row)
            for row in self._all(
                "SELECT seq, conversation_id, node_id, text FROM outbox ORDER BY seq"
            )
        ]

    def forget(self) -> None:
        """Drop everything but the schema version."""
        with self._together():
            self._db.execute("DELETE FROM marks")
            self._db.execute("DELETE FROM intents")
            self._db.execute("DELETE FROM outbox")
            self._db.execute("DELETE FROM meta WHERE key != 'schema_version'")

    @contextmanager
    def _together(self) -> Iterator[None]:
        """Several statements that all take effect or none does."""
        with self._lock:
            self._db.execute("BEGIN")
            try:
                yield
            except BaseException:
                # Or the connection stays inside the transaction for good.
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    def _run(self, statement: str, values: tuple[Any, ...]) -> None:
        with self._lock:
            self._db.execute(statement, values)

    def _one(self, statement: str, values: tuple[Any, ...]) -> tuple[Any, ...] | None:
        with self._lock:
            return self._db.execute(statement, values).fetchone()

    def _all(
        self, statement: str, values: tuple[Any, ...] = ()
    ) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._db.execute(statement, values).fetchall()
