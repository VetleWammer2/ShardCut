"""Durable, append-only storage used by collective instrumentation.

Each worker owns one JSONL file.  A ``begin`` record is fsynced before the
real collective is entered because that worker may never return from the
collective.  Keeping this module independent from PyTorch also makes the
durability behavior straightforward to test.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from shardcut.incident.schema import MAX_WORLD_SIZE

MAX_EVENT_BYTES = 256 * 1024


class TraceWriteError(RuntimeError):
    """Raised when a trace record cannot be persisted safely."""


@runtime_checkable
class JsonRecord(Protocol):
    """Structural type implemented by incident model objects."""

    def to_dict(self) -> Mapping[str, Any]: ...


def _record_mapping(record: Mapping[str, Any] | JsonRecord) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if isinstance(record, JsonRecord):
        return record.to_dict()
    raise TypeError("trace records must be mappings or implement to_dict()")


def _encoded_record(record: Mapping[str, Any] | JsonRecord) -> bytes:
    try:
        payload = json.dumps(
            _record_mapping(record),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TraceWriteError(f"event is not valid JSON: {exc}") from exc
    if len(payload) > MAX_EVENT_BYTES:
        raise TraceWriteError(f"encoded event is {len(payload)} bytes; limit is {MAX_EVENT_BYTES}")
    return payload + b"\n"


def _contained_path(root: Path, *parts: str) -> Path:
    resolved_root = root.resolve()
    candidate = resolved_root.joinpath(*parts)
    # ``resolve(strict=False)`` also follows an existing malicious symlink.
    resolved_candidate = candidate.resolve(strict=False)
    try:
        resolved_candidate.relative_to(resolved_root)
    except ValueError as exc:
        raise TraceWriteError(f"trace path escapes session directory: {candidate}") from exc
    return resolved_candidate


class TraceWriter:
    """Append JSON events to the current rank's private trace file.

    The writer is safe to call from multiple Python threads in one worker.
    It deliberately does not buffer records in Python memory.
    """

    def __init__(
        self,
        session_dir: str | os.PathLike[str],
        rank: int,
        *,
        durable_returns: bool = False,
    ) -> None:
        if rank < 0 or rank >= MAX_WORLD_SIZE:
            raise ValueError(f"rank must be between 0 and {MAX_WORLD_SIZE - 1}, got {rank}")
        self.session_dir = Path(session_dir).expanduser().resolve()
        self.rank = rank
        self.durable_returns = durable_returns
        ranks_dir = _contained_path(self.session_dir, "ranks")
        ranks_dir.mkdir(parents=True, exist_ok=True)
        self.path = _contained_path(ranks_dir, f"rank-{rank:03d}.jsonl")
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        self._fd: int | None = os.open(self.path, flags, 0o600)
        self._lock = threading.Lock()

    @classmethod
    def from_environment(cls) -> TraceWriter:
        session_dir = os.environ.get("SHARDCUT_SESSION_DIR")
        raw_rank = os.environ.get("RANK")
        if not session_dir:
            raise TraceWriteError("SHARDCUT_SESSION_DIR is not set")
        if raw_rank is None:
            raise TraceWriteError("RANK is not set")
        try:
            rank = int(raw_rank)
        except ValueError as exc:
            raise TraceWriteError(f"RANK is not an integer: {raw_rank!r}") from exc
        return cls(session_dir, rank)

    def write(self, record: Mapping[str, Any] | JsonRecord) -> None:
        """Persist one complete JSONL record.

        ``begin`` is always synchronized to stable storage before this method
        returns.  Return and error records are flushed through the OS without
        an fsync by default; they can be made fully durable for tests or
        especially conservative capture sessions.
        """

        data = _encoded_record(record)
        mapping = _record_mapping(record)
        phase = mapping.get("phase")
        with self._lock:
            if self._fd is None:
                raise TraceWriteError("trace writer is closed")
            view = memoryview(data)
            while view:
                written = os.write(self._fd, view)
                if written <= 0:
                    raise TraceWriteError("short write while appending trace event")
                view = view[written:]
            if phase == "begin" or self.durable_returns:
                os.fsync(self._fd)

    def close(self) -> None:
        with self._lock:
            if self._fd is None:
                return
            fd, self._fd = self._fd, None
            os.close(fd)

    def close_after_fork(self) -> None:
        """Close an inherited descriptor without acquiring a possibly locked mutex."""

        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)
        # A different thread may have owned the inherited lock at fork time.
        # No such thread exists in the child, so the old lock could never be
        # released and must not be used by inherited atexit callbacks.
        self._lock = threading.Lock()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def atomic_write_json(
    path: str | os.PathLike[str],
    value: Mapping[str, Any],
    *,
    mode: int = 0o600,
) -> None:
    """Write a final JSON artifact atomically in its destination directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            os.chmod(temporary_name, mode)
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            with suppress(FileNotFoundError):
                os.unlink(temporary_name)
