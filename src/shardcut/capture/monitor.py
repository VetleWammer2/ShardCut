"""Parent-side process orchestration and progress-aware stall monitoring."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, TextIO, cast

from shardcut.bootstrap import build_capture_environment
from shardcut.capture.writer import atomic_write_json
from shardcut.incident.schema import (
    DEFAULT_MAX_JSONL_LINE_BYTES,
    MAX_WORLD_SIZE,
    SCHEMA_VERSION,
)

_RANK_FILE = re.compile(r"^rank-(\d{3,6})\.jsonl$")
_LIFECYCLE_FILE = re.compile(r"^rank-(\d{3})\.lifecycle\.json$")
_READ_CHUNK_BYTES = 256 * 1024
_MAX_PENDING_PER_RANK = 4096
_MAX_LIFECYCLE_BYTES = 16 * 1024


@dataclass(frozen=True, slots=True)
class PendingCollective:
    rank: int
    sequence: int
    operation: str
    reduce_op: str | None
    source_rank: int | None
    tensor_metadata: tuple[tuple[tuple[int, ...], str], ...]

    @classmethod
    def from_event(cls, event: Mapping[str, Any]) -> PendingCollective:
        raw_tensors = event.get("tensor_metadata", [])
        tensors: list[tuple[tuple[int, ...], str]] = []
        if isinstance(raw_tensors, list):
            for raw_tensor in raw_tensors:
                if not isinstance(raw_tensor, Mapping):
                    continue
                raw_shape = raw_tensor.get("shape", [])
                shape = (
                    tuple(int(item) for item in raw_shape) if isinstance(raw_shape, list) else ()
                )
                tensors.append((shape, str(raw_tensor.get("dtype", ""))))
        source = event.get("source_rank")
        return cls(
            rank=int(event["rank"]),
            sequence=int(event["sequence"]),
            operation=str(event["operation"]),
            reduce_op=(None if event.get("reduce_op") is None else str(event["reduce_op"])),
            source_rank=None if source is None else int(source),
            tensor_metadata=tuple(tensors),
        )

    @property
    def signature(self) -> tuple[object, ...]:
        return (
            self.sequence,
            self.operation,
            self.reduce_op,
            self.source_rank,
            self.tensor_metadata,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "sequence": self.sequence,
            "operation": self.operation,
            "reduce_op": self.reduce_op,
            "source_rank": self.source_rank,
            "tensor_metadata": [
                {"shape": list(shape), "dtype": dtype} for shape, dtype in self.tensor_metadata
            ],
        }


@dataclass(slots=True)
class _RankProgress:
    rank: int
    maximum_sequence: int = -1
    pending: dict[int, PendingCollective] = field(default_factory=dict)

    def apply(self, event: Mapping[str, Any]) -> bool:
        try:
            rank = int(event["rank"])
            sequence = int(event["sequence"])
            phase = str(event["phase"])
        except (KeyError, TypeError, ValueError):
            return False
        if rank != self.rank or sequence < 0:
            return False
        self.maximum_sequence = max(self.maximum_sequence, sequence)
        if phase == "begin":
            if sequence not in self.pending and len(self.pending) >= _MAX_PENDING_PER_RANK:
                return False
            try:
                self.pending[sequence] = PendingCollective.from_event(event)
            except (KeyError, TypeError, ValueError):
                return False
        elif phase in {"return", "error"}:
            self.pending.pop(sequence, None)
        else:
            return False
        return True

    @property
    def first_pending(self) -> PendingCollective | None:
        if not self.pending:
            return None
        return self.pending[min(self.pending)]


@dataclass(slots=True)
class _FileCursor:
    offset: int = 0
    partial: bytes = b""
    discard_oversized_line: bool = False


@dataclass(frozen=True, slots=True)
class _RankLifecycle:
    session_id: str
    rank: int
    local_rank: int
    world_size: int
    pid: int
    state: str
    monotonic_ns: int

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], expected_rank: int) -> _RankLifecycle:
        required = {
            "schema_version",
            "session_id",
            "rank",
            "local_rank",
            "world_size",
            "pid",
            "state",
            "monotonic_ns",
        }
        if set(value) != required or value.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("lifecycle document does not match schema version 1")
        integer_fields = ("rank", "local_rank", "world_size", "pid", "monotonic_ns")
        if any(
            not isinstance(value.get(name), int) or isinstance(value.get(name), bool)
            for name in integer_fields
        ):
            raise ValueError("lifecycle integer field is invalid")
        rank = int(value["rank"])
        local_rank = int(value["local_rank"])
        world_size = int(value["world_size"])
        pid = int(value["pid"])
        monotonic_ns = int(value["monotonic_ns"])
        session_id = value["session_id"]
        state = value["state"]
        if (
            rank != expected_rank
            or not 1 <= world_size <= MAX_WORLD_SIZE
            or not 0 <= rank < world_size
            or not 0 <= local_rank < world_size
            or pid < 1
            or monotonic_ns < 0
            or not isinstance(session_id, str)
            or not session_id
            or len(session_id) > 256
            or state not in {"active", "exited"}
        ):
            raise ValueError("lifecycle rank identity or state is invalid")
        return cls(
            session_id=session_id,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            pid=pid,
            state=str(state),
            monotonic_ns=monotonic_ns,
        )

    @property
    def identity(self) -> tuple[object, ...]:
        return (self.session_id, self.rank, self.local_rank, self.world_size, self.pid)


@dataclass(frozen=True, slots=True)
class StallSnapshot:
    stalled: bool
    inconsistent: bool
    expected_world_size: int | None
    ranks_seen: tuple[int, ...]
    pending: tuple[PendingCollective, ...]
    rank_lifecycle: tuple[tuple[int, str], ...]
    seconds_without_progress: float
    parse_errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "stalled": self.stalled,
            "inconsistent": self.inconsistent,
            "expected_world_size": self.expected_world_size,
            "ranks_seen": list(self.ranks_seen),
            "pending": [item.to_dict() for item in self.pending],
            "rank_lifecycle": {str(rank): state for rank, state in self.rank_lifecycle},
            "seconds_without_progress": round(self.seconds_without_progress, 6),
            "parse_errors": list(self.parse_errors),
        }


class CollectiveProgressMonitor:
    """Incrementally watch rank traces for a stopped inconsistent frontier.

    A timer exists only while unmatched ``begin`` records are mutually
    incompatible, or while another rank has explicitly exited without the
    expected begin.  Pending-versus-idle or not-yet-observed ranks are normal
    compute skew and never arm the timer.  Any new evidence resets the timer.
    """

    def __init__(
        self,
        ranks_directory: str | os.PathLike[str],
        stall_timeout: float,
        *,
        expected_world_size: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if stall_timeout <= 0:
            raise ValueError("stall_timeout must be positive")
        if expected_world_size is not None and not 1 <= expected_world_size <= MAX_WORLD_SIZE:
            raise ValueError(f"expected_world_size must be between 1 and {MAX_WORLD_SIZE}")
        self.ranks_directory = Path(ranks_directory).resolve()
        self.stall_timeout = float(stall_timeout)
        self.expected_world_size = expected_world_size
        self.clock = clock
        self._cursors: dict[Path, _FileCursor] = {}
        self._progress: dict[int, _RankProgress] = {}
        self._lifecycle: dict[int, _RankLifecycle] = {}
        self._inconsistent_since: float | None = None
        self._parse_errors: list[str] = []

    def _error(self, message: str) -> None:
        if len(self._parse_errors) < 32 and message not in self._parse_errors:
            self._parse_errors.append(message)

    def _read_lines(self, path: Path) -> list[bytes]:
        cursor = self._cursors.setdefault(path, _FileCursor())
        try:
            size = path.stat().st_size
            if size < cursor.offset:
                self._error(f"{path.name} was truncated while capture was active")
                cursor.offset = 0
                cursor.partial = b""
                cursor.discard_oversized_line = False
            with path.open("rb") as stream:
                stream.seek(cursor.offset)
                chunk = stream.read(_READ_CHUNK_BYTES)
                cursor.offset += len(chunk)
        except OSError as exc:
            self._error(f"could not read {path.name}: {exc}")
            return []
        if not chunk:
            return []
        data = cursor.partial + chunk
        pieces = data.split(b"\n")
        cursor.partial = pieces.pop()
        lines: list[bytes] = []
        for line in pieces:
            if cursor.discard_oversized_line:
                cursor.discard_oversized_line = False
                continue
            if len(line) > DEFAULT_MAX_JSONL_LINE_BYTES:
                self._error(f"{path.name} contains an oversized JSONL record")
                continue
            lines.append(line)
        if len(cursor.partial) > DEFAULT_MAX_JSONL_LINE_BYTES:
            self._error(f"{path.name} contains an oversized partial JSONL record")
            cursor.partial = b""
            cursor.discard_oversized_line = True
        return lines

    def _apply_line(self, path: Path, line: bytes) -> bool:
        if not line.strip():
            return False
        try:
            raw = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._error(f"ignored malformed record in {path.name}: {exc}")
            return False
        if not isinstance(raw, Mapping):
            self._error(f"ignored non-object record in {path.name}")
            return False
        if raw.get("schema_version") != SCHEMA_VERSION:
            self._error(f"ignored unsupported schema record in {path.name}")
            return False
        try:
            rank = int(raw["rank"])
            world_size = int(raw["world_size"])
        except (KeyError, TypeError, ValueError):
            self._error(f"ignored rank-less record in {path.name}")
            return False
        match = _RANK_FILE.fullmatch(path.name)
        if (
            match is None
            or rank != int(match.group(1))
            or world_size < 1
            or world_size > MAX_WORLD_SIZE
            or rank < 0
            or rank >= world_size
        ):
            self._error(f"ignored inconsistent rank metadata in {path.name}")
            return False
        if self.expected_world_size is None:
            self.expected_world_size = world_size
        elif self.expected_world_size != world_size:
            self._error(f"ignored conflicting world size in {path.name}")
            return False
        progress = self._progress.setdefault(rank, _RankProgress(rank))
        if not progress.apply(raw):
            self._error(f"ignored invalid phase metadata in {path.name}")
            return False
        return True

    def _apply_lifecycle(self, path: Path) -> bool:
        match = _LIFECYCLE_FILE.fullmatch(path.name)
        if match is None or path.is_symlink():
            return False
        try:
            if path.stat().st_size > _MAX_LIFECYCLE_BYTES:
                self._error(f"ignored oversized lifecycle document in {path.name}")
                return False
            raw = json.loads(path.read_bytes())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._error(f"ignored malformed lifecycle document in {path.name}: {exc}")
            return False
        if not isinstance(raw, Mapping):
            self._error(f"ignored non-object lifecycle document in {path.name}")
            return False
        rank = int(match.group(1))
        try:
            lifecycle = _RankLifecycle.from_mapping(raw, rank)
        except (TypeError, ValueError) as exc:
            self._error(f"ignored invalid lifecycle document in {path.name}: {exc}")
            return False
        if self.expected_world_size is None:
            self.expected_world_size = lifecycle.world_size
        elif self.expected_world_size != lifecycle.world_size:
            self._error(f"ignored conflicting lifecycle world size in {path.name}")
            return False
        previous = self._lifecycle.get(rank)
        if previous is not None:
            if previous.identity != lifecycle.identity:
                self._error(f"ignored changed lifecycle identity in {path.name}")
                return False
            if previous.state == "exited" and lifecycle.state != "exited":
                self._error(f"ignored regressed lifecycle state in {path.name}")
                return False
            if lifecycle.monotonic_ns < previous.monotonic_ns:
                self._error(f"ignored regressed lifecycle timestamp in {path.name}")
                return False
        if previous == lifecycle:
            return False
        self._lifecycle[rank] = lifecycle
        return True

    def _is_inconsistent(self) -> bool:
        pending = tuple(
            progress.first_pending
            for progress in self._progress.values()
            if progress.first_pending is not None
        )
        if not pending:
            return False
        # Two ranks waiting on incompatible collective contracts is direct
        # structural evidence.  A lone waiting rank is only compute skew.
        if len(pending) > 1 and len({item.signature for item in pending}) > 1:
            return True
        pending_ranks = {item.rank for item in pending}
        # A cleanly exited rank cannot later invoke the collective awaited by
        # another rank.  This is the evidence used for a skipped final call.
        return any(
            lifecycle.state == "exited" and rank not in pending_ranks
            for rank, lifecycle in self._lifecycle.items()
        )

    def poll(self) -> StallSnapshot:
        now = self.clock()
        valid_progress = False
        if self.ranks_directory.is_dir():
            for path in sorted(self.ranks_directory.glob("rank-*.jsonl")):
                match = _RANK_FILE.fullmatch(path.name)
                if match is None or int(match.group(1)) >= MAX_WORLD_SIZE or path.is_symlink():
                    continue
                for line in self._read_lines(path):
                    valid_progress = self._apply_line(path, line) or valid_progress
            for path in sorted(self.ranks_directory.glob("rank-*.lifecycle.json")):
                valid_progress = self._apply_lifecycle(path) or valid_progress
        inconsistent = self._is_inconsistent()
        if valid_progress:
            self._inconsistent_since = now if inconsistent else None
        elif inconsistent and self._inconsistent_since is None:
            self._inconsistent_since = now
        elif not inconsistent:
            self._inconsistent_since = None
        seconds = (
            0.0 if self._inconsistent_since is None else max(0.0, now - self._inconsistent_since)
        )
        pending = tuple(
            sorted(
                (
                    item
                    for progress in self._progress.values()
                    for item in progress.pending.values()
                ),
                key=lambda item: (item.sequence, item.rank),
            )
        )
        return StallSnapshot(
            stalled=inconsistent and seconds >= self.stall_timeout,
            inconsistent=inconsistent,
            expected_world_size=self.expected_world_size,
            ranks_seen=tuple(sorted(self._progress)),
            pending=pending,
            rank_lifecycle=tuple(
                (rank, lifecycle.state) for rank, lifecycle in sorted(self._lifecycle.items())
            ),
            seconds_without_progress=seconds,
            parse_errors=tuple(self._parse_errors),
        )


@dataclass(frozen=True, slots=True)
class CaptureRunResult:
    incident_dir: Path
    command: tuple[str, ...]
    exit_code: int | None
    stalled: bool
    termination_reason: str | None
    started_at: str
    finished_at: str
    runtime_seconds: float
    stall_snapshot: StallSnapshot | None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _safe_command(command: Sequence[str]) -> tuple[str, ...]:
    if not command:
        raise ValueError("record command may not be empty")
    result: list[str] = []
    for argument in command:
        if not isinstance(argument, str):
            raise TypeError("record command arguments must be strings")
        if "\x00" in argument:
            raise ValueError("record command arguments may not contain NUL bytes")
        result.append(argument)
    return tuple(result)


def _environment_metadata() -> dict[str, object]:
    torch_version: str | None = None
    cuda_version: str | None = None
    cuda_available = False
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return {
        "schema_version": SCHEMA_VERSION,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "cuda_available": cuda_available,
    }


def initialize_capture_artifacts(
    incident_dir: str | os.PathLike[str],
    incident_id: str,
    command: Sequence[str],
    *,
    working_directory: str | os.PathLike[str],
    created_at: str | None = None,
) -> None:
    """Create the stable metadata files required even after a launch failure."""

    directory = Path(incident_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "ranks").mkdir(exist_ok=True)
    timestamp = created_at or _utc_now()
    atomic_write_json(
        directory / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "incident_id": incident_id,
            "session_id": incident_id,
            "state": "recording",
            "created_at": timestamp,
        },
    )
    atomic_write_json(
        directory / "command.json",
        {
            "schema_version": SCHEMA_VERSION,
            "argv": list(_safe_command(command)),
            "cwd": str(Path(working_directory).resolve()),
        },
    )
    atomic_write_json(directory / "environment.json", _environment_metadata())
    atomic_write_json(
        directory / "status.json",
        {"schema_version": SCHEMA_VERSION, "state": "recording"},
    )
    atomic_write_json(
        directory / "diagnosis.json",
        {"schema_version": SCHEMA_VERSION, "state": "pending", "reason": None},
    )


def _write_stream(stream: TextIO | None, chunk: bytes) -> None:
    if stream is None:
        return
    binary = getattr(stream, "buffer", None)
    if binary is not None:
        binary.write(chunk)
        binary.flush()
    else:
        stream.write(chunk.decode("utf-8", errors="replace"))
        stream.flush()


def _pump_output(
    source: BinaryIO,
    destination: BinaryIO,
    terminal: TextIO | None,
    errors: list[BaseException],
) -> None:
    try:
        read = getattr(source, "read1", source.read)
        while True:
            chunk = read(8192)
            if not chunk:
                break
            destination.write(chunk)
            destination.flush()
            _write_stream(terminal, chunk)
    except (OSError, ValueError) as exc:
        errors.append(exc)
    finally:
        with suppress(OSError):
            source.close()


def terminate_process_tree(
    process: subprocess.Popen[bytes],
    *,
    process_group_id: int | None = None,
    grace_seconds: float = 3.0,
) -> None:
    """Terminate an isolated subprocess group, safely and idempotently."""

    if grace_seconds < 0:
        raise ValueError("grace_seconds may not be negative")
    group_id = process.pid if process_group_id is None else process_group_id
    if os.name == "nt":
        if process.poll() is None:
            with suppress(OSError, ValueError):
                process.send_signal(signal.CTRL_BREAK_EVENT)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=grace_seconds)
        # taskkill's argv form is not a shell command and /T reaches descendants.
        taskkill = shutil.which("taskkill.exe")
        try:
            if taskkill is None:
                raise FileNotFoundError("taskkill.exe was not found")
            subprocess.run(
                [taskkill, "/PID", str(group_id), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=max(1.0, grace_seconds),
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            if process.poll() is None:
                process.kill()
    else:
        kill_process_group = cast(Callable[[int, int], None], os.__dict__["killpg"])
        with suppress(ProcessLookupError):
            kill_process_group(group_id, signal.SIGTERM)
        deadline = time.monotonic() + max(0.0, grace_seconds)
        while True:
            # Reap the direct launcher promptly, but do not use its exit as
            # evidence that torchrun's worker process group is empty.
            process.poll()
            try:
                kill_process_group(group_id, 0)
            except ProcessLookupError:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with suppress(ProcessLookupError):
                    kill_process_group(
                        group_id,
                        cast(int, getattr(signal, "SIGKILL", signal.SIGTERM)),
                    )
                break
            time.sleep(min(0.05, remaining))
        if process.poll() is None:
            with suppress(ProcessLookupError):
                kill_process_group(
                    group_id,
                    cast(int, getattr(signal, "SIGKILL", signal.SIGTERM)),
                )
    try:
        process.wait(timeout=max(1.0, grace_seconds))
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            process.kill()
        process.wait()


def run_recorded_command(
    command: Sequence[str],
    *,
    incident_dir: str | os.PathLike[str],
    incident_id: str,
    stall_timeout: float,
    working_directory: str | os.PathLike[str] | None = None,
    base_environment: Mapping[str, str] | None = None,
    stdout_stream: TextIO | None = sys.stdout,
    stderr_stream: TextIO | None = sys.stderr,
    poll_interval: float = 0.1,
    termination_grace: float = 3.0,
    warning_sink: Callable[[str], None] | None = None,
) -> CaptureRunResult:
    """Run, tee, monitor, and finalize one instrumented command.

    The command is always passed to ``Popen`` as an argument vector and every
    child is placed in a new process group.  No shell is involved.
    """

    argv = _safe_command(command)
    if poll_interval <= 0:
        raise ValueError("poll_interval must be positive")
    directory = Path(incident_dir).resolve()
    cwd = Path(working_directory or os.getcwd()).resolve()
    started_at = _utc_now()
    started_clock = time.monotonic()
    initialize_capture_artifacts(
        directory,
        incident_id,
        argv,
        working_directory=cwd,
        created_at=started_at,
    )
    child_environment = build_capture_environment(
        directory,
        incident_id,
        schema_version=SCHEMA_VERSION,
        base_environment=base_environment,
        working_directory=cwd,
        warning_sink=warning_sink,
    )
    creation: dict[str, Any] = {}
    if os.name == "nt":
        creation["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        creation["start_new_session"] = True
    process: subprocess.Popen[bytes] | None = None
    stdout_thread: threading.Thread | None = None
    stderr_thread: threading.Thread | None = None
    pump_errors: list[BaseException] = []
    stalled = False
    termination_reason: str | None = None
    snapshot: StallSnapshot | None = None
    exit_code: int | None = None
    try:
        with (
            (directory / "stdout.log").open("wb") as stdout_log,
            (directory / "stderr.log").open("wb") as stderr_log,
        ):
            process = subprocess.Popen(
                list(argv),
                cwd=cwd,
                env=child_environment,
                stdin=None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                **creation,
            )
            assert process.stdout is not None and process.stderr is not None
            stdout_thread = threading.Thread(
                target=_pump_output,
                args=(process.stdout, stdout_log, stdout_stream, pump_errors),
                name="shardcut-stdout",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_pump_output,
                args=(process.stderr, stderr_log, stderr_stream, pump_errors),
                name="shardcut-stderr",
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()
            monitor = CollectiveProgressMonitor(directory / "ranks", stall_timeout)
            while process.poll() is None:
                snapshot = monitor.poll()
                if snapshot.stalled:
                    stalled = True
                    termination_reason = "collective_stall"
                    atomic_write_json(
                        directory / "diagnosis.json",
                        {
                            "schema_version": SCHEMA_VERSION,
                            "state": "pending",
                            "reason": "collective_stall",
                            "monitor": snapshot.to_dict(),
                        },
                    )
                    terminate_process_tree(
                        process,
                        process_group_id=process.pid,
                        grace_seconds=termination_grace,
                    )
                    break
                time.sleep(min(poll_interval, max(0.01, stall_timeout / 4)))
            exit_code = process.wait()
    except KeyboardInterrupt:
        termination_reason = "interrupted"
        if process is not None:
            terminate_process_tree(
                process,
                process_group_id=process.pid,
                grace_seconds=termination_grace,
            )
            exit_code = process.returncode
        raise
    except OSError as exc:
        termination_reason = "launch_failed"
        atomic_write_json(
            directory / "diagnosis.json",
            {
                "schema_version": SCHEMA_VERSION,
                "state": "unsupported",
                "reason": "launch_failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:4096],
            },
        )
        raise
    finally:
        if process is not None:
            # Safe after natural exit and closes any straggler in the isolated group.
            terminate_process_tree(
                process,
                process_group_id=process.pid,
                grace_seconds=termination_grace,
            )
        for thread in (stdout_thread, stderr_thread):
            if thread is not None:
                thread.join(timeout=max(1.0, termination_grace))
        finished_at = _utc_now()
        runtime = max(0.0, time.monotonic() - started_clock)
        state = "launch_failed" if termination_reason == "launch_failed" else "captured"
        atomic_write_json(
            directory / "status.json",
            {
                "schema_version": SCHEMA_VERSION,
                "state": state,
                "exit_code": exit_code,
                "stalled": stalled,
                "termination_reason": termination_reason,
                "started_at": started_at,
                "finished_at": finished_at,
                "runtime_seconds": round(runtime, 6),
                "output_pump_errors": [str(error) for error in pump_errors],
            },
        )
        atomic_write_json(
            directory / "manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "incident_id": incident_id,
                "session_id": incident_id,
                "state": state,
                "created_at": started_at,
                "finalized_at": finished_at,
            },
        )
    finished_at = _utc_now()
    runtime = max(0.0, time.monotonic() - started_clock)
    return CaptureRunResult(
        incident_dir=directory,
        command=argv,
        exit_code=exit_code,
        stalled=stalled,
        termination_reason=termination_reason,
        started_at=started_at,
        finished_at=finished_at,
        runtime_seconds=runtime,
        stall_snapshot=snapshot,
    )


__all__ = [
    "CaptureRunResult",
    "CollectiveProgressMonitor",
    "PendingCollective",
    "StallSnapshot",
    "initialize_capture_artifacts",
    "run_recorded_command",
    "terminate_process_tree",
]
