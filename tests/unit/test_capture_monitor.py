from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from shardcut.capture.monitor import (
    CollectiveProgressMonitor,
    run_recorded_command,
    terminate_process_tree,
)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _event(
    rank: int,
    world_size: int,
    sequence: int,
    phase: str,
    *,
    operation: str = "all_reduce",
    shape: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "session_id": "test",
        "rank": rank,
        "local_rank": rank,
        "world_size": world_size,
        "pid": 100 + rank,
        "hostname": "host",
        "sequence": sequence,
        "process_group": "default",
        "phase": phase,
        "operation": operation,
        "async_op": False,
        "tensor_metadata": [
            {
                "shape": shape or [1],
                "dtype": "torch.float32",
                "device_type": "cpu",
                "device_index": None,
                "numel": 1,
                "requires_grad": False,
            }
        ],
        "reduce_op": "SUM" if operation == "all_reduce" else None,
        "source_rank": 0 if operation == "broadcast" else None,
        "monotonic_ns": 1,
        "stack": [],
        "error_type": None,
        "error_message": None,
    }


def _append(ranks: Path, rank: int, event: dict[str, Any], *, newline: bool = True) -> None:
    ranks.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(event).encode("utf-8") + (b"\n" if newline else b"")
    with (ranks / f"rank-{rank:03d}.jsonl").open("ab") as stream:
        stream.write(encoded)
        stream.flush()


def _write_lifecycle(
    ranks: Path,
    rank: int,
    world_size: int,
    state: str,
    *,
    monotonic_ns: int,
) -> None:
    ranks.mkdir(parents=True, exist_ok=True)
    value = {
        "schema_version": 1,
        "session_id": "test",
        "rank": rank,
        "local_rank": rank,
        "world_size": world_size,
        "pid": 100 + rank,
        "state": state,
        "monotonic_ns": monotonic_ns,
    }
    (ranks / f"rank-{rank:03d}.lifecycle.json").write_text(json.dumps(value), encoding="utf-8")


def test_long_compute_and_consistent_collective_do_not_start_stall_timer(
    tmp_path: Path,
) -> None:
    clock = Clock()
    ranks = tmp_path / "ranks"
    monitor = CollectiveProgressMonitor(ranks, 5, clock=clock)

    assert not monitor.poll().inconsistent
    clock.now = 100
    assert not monitor.poll().stalled
    _append(ranks, 0, _event(0, 2, 0, "begin"))
    assert not monitor.poll().inconsistent
    clock.now = 200
    assert not monitor.poll().stalled

    # The lagging rank eventually reaches the same collective.  No timer was
    # inherited from the legitimate compute skew.
    _append(ranks, 1, _event(1, 2, 0, "begin"))
    assert not monitor.poll().inconsistent
    clock.now = 300
    assert not monitor.poll().stalled


def test_inconsistent_unmatched_begin_stalls_only_after_progress_stops(
    tmp_path: Path,
) -> None:
    clock = Clock()
    ranks = tmp_path / "ranks"
    monitor = CollectiveProgressMonitor(ranks, 5, clock=clock)
    _append(ranks, 0, _event(0, 2, 0, "begin", operation="all_reduce"))

    first = monitor.poll()
    assert not first.inconsistent and not first.stalled
    clock.now = 4.9
    assert not monitor.poll().stalled

    # New divergent progress resets the clock instead of inheriting rank 0's age.
    _append(ranks, 1, _event(1, 2, 0, "begin", operation="broadcast"))
    assert not monitor.poll().stalled
    clock.now = 9.8
    assert not monitor.poll().stalled
    clock.now = 10.0
    snapshot = monitor.poll()
    assert snapshot.stalled
    assert {item.operation for item in snapshot.pending} == {"all_reduce", "broadcast"}


def test_return_closes_pending_collective_and_cancels_stall(tmp_path: Path) -> None:
    clock = Clock()
    ranks = tmp_path / "ranks"
    monitor = CollectiveProgressMonitor(ranks, 1, clock=clock)
    _append(ranks, 0, _event(0, 2, 0, "begin", operation="all_reduce"))
    _append(ranks, 1, _event(1, 2, 0, "begin", operation="broadcast"))
    assert monitor.poll().inconsistent
    _append(ranks, 0, _event(0, 2, 0, "return"))
    _append(ranks, 1, _event(1, 2, 0, "return", operation="broadcast"))
    clock.now = 10
    snapshot = monitor.poll()
    assert not snapshot.inconsistent
    assert not snapshot.stalled
    assert snapshot.pending == ()


def test_truncated_last_jsonl_record_is_recovered_when_completed(tmp_path: Path) -> None:
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    path = ranks / "rank-000.jsonl"
    payload = json.dumps(_event(0, 2, 0, "begin")).encode("utf-8")
    midpoint = len(payload) // 2
    path.write_bytes(payload[:midpoint])
    monitor = CollectiveProgressMonitor(ranks, 1)

    assert monitor.poll().ranks_seen == ()
    with path.open("ab") as stream:
        stream.write(payload[midpoint:] + b"\n")
    snapshot = monitor.poll()
    assert snapshot.ranks_seen == (0,)
    assert not snapshot.inconsistent
    assert snapshot.parse_errors == ()


def test_exited_rank_arms_missing_collective_stall(tmp_path: Path) -> None:
    clock = Clock()
    ranks = tmp_path / "ranks"
    monitor = CollectiveProgressMonitor(ranks, 5, clock=clock)
    _append(ranks, 0, _event(0, 2, 1, "begin"))
    _write_lifecycle(ranks, 1, 2, "active", monotonic_ns=1)

    clock.now = 100
    snapshot = monitor.poll()
    assert not snapshot.inconsistent
    clock.now = 200
    assert not monitor.poll().stalled

    _write_lifecycle(ranks, 1, 2, "exited", monotonic_ns=2)
    snapshot = monitor.poll()
    assert snapshot.inconsistent
    assert snapshot.rank_lifecycle == ((1, "exited"),)
    clock.now = 204.9
    assert not monitor.poll().stalled
    clock.now = 205
    assert monitor.poll().stalled


def test_invalid_lifecycle_schema_is_ignored(tmp_path: Path) -> None:
    ranks = tmp_path / "ranks"
    monitor = CollectiveProgressMonitor(ranks, 1)
    _append(ranks, 0, _event(0, 2, 0, "begin"))
    ranks.mkdir(exist_ok=True)
    (ranks / "rank-001.lifecycle.json").write_text(
        json.dumps({"schema_version": 999, "rank": 1, "state": "exited"}),
        encoding="utf-8",
    )

    snapshot = monitor.poll()

    assert not snapshot.inconsistent
    assert snapshot.rank_lifecycle == ()
    assert any("invalid lifecycle" in error for error in snapshot.parse_errors)


def test_oversized_lifecycle_evidence_is_ignored_without_arming(tmp_path: Path) -> None:
    ranks = tmp_path / "ranks"
    monitor = CollectiveProgressMonitor(ranks, 1)
    _append(ranks, 0, _event(0, 2, 0, "begin"))
    (ranks / "rank-001.lifecycle.json").write_bytes(b"x" * (20 * 1024))

    snapshot = monitor.poll()

    assert not snapshot.inconsistent
    assert snapshot.rank_lifecycle == ()
    assert any("oversized lifecycle" in error for error in snapshot.parse_errors)


def test_recorded_command_streams_and_captures_output(tmp_path: Path) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    warnings: list[str] = []
    result = run_recorded_command(
        [
            sys.executable,
            "-c",
            "import sys; print('hello'); print('problem', file=sys.stderr)",
        ],
        incident_dir=tmp_path / "incident",
        incident_id="test-session",
        stall_timeout=0.5,
        working_directory=tmp_path,
        stdout_stream=stdout,
        stderr_stream=stderr,
        termination_grace=0.2,
        warning_sink=warnings.append,
    )

    assert result.exit_code == 0
    assert not result.stalled
    assert stdout.getvalue().strip() == "hello"
    assert stderr.getvalue().strip() == "problem"
    assert (result.incident_dir / "stdout.log").read_text(encoding="utf-8").strip() == "hello"
    status = json.loads((result.incident_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "captured"
    assert status["exit_code"] == 0


def test_recorded_command_terminates_a_confirmed_collective_stall(
    tmp_path: Path,
) -> None:
    script = """
import json
import os
import time
from pathlib import Path

ranks = Path(os.environ["SHARDCUT_SESSION_DIR"]) / "ranks"
ranks.mkdir(parents=True, exist_ok=True)
base = {
    "schema_version": 1,
    "session_id": os.environ["SHARDCUT_SESSION_ID"],
    "local_rank": 0,
    "world_size": 2,
    "pid": os.getpid(),
    "hostname": "host",
    "sequence": 0,
    "process_group": "default",
    "phase": "begin",
    "async_op": False,
    "tensor_metadata": [],
    "reduce_op": None,
    "source_rank": None,
    "monotonic_ns": 1,
    "stack": [],
    "error_type": None,
    "error_message": None,
}
for rank, operation in ((0, "all_reduce"), (1, "broadcast")):
    event = dict(base, rank=rank, local_rank=rank, operation=operation)
    (ranks / f"rank-{rank:03d}.jsonl").write_text(json.dumps(event) + "\\n")
time.sleep(30)
"""
    started = time.monotonic()
    result = run_recorded_command(
        [sys.executable, "-c", script],
        incident_dir=tmp_path / "incident",
        incident_id="stall-session",
        stall_timeout=0.25,
        working_directory=tmp_path,
        stdout_stream=None,
        stderr_stream=None,
        poll_interval=0.02,
        termination_grace=0.2,
        warning_sink=lambda _: None,
    )

    assert time.monotonic() - started < 5
    assert result.stalled
    assert result.termination_reason == "collective_stall"
    assert result.exit_code != 0
    diagnosis = json.loads((result.incident_dir / "diagnosis.json").read_text(encoding="utf-8"))
    assert diagnosis["reason"] == "collective_stall"
    assert diagnosis["monitor"]["stalled"] is True


def _pid_exists(pid: int) -> bool:
    if os.name != "nt":
        proc_stat = Path(f"/proc/{pid}/stat")
        try:
            if proc_stat.is_file() and proc_stat.read_text(encoding="utf-8").split()[2] == "Z":
                return False
        except (OSError, IndexError):
            pass
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


@pytest.mark.skipif(
    not hasattr(signal, "CTRL_BREAK_EVENT") and os.name == "nt", reason="no process group signals"
)
def test_process_tree_cleanup_is_idempotent(tmp_path: Path) -> None:
    child_code = """
import subprocess
import sys
import time

child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(child.pid, flush=True)
time.sleep(60)
"""
    options: dict[str, Any] = {
        "cwd": tmp_path,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.DEVNULL,
    }
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    process = subprocess.Popen([sys.executable, "-c", child_code], **options)
    assert process.stdout is not None
    descendant_pid = int(process.stdout.readline().decode("ascii").strip())
    try:
        terminate_process_tree(process, grace_seconds=0.2)
        terminate_process_tree(process, grace_seconds=0.2)
        deadline = time.monotonic() + 3
        while _pid_exists(descendant_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_exists(descendant_pid)
    finally:
        if process.poll() is None:
            process.kill()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group escalation regression")
def test_process_tree_cleanup_escalates_after_launcher_exits(tmp_path: Path) -> None:
    ready_path = tmp_path / "descendant.ready"
    child_code = (
        "import pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"pathlib.Path({str(ready_path)!r}).write_text('ready', encoding='utf-8'); "
        "time.sleep(60)"
    )
    parent_code = (
        "import subprocess, sys; "
        f"child = subprocess.Popen([sys.executable, '-c', {child_code!r}], "
        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print(child.pid, flush=True)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", parent_code],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    assert process.stdout is not None
    descendant_pid = int(process.stdout.readline().decode("ascii").strip())
    try:
        process.wait(timeout=5)
        deadline = time.monotonic() + 5
        while not ready_path.is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_path.is_file()

        terminate_process_tree(process, grace_seconds=0.1)

        deadline = time.monotonic() + 5
        while _pid_exists(descendant_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_exists(descendant_pid)
    finally:
        if _pid_exists(descendant_pid):
            os.kill(descendant_pid, signal.SIGKILL)
