from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from shardcut.runner.process import ManagedProcess, run_process


def _environment() -> dict[str, str]:
    return os.environ.copy()


def _pid_is_alive(pid: int) -> bool:
    if os.name == "nt":
        tasklist = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "tasklist.exe"
        result = subprocess.run(
            [str(tasklist), "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return f'"{pid}"' in result.stdout
    try:
        proc_stat = Path(f"/proc/{pid}/stat")
        if proc_stat.is_file() and proc_stat.read_text(encoding="utf-8").split()[2] == "Z":
            return False
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_run_process_captures_exit_and_bounded_output(tmp_path: Path) -> None:
    script = "import sys; print('x' * 80); print('last-line'); print('problem', file=sys.stderr)"

    result = run_process(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=_environment(),
        timeout_seconds=5,
        max_output_bytes=32,
    )

    assert result.exit_code == 0
    assert not result.timed_out
    assert result.stdout.startswith("[earlier output truncated]\n")
    assert "last-line" in result.stdout
    assert result.stderr == "problem\n"
    assert result.args[:2] == (sys.executable, "-c")


def test_timeout_terminates_process_and_descendant(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "child.pid"
    child_code = "import time; time.sleep(60)"
    parent_code = (
        "import pathlib, subprocess, sys, time; "
        f"child=subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(child.pid), encoding='utf-8'); "
        "print('ready', flush=True); time.sleep(60)"
    )

    started = time.monotonic()
    result = run_process(
        [sys.executable, "-c", parent_code],
        cwd=tmp_path,
        env=_environment(),
        timeout_seconds=0.75,
    )

    assert result.timed_out
    assert result.exit_code is not None
    assert time.monotonic() - started < 10
    assert child_pid_path.is_file()
    child_pid = int(child_pid_path.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while _pid_is_alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_is_alive(child_pid), f"descendant process {child_pid} survived timeout cleanup"


def test_managed_process_cleanup_is_idempotent(tmp_path: Path) -> None:
    process = ManagedProcess(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        cwd=tmp_path,
        env=_environment(),
    )

    process.terminate_tree(grace_seconds=0.2)
    process.terminate_tree(grace_seconds=0.2)

    assert process.poll() is not None


@pytest.mark.skipif(os.name == "nt", reason="post-parent-exit group signaling is POSIX-only")
def test_cleanup_kills_descendant_after_direct_parent_exits(tmp_path: Path) -> None:
    child_pid_path = tmp_path / "orphan.pid"
    child_code = "import time; time.sleep(60)"
    parent_code = (
        "import pathlib, subprocess, sys; "
        f"child=subprocess.Popen([sys.executable, '-c', {child_code!r}]); "
        f"pathlib.Path({str(child_pid_path)!r}).write_text(str(child.pid), encoding='utf-8')"
    )
    child_pid: int | None = None
    try:
        with ManagedProcess(
            [sys.executable, "-c", parent_code],
            cwd=tmp_path,
            env=_environment(),
        ) as process:
            result = process.finish(timeout_seconds=5)
            assert result.exit_code == 0
            child_pid = int(child_pid_path.read_text(encoding="utf-8"))
            assert _pid_is_alive(child_pid)

        deadline = time.monotonic() + 5
        while _pid_is_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_is_alive(child_pid)
    finally:
        if child_pid is not None and _pid_is_alive(child_pid):
            os.kill(child_pid, signal.SIGKILL)


def test_managed_process_rejects_empty_or_nul_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ManagedProcess([], cwd=tmp_path, env=_environment())
    with pytest.raises(ValueError, match="NUL"):
        ManagedProcess([sys.executable, "bad\x00argument"], cwd=tmp_path, env=_environment())
