from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO


class _BoundedText:
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._chunks: deque[str] = deque()
        self._size = 0
        self._lock = threading.Lock()
        self.truncated = False

    def append(self, value: str) -> None:
        with self._lock:
            self._chunks.append(value)
            self._size += len(value.encode("utf-8", errors="replace"))
            while self._chunks and self._size > self._limit:
                removed = self._chunks.popleft()
                self._size -= len(removed.encode("utf-8", errors="replace"))
                self.truncated = True

    def value(self) -> str:
        with self._lock:
            prefix = "[earlier output truncated]\n" if self.truncated else ""
            return prefix + "".join(self._chunks)


def _pump(stream: IO[str], destination: _BoundedText) -> None:
    try:
        for line in iter(stream.readline, ""):
            destination.append(line)
    finally:
        stream.close()


@dataclass(frozen=True, slots=True)
class ProcessResult:
    args: tuple[str, ...]
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float


class ManagedProcess:
    """A subprocess whose descendants can be terminated as one unit."""

    def __init__(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        max_output_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        if not args or any("\x00" in item for item in args):
            raise ValueError("process arguments must be non-empty and cannot contain NUL")
        self._args = tuple(args)
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self._started = time.monotonic()
        self._process = subprocess.Popen(
            list(args),
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=os.name != "nt",
            creationflags=creationflags,
            shell=False,
        )
        if self._process.stdout is None or self._process.stderr is None:
            raise RuntimeError("failed to create subprocess pipes")
        self._stdout = _BoundedText(max_output_bytes)
        self._stderr = _BoundedText(max_output_bytes)
        self._threads = (
            threading.Thread(target=_pump, args=(self._process.stdout, self._stdout), daemon=True),
            threading.Thread(target=_pump, args=(self._process.stderr, self._stderr), daemon=True),
        )
        for thread in self._threads:
            thread.start()
        self._cleaned = False

    @property
    def pid(self) -> int:
        return self._process.pid

    def poll(self) -> int | None:
        return self._process.poll()

    def terminate_tree(self, grace_seconds: float = 2.0) -> None:
        if self._cleaned:
            return
        if os.name == "nt":
            if self.poll() is not None:
                # Without a Job Object, Windows cannot reliably recover the
                # descendants of a process after their direct parent exits.
                self._cleaned = True
                return
            taskkill = (
                Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "taskkill.exe"
            )
            subprocess.run(
                [str(taskkill), "/PID", str(self.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=max(grace_seconds, 1.0),
            )
        else:
            # The session ID and process-group ID remain the original leader's
            # PID after that leader exits. Signal the group unconditionally so
            # a crashed launcher cannot orphan its workers.
            with suppress(ProcessLookupError):
                os.killpg(self.pid, signal.SIGTERM)  # type: ignore[attr-defined]  # POSIX only.
            deadline = time.monotonic() + max(grace_seconds, 0.0)
            while time.monotonic() < deadline:
                # Reap the direct child promptly; an unreaped group leader can
                # otherwise make an already-empty group appear alive.
                self._process.poll()
                try:
                    os.killpg(self.pid, 0)  # type: ignore[attr-defined]  # POSIX only.
                except ProcessLookupError:
                    break
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
            else:
                with suppress(ProcessLookupError):
                    os.killpg(  # type: ignore[attr-defined]  # POSIX only.
                        self.pid,
                        signal.SIGKILL,  # type: ignore[attr-defined]  # POSIX only.
                    )
        try:
            self._process.wait(timeout=max(grace_seconds, 1.0))
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait(timeout=max(grace_seconds, 1.0))
        self._cleaned = True

    def finish(self, timeout_seconds: float | None = None) -> ProcessResult:
        timed_out = False
        exit_code: int | None
        try:
            exit_code = self._process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            self.terminate_tree()
            exit_code = self._process.poll()
        for thread in self._threads:
            thread.join(timeout=1.0)
        return ProcessResult(
            args=self._args,
            exit_code=exit_code,
            stdout=self._stdout.value(),
            stderr=self._stderr.value(),
            timed_out=timed_out,
            duration_seconds=time.monotonic() - self._started,
        )

    def snapshot_output(self) -> tuple[str, str]:
        return self._stdout.value(), self._stderr.value()

    def __enter__(self) -> ManagedProcess:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.terminate_tree()


def run_process(
    args: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_seconds: float,
    max_output_bytes: int = 4 * 1024 * 1024,
) -> ProcessResult:
    with ManagedProcess(args, cwd=cwd, env=env, max_output_bytes=max_output_bytes) as process:
        return process.finish(timeout_seconds)
