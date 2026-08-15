from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from shardcut.incident.parser import load_json_object


def _run(command: list[str], *, cwd: Path, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _diagnostic(result: subprocess.CompletedProcess[str]) -> str:
    return f"exit={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.integration
@pytest.mark.timeout(120)
@pytest.mark.skipif(sys.platform != "linux", reason="validates the mandatory Linux torchrun path")
def test_installed_cli_records_reduces_and_verifies_through_torchrun(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    shardcut = shutil.which("shardcut")
    torchrun = shutil.which("torchrun")
    assert shardcut is not None, "the installed shardcut console command is unavailable"
    assert torchrun is not None, "the installed torchrun console command is unavailable"

    incidents = tmp_path / "incidents"
    record = _run(
        [
            shardcut,
            "record",
            "--stall-timeout",
            "1",
            "--output",
            str(incidents),
            "--",
            torchrun,
            "--standalone",
            "--nproc-per-node=2",
            str(root / "examples" / "order_mismatch" / "train.py"),
        ],
        cwd=root,
        timeout=30,
    )
    assert record.returncode == 124, _diagnostic(record)
    incident_paths = tuple(incidents.iterdir())
    assert len(incident_paths) == 1
    incident = incident_paths[0]

    inspect = _run(
        [shardcut, "inspect", str(incident), "--json"],
        cwd=root,
        timeout=10,
    )
    assert inspect.returncode == 0, _diagnostic(inspect)
    assert json.loads(inspect.stdout)["failure_category"] == "COLLECTIVE_KIND_MISMATCH"

    reproducers = tmp_path / "reproducers"
    reduce = _run(
        [
            shardcut,
            "reduce",
            str(incident),
            "--attempts",
            "1",
            "--candidate-timeout",
            "10",
            "--max-candidates",
            "30",
            "--backend",
            "gloo",
            "--output",
            str(reproducers),
        ],
        cwd=root,
        timeout=70,
    )
    assert reduce.returncode == 0, _diagnostic(reduce)
    repro = next(reproducers.glob("*/repro.py"))
    verify = _run(
        [shardcut, "verify", str(repro), "--attempts", "1", "--timeout", "10"],
        cwd=root,
        timeout=30,
    )
    assert verify.returncode == 0, _diagnostic(verify)
    assert verify.stdout.rstrip().endswith("REPRODUCED")

    rank_pids = [
        int(load_json_object(path, maximum_bytes=64 * 1024)["pid"])
        for path in (incident / "ranks").glob("rank-*.meta.json")
    ]
    deadline = time.monotonic() + 5
    while any(_pid_exists(pid) for pid in rank_pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert rank_pids
    assert not any(_pid_exists(pid) for pid in rank_pids)
