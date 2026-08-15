from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

import pytest

from shardcut.cli import main
from shardcut.incident.diagnosis import diagnose_incident
from shardcut.incident.parser import load_incident, load_json_object
from shardcut.predicates.models import FailureCategory


def _pid_exists(pid: int) -> bool:
    if os.name == "nt":
        process_query_limited_information = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(  # type: ignore[attr-defined]
            process_query_limited_information,
            False,
            pid,
        )
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]
            return True
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@pytest.mark.integration
@pytest.mark.timeout(90)
def test_record_inspect_reduce_and_verify_real_gloo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = Path(__file__).resolve().parents[2]
    incidents = tmp_path / "incidents"
    command = [
        sys.executable,
        "-m",
        "shardcut.runner.worker_launcher",
        "--world-size",
        "2",
        "--script",
        str(root / "examples" / "order_mismatch" / "train.py"),
    ]
    record_code = main(
        [
            "record",
            "--stall-timeout",
            "0.5",
            "--output",
            str(incidents),
            "--",
            *command,
        ]
    )
    assert record_code == 124
    incident_path = next(incidents.iterdir())
    incident = load_incident(incident_path)
    diagnosis = diagnose_incident(incident)
    assert diagnosis.reducible
    assert diagnosis.failure_category is FailureCategory.COLLECTIVE_KIND_MISMATCH

    capsys.readouterr()
    assert main(["inspect", str(incident_path), "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["failure_category"] == "COLLECTIVE_KIND_MISMATCH"
    assert inspected["backend"] == "gloo"

    reproducers = tmp_path / "reproducers"
    assert (
        main(
            [
                "reduce",
                str(incident_path),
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
            ]
        )
        == 0
    )
    repro = next(reproducers.glob("*/repro.py"))
    assert main(["verify", str(repro), "--attempts", "1", "--timeout", "10"]) == 0

    rank_pids = [
        int(load_json_object(path, maximum_bytes=64 * 1024)["pid"])
        for path in (incident_path / "ranks").glob("rank-*.meta.json")
    ]
    deadline = time.monotonic() + 5
    while any(_pid_exists(pid) for pid in rank_pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert rank_pids
    assert not any(_pid_exists(pid) for pid in rank_pids)
