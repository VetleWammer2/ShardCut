from __future__ import annotations

import json
from pathlib import Path

import pytest

from shardcut.cli import (
    _inspection_payload,
    _rank_process_states,
    _read_rank_lifecycle,
    _read_rank_metadata,
    main,
)
from shardcut.incident.diagnosis import diagnose_incident
from shardcut.incident.models import ParsedIncident
from shardcut.incident.schema import SCHEMA_VERSION


def _incident(path: Path, *, state: str = "captured") -> ParsedIncident:
    return ParsedIncident(
        path=path,
        incident_id="incident-1",
        events_by_rank={},
        manifest={
            "schema_version": SCHEMA_VERSION,
            "incident_id": "incident-1",
            "session_id": "session-1",
            "world_size": 3,
        },
        command={},
        environment={},
        status={"schema_version": SCHEMA_VERSION, "state": state},
    )


def _write_lifecycle(path: Path, rank: int, state: object) -> None:
    ranks = path / "ranks"
    ranks.mkdir(exist_ok=True)
    (ranks / f"rank-{rank:03d}.lifecycle.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "session_id": "session-1",
                "rank": rank,
                "local_rank": rank,
                "world_size": 3,
                "pid": 100 + rank,
                "state": state,
                "monotonic_ns": rank + 1,
            }
        ),
        encoding="utf-8",
    )


def test_rank_metadata_reader_accepts_a_contained_regular_file(tmp_path: Path) -> None:
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    (ranks / "rank-000.meta.json").write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "backend": "gloo"}),
        encoding="utf-8",
    )

    assert _read_rank_metadata(tmp_path) == [{"schema_version": SCHEMA_VERSION, "backend": "gloo"}]


def test_rank_metadata_reader_skips_an_unversioned_file(tmp_path: Path) -> None:
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    (ranks / "rank-000.meta.json").write_text(
        json.dumps({"backend": "nccl"}),
        encoding="utf-8",
    )

    assert _read_rank_metadata(tmp_path) == []


def test_rank_metadata_reader_skips_an_unsupported_sidecar_schema(tmp_path: Path) -> None:
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    (ranks / "rank-000.meta.json").write_text(
        json.dumps({"schema_version": SCHEMA_VERSION + 1, "backend": "nccl"}),
        encoding="utf-8",
    )

    assert _read_rank_metadata(tmp_path) == []


def test_rank_metadata_reader_skips_a_symlink_outside_the_incident(tmp_path: Path) -> None:
    incident = tmp_path / "incident"
    ranks = incident / "ranks"
    ranks.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "backend": "nccl"}),
        encoding="utf-8",
    )
    linked_metadata = ranks / "rank-000.meta.json"
    try:
        linked_metadata.symlink_to(outside)
    except OSError as error:
        pytest.skip(f"file symlinks are unavailable: {error}")

    assert _read_rank_metadata(incident) == []


def test_rank_lifecycle_reports_process_state_separately_from_progress(tmp_path: Path) -> None:
    _write_lifecycle(tmp_path, 0, "exited")
    _write_lifecycle(tmp_path, 1, "active")
    incident = _incident(tmp_path)

    assert _read_rank_lifecycle(incident) == {0: "exited", 1: "active"}
    assert _rank_process_states(incident) == {
        "0": "exited",
        "1": "active_at_cleanup",
        "2": "unobserved",
    }
    process_status = _inspection_payload(incident, diagnose_incident(incident))["process_status"]
    assert isinstance(process_status, dict)
    assert process_status["rank_process_states"] == _rank_process_states(incident)
    assert process_status["rank_progress_states"] == {}


def test_rank_lifecycle_rejects_an_invalid_state_without_crashing(tmp_path: Path) -> None:
    _write_lifecycle(tmp_path, 0, ["exited"])

    assert _read_rank_lifecycle(_incident(tmp_path)) == {}


def test_rank_lifecycle_keeps_active_state_for_an_open_recording(tmp_path: Path) -> None:
    _write_lifecycle(tmp_path, 0, "active")

    assert _rank_process_states(_incident(tmp_path, state="recording"))["0"] == "active"


def test_text_inspect_escapes_untrusted_terminal_controls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "incident_id": "incident\x1b[31m\nforged",
                "world_size": 2,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "command.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "argv": ["python", "line\nbreak", "escape\x1b]0;owned"],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "status.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "state": "captured\rspoofed",
                "exit_code": "1\x1b[2J",
            }
        ),
        encoding="utf-8",
    )

    assert main(["inspect", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "\x1b" not in output
    assert "incident\\x1b[31m\\nforged" in output
    assert "line\\nbreak" in output
    assert "escape\\x1b]0;owned" in output
    assert "captured\\rspoofed" in output
    assert "1\\x1b[2J" in output
