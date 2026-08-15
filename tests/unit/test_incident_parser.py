from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from shardcut.incident.models import CollectiveEvent, EventPhase
from shardcut.incident.parser import (
    IncidentLimitError,
    IncidentParseError,
    load_incident,
    load_json_object,
    load_rank_events,
    parse_event_file,
    parse_event_file_detailed,
)
from shardcut.incident.schema import SCHEMA_VERSION, UnsupportedSchemaVersionError


def _event_dict(*, phase: str = "begin", monotonic_ns: int = 1) -> dict[str, object]:
    error = phase == "error"
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": "session-1",
        "rank": 0,
        "local_rank": 0,
        "world_size": 2,
        "pid": 42,
        "hostname": "host",
        "sequence": 0,
        "process_group": "default",
        "phase": phase,
        "operation": "barrier",
        "async_op": False,
        "tensor_metadata": [],
        "reduce_op": None,
        "source_rank": None,
        "monotonic_ns": monotonic_ns,
        "stack": [],
        "error_type": "RuntimeError" if error else None,
        "error_message": "backend failed" if error else None,
    }


def _line(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode() + b"\n"


def test_parse_event_file_streams_complete_records(tmp_path: Path) -> None:
    path = tmp_path / "rank-000.jsonl"
    path.write_bytes(_line(_event_dict()) + _line(_event_dict(phase="return", monotonic_ns=2)))

    events = parse_event_file(path)

    assert [event.phase for event in events] == [EventPhase.BEGIN, EventPhase.RETURN]


def test_parse_event_file_recovers_invalid_unterminated_final_line(tmp_path: Path) -> None:
    path = tmp_path / "rank-000.jsonl"
    path.write_bytes(_line(_event_dict()) + b'{"schema_version":1,"rank"')

    result = parse_event_file_detailed(path)

    assert len(result.events) == 1
    assert result.truncated_final_line


def test_parse_event_file_rejects_invalid_terminated_line(tmp_path: Path) -> None:
    path = tmp_path / "rank-000.jsonl"
    path.write_bytes(_line(_event_dict()) + b'{"bad":\n')
    with pytest.raises(IncidentParseError, match="invalid JSON"):
        parse_event_file(path)


def test_parse_event_file_accepts_valid_final_line_without_newline(tmp_path: Path) -> None:
    path = tmp_path / "rank-000.jsonl"
    path.write_bytes(_line(_event_dict())[:-1])
    result = parse_event_file_detailed(path)
    assert len(result.events) == 1
    assert not result.truncated_final_line


def test_parse_event_file_rejects_future_schema(tmp_path: Path) -> None:
    path = tmp_path / "rank-000.jsonl"
    event = _event_dict()
    event["schema_version"] = SCHEMA_VERSION + 1
    event["future_field"] = "unknown to v1"
    path.write_bytes(_line(event))
    with pytest.raises(UnsupportedSchemaVersionError, match="newer"):
        parse_event_file(path)


def test_parser_enforces_line_and_file_limits(tmp_path: Path) -> None:
    path = tmp_path / "rank-000.jsonl"
    path.write_bytes(_line(_event_dict()))
    with pytest.raises(IncidentLimitError, match="line limit"):
        parse_event_file(path, maximum_line_bytes=32)
    with pytest.raises(IncidentLimitError, match="event-file limit"):
        parse_event_file(path, maximum_file_bytes=32)


def test_json_reader_rejects_duplicate_keys_and_nonfinite_values(tmp_path: Path) -> None:
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    with pytest.raises(IncidentParseError, match="duplicate"):
        load_json_object(duplicate)

    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"value":NaN}', encoding="utf-8")
    with pytest.raises(IncidentParseError, match="non-finite"):
        load_json_object(nonfinite)


def test_json_reader_wraps_oversized_integer_conversion(tmp_path: Path) -> None:
    oversized = tmp_path / "oversized.json"
    oversized.write_text('{"value":' + ("9" * 5000) + "}", encoding="utf-8")

    with pytest.raises(IncidentParseError, match="invalid JSON number"):
        load_json_object(oversized)


def test_json_reader_rejects_a_symlink_even_when_target_is_contained(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text('{"schema_version": 1}', encoding="utf-8")
    linked = tmp_path / "linked.json"
    try:
        linked.symlink_to(target)
    except OSError as error:
        pytest.skip(f"file symlinks are unavailable: {error}")

    with pytest.raises(IncidentParseError, match="regular non-symlink"):
        load_json_object(linked)


@pytest.mark.skipif(os.name == "nt", reason="named pipes are POSIX filesystem objects")
def test_json_reader_rejects_a_fifo_without_opening_it(tmp_path: Path) -> None:
    fifo = tmp_path / "manifest.json"
    os.mkfifo(fifo)

    with pytest.raises(IncidentParseError, match="regular non-symlink"):
        load_json_object(fifo)


def test_rank_loader_probes_only_bounded_rank_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ranks = tmp_path / "ranks"
    ranks.mkdir()
    (ranks / "rank-000.jsonl").write_bytes(_line(_event_dict()))
    (ranks / "rank-999.jsonl").write_text("ignored", encoding="utf-8")

    def fail_unbounded_enumeration(_path: Path) -> object:
        raise AssertionError("untrusted ranks directory must not be enumerated")

    monkeypatch.setattr(Path, "iterdir", fail_unbounded_enumeration)

    events, truncated = load_rank_events(tmp_path)

    assert tuple(events) == (0,)
    assert not truncated


def test_jsonl_reader_wraps_oversized_integer_conversion(tmp_path: Path) -> None:
    path = tmp_path / "rank-000.jsonl"
    encoded = json.dumps(_event_dict(), separators=(",", ":"))
    path.write_text(
        encoded.replace('"monotonic_ns":1', '"monotonic_ns":' + ("9" * 5000)) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(IncidentParseError, match="invalid JSON number"):
        parse_event_file(path)


def test_load_incident_validates_artifacts_and_reports_truncation(tmp_path: Path) -> None:
    (tmp_path / "ranks").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "incident_id": "incident-1",
                "world_size": 2,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "ranks" / "rank-000.jsonl").write_bytes(_line(_event_dict()) + b'{"partial"')

    incident = load_incident(tmp_path)

    assert incident.incident_id == "incident-1"
    assert incident.truncated_rank_files == (0,)
    assert isinstance(incident.events_by_rank[0][0], CollectiveEvent)


@pytest.mark.parametrize("artifact", ["command.json", "environment.json", "status.json"])
def test_load_incident_requires_schema_on_present_metadata(
    tmp_path: Path,
    artifact: str,
) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "incident_id": "incident-1",
                "world_size": 2,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / artifact).write_text("{}", encoding="utf-8")

    with pytest.raises(IncidentParseError, match=rf"{re.escape(artifact)} is missing"):
        load_incident(tmp_path)


def test_load_incident_rejects_manifest_event_identity_mismatch(tmp_path: Path) -> None:
    (tmp_path / "ranks").mkdir()
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "incident_id": "incident-1",
                "session_id": "different-session",
                "world_size": 2,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "ranks" / "rank-000.jsonl").write_bytes(_line(_event_dict()))

    with pytest.raises(IncidentParseError, match="session_id disagrees"):
        load_incident(tmp_path)
