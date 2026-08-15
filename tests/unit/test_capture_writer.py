from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from shardcut.capture.writer import TraceWriteError, TraceWriter, atomic_write_json


def test_trace_writer_appends_complete_records_and_fsyncs_begin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = TraceWriter(tmp_path, rank=2)
    fsynced: list[int] = []
    real_fsync = os.fsync

    def observe_fsync(fd: int) -> None:
        fsynced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", observe_fsync)
    writer.write({"phase": "begin", "sequence": 0, "message": "snowman: ☃"})
    writer.write({"phase": "return", "sequence": 0})
    writer.close()
    writer.close()

    lines = (tmp_path / "ranks" / "rank-002.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["phase"] for line in lines] == ["begin", "return"]
    assert json.loads(lines[0])["message"] == "snowman: ☃"
    assert len(fsynced) == 1


def test_trace_writer_rejects_paths_that_escape_through_a_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    session = tmp_path / "session"
    session.mkdir()
    try:
        (session / "ranks").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are not available to this user")

    with pytest.raises(TraceWriteError, match="escapes session directory"):
        TraceWriter(session, rank=0)


def test_atomic_write_json_replaces_the_complete_document(tmp_path: Path) -> None:
    destination = tmp_path / "status.json"
    atomic_write_json(destination, {"state": "recording"})
    atomic_write_json(destination, {"state": "captured", "exit_code": 3})

    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "exit_code": 3,
        "state": "captured",
    }
    assert list(tmp_path.glob(".status.json.*.tmp")) == []


def test_closed_trace_writer_fails_explicitly(tmp_path: Path) -> None:
    writer = TraceWriter(tmp_path, rank=0)
    writer.close()
    with pytest.raises(TraceWriteError, match="closed"):
        writer.write({"phase": "begin"})
