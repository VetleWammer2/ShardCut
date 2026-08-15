from __future__ import annotations

import os
from pathlib import Path

from shardcut.bootstrap import (
    bootstrap_directory,
    build_capture_environment,
    detect_sitecustomize_conflicts,
)


def test_detects_existing_sitecustomize_without_importing_it(tmp_path: Path) -> None:
    marker = tmp_path / "imported"
    sitecustomize = tmp_path / "sitecustomize.py"
    sitecustomize.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n", encoding="utf-8"
    )

    conflicts = detect_sitecustomize_conflicts(search_paths=[tmp_path])

    assert conflicts == (sitecustomize.resolve(),)
    assert not marker.exists()


def test_capture_environment_is_child_only_and_preserves_pythonpath(
    tmp_path: Path,
) -> None:
    original = {"PYTHONPATH": str(tmp_path / "user-code"), "UNCHANGED": "yes"}
    warnings: list[str] = []

    result = build_capture_environment(
        tmp_path / "incident",
        "01JTEST",
        base_environment=original,
        working_directory=tmp_path,
        warning_sink=warnings.append,
    )

    assert original == {"PYTHONPATH": str(tmp_path / "user-code"), "UNCHANGED": "yes"}
    entries = result["PYTHONPATH"].split(os.pathsep)
    assert entries[0] == str(bootstrap_directory())
    assert entries[-1] == str(tmp_path / "user-code")
    assert result["SHARDCUT_CAPTURE_ENABLED"] == "1"
    assert result["SHARDCUT_SESSION_ID"] == "01JTEST"
    assert result["SHARDCUT_WORKING_DIRECTORY"] == str(tmp_path.resolve())
    assert result["UNCHANGED"] == "yes"


def test_capture_environment_reports_sitecustomize_conflict(tmp_path: Path) -> None:
    (tmp_path / "sitecustomize.py").write_text("value = 1\n", encoding="utf-8")
    warnings: list[str] = []

    build_capture_environment(
        tmp_path / "incident",
        "session-1",
        base_environment={"PYTHONPATH": str(tmp_path)},
        warning_sink=warnings.append,
    )

    assert len(warnings) == 1
    assert "sitecustomize" in warnings[0]
    assert str(tmp_path / "sitecustomize.py") in warnings[0]
