"""Build the isolated environment used to bootstrap capture workers."""

from __future__ import annotations

import os
import re
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class SitecustomizeConflictWarning(UserWarning):
    """A pre-existing sitecustomize would be shadowed during capture."""


def bootstrap_directory() -> Path:
    """Return the directory Python must search for our ``sitecustomize``."""

    return Path(__file__).resolve().parent


def _candidate_sitecustomize(directory: Path) -> Path | None:
    module_file = directory / "sitecustomize.py"
    if module_file.is_file():
        return module_file.resolve()
    package_file = directory / "sitecustomize" / "__init__.py"
    if package_file.is_file():
        return package_file.resolve()
    return None


def detect_sitecustomize_conflicts(
    python_path: str | None = None,
    *,
    search_paths: Sequence[str | os.PathLike[str]] | None = None,
) -> tuple[Path, ...]:
    """Find other automatic Python instrumentation that capture will shadow.

    No discovered module is imported or executed.  Importing arbitrary user
    instrumentation in the recorder would be surprising and unsafe.
    """

    if search_paths is None:
        entries: list[str | os.PathLike[str]] = []
        if python_path:
            entries.extend(part for part in python_path.split(os.pathsep) if part)
        entries.extend(sys.path)
    else:
        entries = list(search_paths)

    own_file = (bootstrap_directory() / "sitecustomize.py").resolve()
    found: list[Path] = []
    seen_directories: set[Path] = set()
    for entry in entries:
        try:
            directory = Path(entry or os.curdir).expanduser().resolve()
        except (OSError, RuntimeError):
            continue
        if directory in seen_directories or not directory.is_dir():
            continue
        seen_directories.add(directory)
        candidate = _candidate_sitecustomize(directory)
        if candidate is not None and candidate != own_file:
            found.append(candidate)
    return tuple(found)


def build_capture_environment(
    session_dir: str | os.PathLike[str],
    session_id: str,
    *,
    schema_version: int = 1,
    base_environment: Mapping[str, str] | None = None,
    working_directory: str | os.PathLike[str] | None = None,
    warning_sink: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Return a child-only environment with ShardCut bootstrap injection.

    ``os.environ`` is never changed.  Existing ``PYTHONPATH`` entries are
    retained after ShardCut's isolated bootstrap directory.
    """

    if not _SESSION_ID.fullmatch(session_id):
        raise ValueError("session_id must contain only letters, digits, '.', '_' or '-'")
    if schema_version < 1:
        raise ValueError("schema_version must be positive")
    resolved_session = Path(session_dir).expanduser().resolve()
    resolved_session.mkdir(parents=True, exist_ok=True)
    resolved_cwd = Path(working_directory or os.getcwd()).expanduser().resolve()

    environment = dict(os.environ if base_environment is None else base_environment)
    original_pythonpath = environment.get("PYTHONPATH", "")
    conflicts = detect_sitecustomize_conflicts(original_pythonpath)
    if conflicts:
        rendered = ", ".join(str(path) for path in conflicts)
        message = (
            "ShardCut capture will temporarily take precedence over existing "
            f"sitecustomize instrumentation: {rendered}. The files are not modified."
        )
        if warning_sink is None:
            warnings.warn(message, SitecustomizeConflictWarning, stacklevel=2)
        else:
            warning_sink(message)

    # The source root makes the package importable for editable/source-tree
    # execution.  In a wheel it naturally resolves to the site-packages root.
    source_root = bootstrap_directory().parents[1]
    path_entries = [str(bootstrap_directory()), str(source_root)]
    path_entries.extend(part for part in original_pythonpath.split(os.pathsep) if part)
    environment.update(
        {
            "PYTHONPATH": os.pathsep.join(dict.fromkeys(path_entries)),
            "SHARDCUT_CAPTURE_ENABLED": "1",
            "SHARDCUT_SESSION_DIR": str(resolved_session),
            "SHARDCUT_SESSION_ID": session_id,
            "SHARDCUT_SCHEMA_VERSION": str(schema_version),
            "SHARDCUT_WORKING_DIRECTORY": str(resolved_cwd),
        }
    )
    return environment


__all__ = [
    "SitecustomizeConflictWarning",
    "bootstrap_directory",
    "build_capture_environment",
    "detect_sitecustomize_conflicts",
]
