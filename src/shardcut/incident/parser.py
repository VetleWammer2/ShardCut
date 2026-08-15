"""Bounded, streaming readers for untrusted ShardCut incident data."""

from __future__ import annotations

import json
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shardcut.incident.models import CollectiveEvent, ParsedIncident
from shardcut.incident.schema import (
    DEFAULT_MAX_EVENT_FILE_BYTES,
    DEFAULT_MAX_EVENTS_PER_FILE,
    DEFAULT_MAX_JSON_FILE_BYTES,
    DEFAULT_MAX_JSONL_LINE_BYTES,
    MAX_WORLD_SIZE,
    SchemaValidationError,
    UnsupportedSchemaVersionError,
    validate_schema_version,
)


class IncidentParseError(ValueError):
    """Base class for malformed or unsafe incident input."""


class IncidentLimitError(IncidentParseError):
    """Raised when incident input exceeds an explicit parser safety limit."""


class _JsonSyntaxError(IncidentParseError):
    """Invalid encoding/syntax that may indicate a partially appended line."""


@dataclass(frozen=True, slots=True)
class EventFileParseResult:
    events: tuple[CollectiveEvent, ...]
    truncated_final_line: bool
    bytes_read: int

    def __len__(self) -> int:
        return len(self.events)

    def __iter__(self) -> Iterable[CollectiveEvent]:
        return iter(self.events)

    def __getitem__(self, index: int) -> CollectiveEvent:
        return self.events[index]


def _reject_json_constant(value: str) -> None:
    raise IncidentParseError(f"non-finite JSON number {value!r} is not permitted")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise IncidentParseError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _decode_json(data: bytes, *, description: str) -> object:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise _JsonSyntaxError(f"{description} is not valid UTF-8") from error
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_unique_object,
        )
    except IncidentParseError:
        raise
    except RecursionError as error:
        raise IncidentParseError(f"{description} is nested too deeply") from error
    except json.JSONDecodeError as error:
        raise _JsonSyntaxError(
            f"{description} contains invalid JSON at column {error.colno}: {error.msg}"
        ) from error
    except ValueError as error:
        # Python 3.11 limits decimal-to-int conversion by digit count.  The
        # stdlib decoder reports that guard as a plain ValueError rather than
        # JSONDecodeError, but an untrusted incident must still fail through
        # the parser's documented error boundary.
        raise _JsonSyntaxError(f"{description} contains an invalid JSON number: {error}") from error


def _read_bounded(path: Path, *, maximum_bytes: int) -> bytes:
    if maximum_bytes < 1:
        raise ValueError("maximum_bytes must be positive")
    size = _regular_file_size(path)
    assert size is not None
    if size > maximum_bytes:
        raise IncidentLimitError(
            f"{path} is {size} bytes, exceeding the {maximum_bytes}-byte limit"
        )
    try:
        with path.open("rb") as stream:
            data = stream.read(maximum_bytes + 1)
    except OSError as error:
        raise IncidentParseError(f"cannot read {path}: {error}") from error
    # Recheck after reading because an active recorder may append between stat
    # and open.  A finalized incident is stable, but the parser remains bounded.
    if len(data) > maximum_bytes:
        raise IncidentLimitError(
            f"{path} grew beyond the {maximum_bytes}-byte limit while being read"
        )
    return data


def _regular_file_size(path: Path, *, required: bool = True) -> int | None:
    """Return a file's size without following links or opening special files."""

    try:
        metadata = path.lstat()
    except FileNotFoundError as error:
        if not required:
            return None
        raise IncidentParseError(f"required incident file is missing: {path}") from error
    except OSError as error:
        raise IncidentParseError(f"cannot stat {path}: {error}") from error
    if not stat.S_ISREG(metadata.st_mode):
        raise IncidentParseError(f"incident input must be a regular non-symlink file: {path}")
    return metadata.st_size


def _require_contained(root: Path, path: Path) -> Path:
    try:
        resolved = path.resolve()
        resolved.relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError) as error:
        raise IncidentParseError(f"incident path escapes its directory: {path}") from error
    return resolved


def load_json_object(
    path: str | Path,
    *,
    maximum_bytes: int = DEFAULT_MAX_JSON_FILE_BYTES,
    required: bool = True,
) -> dict[str, Any]:
    """Load one bounded JSON object without accepting duplicate keys or NaN."""

    file_path = Path(path)
    if _regular_file_size(file_path, required=required) is None:
        return {}
    value = _decode_json(
        _read_bounded(file_path, maximum_bytes=maximum_bytes),
        description=str(file_path),
    )
    if not isinstance(value, dict):
        raise IncidentParseError(f"{file_path} must contain a JSON object")
    if "schema_version" in value:
        validate_schema_version(value["schema_version"])
    return value


def parse_event_file_detailed(
    path: str | Path,
    *,
    maximum_file_bytes: int = DEFAULT_MAX_EVENT_FILE_BYTES,
    maximum_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
    maximum_events: int = DEFAULT_MAX_EVENTS_PER_FILE,
) -> EventFileParseResult:
    """Stream a rank JSONL file and recover one incomplete final append.

    Only an invalid, unterminated final line is treated as a crash-truncated
    append.  Invalid newline-terminated records are rejected instead of being
    silently discarded.
    """

    if any(limit < 1 for limit in (maximum_file_bytes, maximum_line_bytes, maximum_events)):
        raise ValueError("parser limits must be positive")
    file_path = Path(path)
    initial_size = _regular_file_size(file_path)
    assert initial_size is not None
    if initial_size > maximum_file_bytes:
        raise IncidentLimitError(
            f"{file_path} is {initial_size} bytes, exceeding the "
            f"{maximum_file_bytes}-byte event-file limit"
        )

    events: list[CollectiveEvent] = []
    bytes_read = 0
    truncated = False
    try:
        stream = file_path.open("rb")
    except OSError as error:
        raise IncidentParseError(f"cannot read {file_path}: {error}") from error
    with stream:
        line_number = 0
        while True:
            raw_line = stream.readline(maximum_line_bytes + 1)
            if not raw_line:
                break
            line_number += 1
            bytes_read += len(raw_line)
            if bytes_read > maximum_file_bytes:
                raise IncidentLimitError(
                    f"{file_path} exceeded the {maximum_file_bytes}-byte "
                    "event-file limit while being read"
                )
            if len(raw_line) > maximum_line_bytes:
                raise IncidentLimitError(
                    f"{file_path}:{line_number} exceeds the {maximum_line_bytes}-byte line limit"
                )
            terminated = raw_line.endswith(b"\n")
            payload = raw_line[:-1] if terminated else raw_line
            if payload.endswith(b"\r"):
                payload = payload[:-1]
            if not payload.strip():
                raise IncidentParseError(f"{file_path}:{line_number} is an empty JSONL record")
            try:
                decoded = _decode_json(payload, description=f"{file_path}:{line_number}")
            except _JsonSyntaxError:
                if not terminated and not stream.read(1):
                    truncated = True
                    break
                raise
            if not isinstance(decoded, Mapping):
                raise IncidentParseError(f"{file_path}:{line_number} must contain a JSON object")
            if len(events) >= maximum_events:
                raise IncidentLimitError(f"{file_path} exceeds the {maximum_events}-event limit")
            try:
                event = CollectiveEvent.from_dict(decoded)
            except UnsupportedSchemaVersionError:
                raise
            except SchemaValidationError as error:
                raise IncidentParseError(
                    f"invalid collective event at {file_path}:{line_number}: {error}"
                ) from error
            events.append(event)

    return EventFileParseResult(tuple(events), truncated, bytes_read)


def parse_event_file(
    path: str | Path,
    *,
    maximum_file_bytes: int = DEFAULT_MAX_EVENT_FILE_BYTES,
    maximum_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
    maximum_events: int = DEFAULT_MAX_EVENTS_PER_FILE,
) -> tuple[CollectiveEvent, ...]:
    """Return validated events from a rank JSONL file."""

    return parse_event_file_detailed(
        path,
        maximum_file_bytes=maximum_file_bytes,
        maximum_line_bytes=maximum_line_bytes,
        maximum_events=maximum_events,
    ).events


def load_rank_events(
    incident_directory: str | Path,
    *,
    maximum_file_bytes: int = DEFAULT_MAX_EVENT_FILE_BYTES,
    maximum_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
    maximum_events: int = DEFAULT_MAX_EVENTS_PER_FILE,
) -> tuple[dict[int, tuple[CollectiveEvent, ...]], tuple[int, ...]]:
    """Load all exactly named per-rank files and report truncated ranks."""

    incident_path = Path(incident_directory)
    ranks_path = incident_path / "ranks"
    try:
        ranks_metadata = ranks_path.lstat()
    except FileNotFoundError:
        return {}, ()
    except OSError as error:
        raise IncidentParseError(f"cannot stat {ranks_path}: {error}") from error
    if not stat.S_ISDIR(ranks_metadata.st_mode):
        raise IncidentParseError(f"incident ranks path is not a regular directory: {ranks_path}")
    _require_contained(incident_path.resolve(), ranks_path)
    rank_paths: list[tuple[int, Path]] = []
    # The v0.1 bound lets us avoid enumerating an attacker-controlled directory.
    # Probe only the eight names that can ever be semantically meaningful.
    for rank in range(MAX_WORLD_SIZE):
        path = ranks_path / f"rank-{rank:03d}.jsonl"
        if _regular_file_size(path, required=False) is None:
            continue
        safe_path = _require_contained(incident_path.resolve(), path)
        rank_paths.append((rank, safe_path))

    events_by_rank: dict[int, tuple[CollectiveEvent, ...]] = {}
    truncated_ranks: list[int] = []
    for rank, path in sorted(rank_paths):
        result = parse_event_file_detailed(
            path,
            maximum_file_bytes=maximum_file_bytes,
            maximum_line_bytes=maximum_line_bytes,
            maximum_events=maximum_events,
        )
        if any(event.rank != rank for event in result.events):
            raise IncidentParseError(
                f"{path} contains an event whose rank does not match its filename"
            )
        events_by_rank[rank] = result.events
        if result.truncated_final_line:
            truncated_ranks.append(rank)
    return events_by_rank, tuple(truncated_ranks)


def _validate_cross_event_consistency(
    events_by_rank: Mapping[int, tuple[CollectiveEvent, ...]],
) -> None:
    sessions: set[str] = set()
    world_sizes: set[int] = set()
    for rank, events in events_by_rank.items():
        previous_ns = -1
        for event in events:
            sessions.add(event.session_id)
            world_sizes.add(event.world_size)
            if event.rank != rank:
                raise IncidentParseError(
                    f"rank {rank} stream contains an event for rank {event.rank}"
                )
            if event.monotonic_ns < previous_ns:
                raise IncidentParseError(
                    f"rank {rank} trace is not monotonic at sequence {event.sequence}"
                )
            previous_ns = event.monotonic_ns
    if len(sessions) > 1:
        raise IncidentParseError("rank traces contain multiple session IDs")
    if len(world_sizes) > 1:
        raise IncidentParseError("rank traces contain inconsistent world sizes")


def load_incident(
    incident_directory: str | Path,
    *,
    maximum_event_file_bytes: int = DEFAULT_MAX_EVENT_FILE_BYTES,
    maximum_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
    maximum_events_per_rank: int = DEFAULT_MAX_EVENTS_PER_FILE,
    maximum_metadata_file_bytes: int = DEFAULT_MAX_JSON_FILE_BYTES,
) -> ParsedIncident:
    """Load an incident directory using only safe JSON decoders."""

    incident_path = Path(incident_directory).resolve()
    if not incident_path.is_dir():
        raise IncidentParseError(f"incident directory does not exist: {incident_path}")
    artifact_paths: dict[str, Path] = {}
    for name in ("manifest.json", "command.json", "environment.json", "status.json"):
        candidate = incident_path / name
        if _regular_file_size(candidate, required=False) is not None:
            artifact_paths[name] = _require_contained(incident_path, candidate)
    manifest = load_json_object(
        artifact_paths.get("manifest.json", incident_path / "manifest.json"),
        maximum_bytes=maximum_metadata_file_bytes,
        required=True,
    )
    if "schema_version" not in manifest:
        raise IncidentParseError("manifest.json is missing schema_version")
    validate_schema_version(manifest["schema_version"])
    command = load_json_object(
        artifact_paths.get("command.json", incident_path / "command.json"),
        maximum_bytes=maximum_metadata_file_bytes,
        required=False,
    )
    environment = load_json_object(
        artifact_paths.get("environment.json", incident_path / "environment.json"),
        maximum_bytes=maximum_metadata_file_bytes,
        required=False,
    )
    status = load_json_object(
        artifact_paths.get("status.json", incident_path / "status.json"),
        maximum_bytes=maximum_metadata_file_bytes,
        required=False,
    )
    for name, document in (
        ("command.json", command),
        ("environment.json", environment),
        ("status.json", status),
    ):
        if name in artifact_paths and "schema_version" not in document:
            raise IncidentParseError(f"{name} is missing schema_version")
    events_by_rank, truncated_ranks = load_rank_events(
        incident_path,
        maximum_file_bytes=maximum_event_file_bytes,
        maximum_line_bytes=maximum_line_bytes,
        maximum_events=maximum_events_per_rank,
    )
    _validate_cross_event_consistency(events_by_rank)

    raw_world_size = manifest.get("world_size")
    if raw_world_size is not None:
        if (
            not isinstance(raw_world_size, int)
            or isinstance(raw_world_size, bool)
            or not 1 <= raw_world_size <= MAX_WORLD_SIZE
        ):
            raise IncidentParseError(
                f"manifest world_size must be an integer between 1 and {MAX_WORLD_SIZE}"
            )
        event_world_sizes = {
            event.world_size for events in events_by_rank.values() for event in events
        }
        if event_world_sizes and event_world_sizes != {raw_world_size}:
            raise IncidentParseError("manifest world_size disagrees with the collective events")
        if any(rank >= raw_world_size for rank in events_by_rank):
            raise IncidentParseError("rank trace filename is outside the manifest world_size")
    raw_session_id = manifest.get("session_id")
    if raw_session_id is not None:
        if not isinstance(raw_session_id, str) or not raw_session_id:
            raise IncidentParseError("manifest session_id must be a non-empty string")
        event_sessions = {
            event.session_id for events in events_by_rank.values() for event in events
        }
        if event_sessions and event_sessions != {raw_session_id}:
            raise IncidentParseError("manifest session_id disagrees with the collective events")

    raw_incident_id = manifest.get("incident_id", incident_path.name)
    if not isinstance(raw_incident_id, str) or not raw_incident_id:
        raise IncidentParseError("manifest incident_id must be a non-empty string")
    return ParsedIncident(
        path=incident_path,
        incident_id=raw_incident_id,
        events_by_rank=events_by_rank,
        manifest=manifest,
        command=command,
        environment=environment,
        status=status,
        truncated_rank_files=truncated_ranks,
    )


__all__ = [
    "EventFileParseResult",
    "IncidentLimitError",
    "IncidentParseError",
    "load_incident",
    "load_json_object",
    "load_rank_events",
    "parse_event_file",
    "parse_event_file_detailed",
]
