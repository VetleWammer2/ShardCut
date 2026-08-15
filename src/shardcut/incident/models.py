"""Typed storage models for version 1 ShardCut collective traces."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from shardcut.incident.schema import (
    MAX_ERROR_MESSAGE_LENGTH,
    MAX_ERROR_TYPE_LENGTH,
    MAX_HOSTNAME_LENGTH,
    MAX_OPERATION_LENGTH,
    MAX_PROCESS_GROUP_LENGTH,
    MAX_SESSION_ID_LENGTH,
    MAX_STACK_FRAMES,
    MAX_STACK_PATH_LENGTH,
    MAX_TENSOR_DIMENSIONS,
    MAX_TENSORS_PER_EVENT,
    MAX_WORLD_SIZE,
    MIN_WORLD_SIZE,
    SchemaValidationError,
    validate_schema_version,
)

_WINDOWS_ABSOLUTE_PATH = re.compile(r"^[A-Za-z]:[/\\]")


class EventPhase(str, Enum):
    BEGIN = "begin"
    RETURN = "return"
    ERROR = "error"


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise SchemaValidationError(f"{name} must be an integer >= {minimum}")
    return value


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise SchemaValidationError(f"{name} must be a boolean")
    return value


def _require_string(
    name: str,
    value: object,
    *,
    maximum_length: int,
    allow_empty: bool = False,
) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"{name} must be a string")
    if not allow_empty and not value:
        raise SchemaValidationError(f"{name} must not be empty")
    if len(value) > maximum_length:
        raise SchemaValidationError(
            f"{name} exceeds the maximum length of {maximum_length} characters"
        )
    if "\x00" in value:
        raise SchemaValidationError(f"{name} must not contain NUL bytes")
    return value


def _optional_string(
    name: str,
    value: object,
    *,
    maximum_length: int,
    allow_empty: bool = False,
) -> str | None:
    if value is None:
        return None
    return _require_string(name, value, maximum_length=maximum_length, allow_empty=allow_empty)


def _expect_mapping(name: str, value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise SchemaValidationError(f"{name} must be a JSON object")
    for key in value:
        if not isinstance(key, str):
            raise SchemaValidationError(f"{name} keys must be strings")
    return value


def _expect_sequence(name: str, value: object) -> list[object] | tuple[object, ...]:
    if not isinstance(value, list | tuple):
        raise SchemaValidationError(f"{name} must be a JSON array")
    return value


def _check_keys(
    value: Mapping[str, object],
    *,
    model: str,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> None:
    missing = required.difference(value)
    if missing:
        raise SchemaValidationError(
            f"{model} is missing required field(s): {', '.join(sorted(missing))}"
        )
    unknown = set(value).difference(required, optional)
    if unknown:
        raise SchemaValidationError(
            f"{model} contains unknown field(s): {', '.join(sorted(unknown))}"
        )


def _shape_numel(shape: tuple[int, ...]) -> int:
    # math.prod(()) is 1, matching the numel of a scalar tensor.
    return math.prod(shape)


@dataclass(frozen=True, slots=True)
class TensorMetadata:
    shape: tuple[int, ...]
    dtype: str
    device_type: str
    device_index: int | None
    numel: int
    requires_grad: bool

    def __post_init__(self) -> None:
        raw_shape: object = self.shape
        if not isinstance(raw_shape, tuple):
            if not isinstance(raw_shape, list):
                raise SchemaValidationError("tensor shape must be an iterable of integers")
            object.__setattr__(self, "shape", tuple(raw_shape))
        if len(self.shape) > MAX_TENSOR_DIMENSIONS:
            raise SchemaValidationError(
                f"tensor shape has more than {MAX_TENSOR_DIMENSIONS} dimensions"
            )
        for dimension in self.shape:
            _require_int("tensor shape dimension", dimension)
        _require_string("tensor dtype", self.dtype, maximum_length=128)
        _require_string("tensor device_type", self.device_type, maximum_length=64)
        if self.device_index is not None:
            _require_int("tensor device_index", self.device_index)
        _require_int("tensor numel", self.numel)
        _require_bool("tensor requires_grad", self.requires_grad)
        expected_numel = _shape_numel(self.shape)
        if self.numel != expected_numel:
            raise SchemaValidationError(
                f"tensor numel {self.numel} does not match shape {self.shape} "
                f"(expected {expected_numel})"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "device_type": self.device_type,
            "device_index": self.device_index,
            "numel": self.numel,
            "requires_grad": self.requires_grad,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TensorMetadata:
        data = _expect_mapping("tensor metadata", value)
        _check_keys(
            data,
            model="tensor metadata",
            required=frozenset(
                {
                    "shape",
                    "dtype",
                    "device_type",
                    "device_index",
                    "numel",
                    "requires_grad",
                }
            ),
        )
        raw_shape = _expect_sequence("tensor shape", data["shape"])
        shape = tuple(_require_int("tensor shape dimension", item) for item in raw_shape)
        raw_index = data["device_index"]
        device_index = None if raw_index is None else _require_int("tensor device_index", raw_index)
        return cls(
            shape=shape,
            dtype=_require_string("tensor dtype", data["dtype"], maximum_length=128),
            device_type=_require_string(
                "tensor device_type", data["device_type"], maximum_length=64
            ),
            device_index=device_index,
            numel=_require_int("tensor numel", data["numel"]),
            requires_grad=_require_bool("tensor requires_grad", data["requires_grad"]),
        )


@dataclass(frozen=True, slots=True)
class StackFrame:
    relative_path: str
    line: int
    function: str

    def __post_init__(self) -> None:
        path = _require_string(
            "stack relative_path",
            self.relative_path,
            maximum_length=MAX_STACK_PATH_LENGTH,
        ).replace("\\", "/")
        # Pseudo filenames such as <frozen importlib._bootstrap> carry no local
        # path and are safe.  Real paths must stay relative and traversal-free.
        if not (path.startswith("<") and path.endswith(">")):
            if path.startswith("/") or _WINDOWS_ABSOLUTE_PATH.match(path):
                raise SchemaValidationError("stack relative_path must not be absolute")
            if ".." in path.split("/"):
                raise SchemaValidationError("stack relative_path must not contain parent traversal")
        object.__setattr__(self, "relative_path", path)
        _require_int("stack line", self.line, minimum=1)
        _require_string("stack function", self.function, maximum_length=512)

    def to_dict(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "line": self.line,
            "function": self.function,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> StackFrame:
        data = _expect_mapping("stack frame", value)
        _check_keys(
            data,
            model="stack frame",
            required=frozenset({"relative_path", "line", "function"}),
        )
        return cls(
            relative_path=_require_string(
                "stack relative_path",
                data["relative_path"],
                maximum_length=MAX_STACK_PATH_LENGTH,
            ),
            line=_require_int("stack line", data["line"], minimum=1),
            function=_require_string("stack function", data["function"], maximum_length=512),
        )


@dataclass(frozen=True, slots=True)
class CollectiveEvent:
    schema_version: int
    session_id: str
    rank: int
    local_rank: int
    world_size: int
    pid: int
    hostname: str
    sequence: int
    process_group: str
    phase: EventPhase
    operation: str
    async_op: bool
    tensor_metadata: tuple[TensorMetadata, ...]
    reduce_op: str | None
    source_rank: int | None
    monotonic_ns: int
    stack: tuple[StackFrame, ...]
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        validate_schema_version(self.schema_version)
        _require_string(
            "session_id",
            self.session_id,
            maximum_length=MAX_SESSION_ID_LENGTH,
        )
        world_size = _require_int("world_size", self.world_size, minimum=MIN_WORLD_SIZE)
        if world_size > MAX_WORLD_SIZE:
            raise SchemaValidationError(
                f"world_size {world_size} exceeds the v0.1 maximum of {MAX_WORLD_SIZE}"
            )
        rank = _require_int("rank", self.rank)
        if rank >= world_size:
            raise SchemaValidationError(f"rank {rank} must be smaller than world_size {world_size}")
        local_rank = _require_int("local_rank", self.local_rank)
        if local_rank >= world_size:
            raise SchemaValidationError(
                f"local_rank {local_rank} must be smaller than world_size {world_size}"
            )
        _require_int("pid", self.pid, minimum=1)
        _require_string("hostname", self.hostname, maximum_length=MAX_HOSTNAME_LENGTH)
        _require_int("sequence", self.sequence)
        _require_string(
            "process_group",
            self.process_group,
            maximum_length=MAX_PROCESS_GROUP_LENGTH,
        )
        raw_phase: object = self.phase
        if not isinstance(raw_phase, EventPhase):
            if not isinstance(raw_phase, str):
                raise SchemaValidationError("phase must be a string")
            try:
                object.__setattr__(self, "phase", EventPhase(raw_phase))
            except (TypeError, ValueError) as error:
                raise SchemaValidationError(
                    f"phase must be one of: {', '.join(item.value for item in EventPhase)}"
                ) from error
        _require_string("operation", self.operation, maximum_length=MAX_OPERATION_LENGTH)
        _require_bool("async_op", self.async_op)
        raw_tensor_metadata: object = self.tensor_metadata
        if not isinstance(raw_tensor_metadata, tuple):
            if not isinstance(raw_tensor_metadata, list):
                raise SchemaValidationError("tensor_metadata must be iterable")
            object.__setattr__(self, "tensor_metadata", tuple(raw_tensor_metadata))
        if len(self.tensor_metadata) > MAX_TENSORS_PER_EVENT:
            raise SchemaValidationError(
                f"event has more than {MAX_TENSORS_PER_EVENT} tensor metadata entries"
            )
        if not all(isinstance(item, TensorMetadata) for item in self.tensor_metadata):
            raise SchemaValidationError("tensor_metadata entries must be TensorMetadata instances")
        if self.reduce_op is not None:
            _require_string("reduce_op", self.reduce_op, maximum_length=128)
        if self.source_rank is not None:
            source_rank = _require_int("source_rank", self.source_rank)
            if source_rank >= world_size:
                raise SchemaValidationError(
                    f"source_rank {source_rank} must be smaller than world_size {world_size}"
                )
        _require_int("monotonic_ns", self.monotonic_ns)
        raw_stack: object = self.stack
        if not isinstance(raw_stack, tuple):
            if not isinstance(raw_stack, list):
                raise SchemaValidationError("stack must be iterable")
            object.__setattr__(self, "stack", tuple(raw_stack))
        if len(self.stack) > MAX_STACK_FRAMES:
            raise SchemaValidationError(f"event stack has more than {MAX_STACK_FRAMES} frames")
        if not all(isinstance(item, StackFrame) for item in self.stack):
            raise SchemaValidationError("stack entries must be StackFrame instances")
        _optional_string("error_type", self.error_type, maximum_length=MAX_ERROR_TYPE_LENGTH)
        _optional_string(
            "error_message",
            self.error_message,
            maximum_length=MAX_ERROR_MESSAGE_LENGTH,
            allow_empty=True,
        )
        if self.phase is EventPhase.ERROR:
            if self.error_type is None or self.error_message is None:
                raise SchemaValidationError(
                    "error events require both error_type and error_message"
                )
        elif self.error_type is not None or self.error_message is not None:
            raise SchemaValidationError("only error events may contain error_type or error_message")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "rank": self.rank,
            "local_rank": self.local_rank,
            "world_size": self.world_size,
            "pid": self.pid,
            "hostname": self.hostname,
            "sequence": self.sequence,
            "process_group": self.process_group,
            "phase": self.phase.value,
            "operation": self.operation,
            "async_op": self.async_op,
            "tensor_metadata": [item.to_dict() for item in self.tensor_metadata],
            "reduce_op": self.reduce_op,
            "source_rank": self.source_rank,
            "monotonic_ns": self.monotonic_ns,
            "stack": [item.to_dict() for item in self.stack],
            "error_type": self.error_type,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> CollectiveEvent:
        data = _expect_mapping("collective event", value)
        if "schema_version" not in data:
            raise SchemaValidationError(
                "collective event is missing required field(s): schema_version"
            )
        # Check the version before same-version field validation. A future
        # schema will naturally add fields, but callers still need the clear
        # upgrade diagnostic rather than an incidental "unknown field" error.
        schema_version = validate_schema_version(data["schema_version"])
        required = frozenset(
            {
                "schema_version",
                "session_id",
                "rank",
                "local_rank",
                "world_size",
                "pid",
                "hostname",
                "sequence",
                "process_group",
                "phase",
                "operation",
                "monotonic_ns",
            }
        )
        optional = frozenset(
            {
                "async_op",
                "tensor_metadata",
                "reduce_op",
                "source_rank",
                "stack",
                "error_type",
                "error_message",
            }
        )
        _check_keys(data, model="collective event", required=required, optional=optional)
        raw_phase = data["phase"]
        if not isinstance(raw_phase, str):
            raise SchemaValidationError("phase must be a string")
        try:
            phase = EventPhase(raw_phase)
        except ValueError as error:
            raise SchemaValidationError(
                f"phase must be one of: {', '.join(item.value for item in EventPhase)}"
            ) from error
        raw_tensors = _expect_sequence("tensor_metadata", data.get("tensor_metadata", []))
        if len(raw_tensors) > MAX_TENSORS_PER_EVENT:
            raise SchemaValidationError(
                f"event has more than {MAX_TENSORS_PER_EVENT} tensor metadata entries"
            )
        tensors = tuple(
            TensorMetadata.from_dict(_expect_mapping("tensor metadata", item))
            for item in raw_tensors
        )
        raw_stack = _expect_sequence("stack", data.get("stack", []))
        if len(raw_stack) > MAX_STACK_FRAMES:
            raise SchemaValidationError(f"event stack has more than {MAX_STACK_FRAMES} frames")
        stack = tuple(
            StackFrame.from_dict(_expect_mapping("stack frame", item)) for item in raw_stack
        )
        raw_source = data.get("source_rank")
        source_rank = None if raw_source is None else _require_int("source_rank", raw_source)
        return cls(
            schema_version=schema_version,
            session_id=_require_string(
                "session_id",
                data["session_id"],
                maximum_length=MAX_SESSION_ID_LENGTH,
            ),
            rank=_require_int("rank", data["rank"]),
            local_rank=_require_int("local_rank", data["local_rank"]),
            world_size=_require_int("world_size", data["world_size"], minimum=MIN_WORLD_SIZE),
            pid=_require_int("pid", data["pid"], minimum=1),
            hostname=_require_string(
                "hostname", data["hostname"], maximum_length=MAX_HOSTNAME_LENGTH
            ),
            sequence=_require_int("sequence", data["sequence"]),
            process_group=_require_string(
                "process_group",
                data["process_group"],
                maximum_length=MAX_PROCESS_GROUP_LENGTH,
            ),
            phase=phase,
            operation=_require_string(
                "operation", data["operation"], maximum_length=MAX_OPERATION_LENGTH
            ),
            async_op=_require_bool("async_op", data.get("async_op", False)),
            tensor_metadata=tensors,
            reduce_op=_optional_string("reduce_op", data.get("reduce_op"), maximum_length=128),
            source_rank=source_rank,
            monotonic_ns=_require_int("monotonic_ns", data["monotonic_ns"]),
            stack=stack,
            error_type=_optional_string(
                "error_type",
                data.get("error_type"),
                maximum_length=MAX_ERROR_TYPE_LENGTH,
            ),
            error_message=_optional_string(
                "error_message",
                data.get("error_message"),
                maximum_length=MAX_ERROR_MESSAGE_LENGTH,
                allow_empty=True,
            ),
        )


@dataclass(frozen=True, slots=True)
class ParsedIncident:
    """A validated incident directory with bounded, parsed rank streams."""

    path: Path
    incident_id: str
    events_by_rank: Mapping[int, tuple[CollectiveEvent, ...]]
    manifest: Mapping[str, Any]
    command: Mapping[str, Any]
    environment: Mapping[str, Any]
    status: Mapping[str, Any]
    truncated_rank_files: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        resolved_path = Path(self.path).resolve()
        object.__setattr__(self, "path", resolved_path)
        _require_string("incident_id", self.incident_id, maximum_length=MAX_SESSION_ID_LENGTH)
        normalized_events: dict[int, tuple[CollectiveEvent, ...]] = {}
        for raw_rank, raw_events in self.events_by_rank.items():
            rank = _require_int("incident rank", raw_rank)
            events = tuple(raw_events)
            if any(event.rank != rank for event in events):
                raise SchemaValidationError(
                    f"rank file {rank} contains an event for a different rank"
                )
            normalized_events[rank] = events
        object.__setattr__(
            self,
            "events_by_rank",
            MappingProxyType(dict(sorted(normalized_events.items()))),
        )
        for field_name in ("manifest", "command", "environment", "status"):
            value = getattr(self, field_name)
            if not isinstance(value, Mapping):
                raise SchemaValidationError(f"{field_name} must be a mapping")
            object.__setattr__(self, field_name, MappingProxyType(dict(value)))
        truncated = tuple(sorted(set(self.truncated_rank_files)))
        if any(rank not in normalized_events for rank in truncated):
            raise SchemaValidationError("truncated_rank_files must refer to an observed rank file")
        object.__setattr__(self, "truncated_rank_files", truncated)

    @property
    def world_size(self) -> int | None:
        for events in self.events_by_rank.values():
            if events:
                return events[0].world_size
        value = self.manifest.get("world_size")
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    @property
    def event_count(self) -> int:
        return sum(len(events) for events in self.events_by_rank.values())


__all__ = [
    "CollectiveEvent",
    "EventPhase",
    "ParsedIncident",
    "StackFrame",
    "TensorMetadata",
]
