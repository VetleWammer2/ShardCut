from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from shardcut.incident.models import (
    CollectiveEvent,
    EventPhase,
    StackFrame,
    TensorMetadata,
)
from shardcut.incident.schema import SCHEMA_VERSION, SchemaValidationError


def _event() -> CollectiveEvent:
    return CollectiveEvent(
        schema_version=SCHEMA_VERSION,
        session_id="session-1",
        rank=0,
        local_rank=0,
        world_size=2,
        pid=123,
        hostname="host",
        sequence=0,
        process_group="default",
        phase=EventPhase.BEGIN,
        operation="all_reduce",
        async_op=False,
        tensor_metadata=(
            TensorMetadata(
                shape=(4, 2),
                dtype="torch.float32",
                device_type="cpu",
                device_index=None,
                numel=8,
                requires_grad=False,
            ),
        ),
        reduce_op="SUM",
        source_rank=None,
        monotonic_ns=100,
        stack=(StackFrame("train.py", 8, "step"),),
    )


def test_collective_event_round_trips_json_compatible_dictionary() -> None:
    event = _event()

    encoded = event.to_dict()
    decoded = CollectiveEvent.from_dict(encoded)

    assert decoded == event
    assert encoded["phase"] == "begin"
    assert encoded["tensor_metadata"][0]["shape"] == [4, 2]  # type: ignore[index]


def test_incident_models_are_frozen() -> None:
    event = _event()
    with pytest.raises(FrozenInstanceError):
        event.sequence = 3  # type: ignore[misc]


@pytest.mark.parametrize(
    ("shape", "numel"),
    [((2, 3), 5), ((0, 100), 1), ((), 0)],
)
def test_tensor_metadata_rejects_inconsistent_numel(shape: tuple[int, ...], numel: int) -> None:
    with pytest.raises(SchemaValidationError, match="numel"):
        TensorMetadata(shape, "torch.float32", "cpu", None, numel, False)


def test_event_rejects_rank_outside_world() -> None:
    data = _event().to_dict()
    data["rank"] = 2
    with pytest.raises(SchemaValidationError, match="smaller than world_size"):
        CollectiveEvent.from_dict(data)


def test_stack_frame_rejects_absolute_or_parent_paths() -> None:
    with pytest.raises(SchemaValidationError, match="absolute"):
        StackFrame("/home/user/train.py", 1, "main")
    with pytest.raises(SchemaValidationError, match="parent traversal"):
        StackFrame("project/../secret.py", 1, "main")


def test_error_fields_are_required_only_for_error_phase() -> None:
    data = _event().to_dict()
    data["phase"] = "error"
    with pytest.raises(SchemaValidationError, match="require both"):
        CollectiveEvent.from_dict(data)

    data["error_type"] = "RuntimeError"
    data["error_message"] = "connection closed"
    event = CollectiveEvent.from_dict(data)
    assert event.phase is EventPhase.ERROR


def test_event_rejects_unknown_same_version_fields() -> None:
    data = _event().to_dict()
    data["payload"] = "tensor contents must not enter the schema"
    with pytest.raises(SchemaValidationError, match="unknown field"):
        CollectiveEvent.from_dict(data)
