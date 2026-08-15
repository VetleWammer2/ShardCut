from __future__ import annotations

from shardcut.incident.models import CollectiveEvent, EventPhase, TensorMetadata
from shardcut.incident.schema import SCHEMA_VERSION
from shardcut.ir.normalize import (
    events_to_program,
    longest_consistent_prefix,
    normalize_rank_events,
)


def _event(
    rank: int,
    sequence: int,
    operation: str,
    *,
    phase: EventPhase = EventPhase.BEGIN,
    shape: tuple[int, ...] = (4,),
    monotonic_ns: int = 1,
) -> CollectiveEvent:
    tensors = (
        ()
        if operation == "barrier"
        else (TensorMetadata(shape, "torch.float32", "cpu", None, shape[0], False),)
    )
    return CollectiveEvent(
        SCHEMA_VERSION,
        "session-1",
        rank,
        rank,
        2,
        100 + rank,
        "host",
        sequence,
        "default",
        phase,
        operation,
        False,
        tensors,
        "SUM" if operation == "all_reduce" else None,
        None,
        monotonic_ns,
        (),
    )


def test_normalize_collapses_begin_and_return_to_one_operation() -> None:
    rank = normalize_rank_events(
        0,
        (
            _event(0, 0, "all_reduce"),
            _event(0, 0, "all_reduce", phase=EventPhase.RETURN, monotonic_ns=2),
        ),
    )
    assert len(rank.operations) == 1
    assert rank.operations[0].kind.value == "all_reduce"


def test_normalize_recovers_terminal_event_when_begin_was_lost() -> None:
    rank = normalize_rank_events(0, (_event(0, 0, "barrier", phase=EventPhase.RETURN),))
    assert rank.operations[0].kind.value == "barrier"


def test_longest_consistent_prefix_includes_metadata() -> None:
    program = events_to_program(
        {
            0: (_event(0, 0, "all_reduce"), _event(0, 1, "all_reduce")),
            1: (
                _event(1, 0, "all_reduce"),
                _event(1, 1, "all_reduce", shape=(2,)),
            ),
        }
    )
    assert longest_consistent_prefix(program) == 1


def test_aliases_normalize_to_public_collective_names() -> None:
    program = events_to_program(
        {
            0: (_event(0, 0, "_all_gather_base"),),
            1: (_event(1, 0, "all_gather_into_tensor"),),
        }
    )
    assert longest_consistent_prefix(program) == 1
