from __future__ import annotations

from shardcut.incident.models import CollectiveEvent, EventPhase, TensorMetadata
from shardcut.incident.schema import SCHEMA_VERSION
from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.predicates.derive import derive_failure_predicate
from shardcut.predicates.models import FailureCategory


def _op(
    sequence: int, kind: CollectiveKind, *, shape: tuple[int, ...] = (8,)
) -> CollectiveOperation:
    tensors = () if kind is CollectiveKind.BARRIER else (TensorSpec(shape, "torch.float32", "cpu"),)
    return CollectiveOperation(
        sequence,
        kind,
        tensors,
        reduce_op="SUM" if kind is CollectiveKind.ALL_REDUCE else None,
        source_rank=0 if kind is CollectiveKind.BROADCAST else None,
    )


def test_derives_missing_collective_at_first_short_rank_position() -> None:
    program = DistributedProgram(
        2,
        {
            0: RankProgram(
                0,
                (
                    _op(0, CollectiveKind.BARRIER),
                    _op(1, CollectiveKind.ALL_REDUCE),
                ),
            ),
            1: RankProgram(1, (_op(0, CollectiveKind.BARRIER),)),
        },
    )
    predicate = derive_failure_predicate(program)
    assert predicate is not None
    assert predicate.category is FailureCategory.MISSING_COLLECTIVE
    assert predicate.sequence == 1
    assert set(predicate.observed_operations) == {"all_reduce", "<missing>"}


def test_derives_collective_order_mismatch() -> None:
    program = DistributedProgram(
        2,
        {
            0: RankProgram(
                0,
                (
                    _op(0, CollectiveKind.ALL_REDUCE),
                    _op(1, CollectiveKind.BROADCAST),
                ),
            ),
            1: RankProgram(
                1,
                (
                    _op(0, CollectiveKind.BROADCAST),
                    _op(1, CollectiveKind.ALL_REDUCE),
                ),
            ),
        },
    )
    predicate = derive_failure_predicate(program)
    assert predicate is not None
    assert predicate.category is FailureCategory.COLLECTIVE_KIND_MISMATCH
    assert set(predicate.observed_operations) == {"all_reduce", "broadcast"}


def test_derives_metadata_fields_and_values() -> None:
    program = DistributedProgram(
        2,
        {
            0: RankProgram(0, (_op(0, CollectiveKind.ALL_REDUCE, shape=(8,)),)),
            1: RankProgram(1, (_op(0, CollectiveKind.ALL_REDUCE, shape=(4,)),)),
        },
    )
    predicate = derive_failure_predicate(program)
    assert predicate is not None
    assert predicate.category is FailureCategory.COLLECTIVE_METADATA_MISMATCH
    assert predicate.metadata_differences == ("shape",)
    assert len(predicate.details["shape"]) == 2


def _error_event(rank: int, message: str) -> CollectiveEvent:
    return CollectiveEvent(
        SCHEMA_VERSION,
        "session-1",
        rank,
        rank,
        2,
        100 + rank,
        "host",
        0,
        "default",
        EventPhase.ERROR,
        "all_reduce",
        False,
        (TensorMetadata((1,), "torch.float32", "cpu", None, 1, False),),
        "SUM",
        None,
        1000 + rank,
        (),
        "DistBackendError",
        message,
    )


def test_derives_matching_recorded_distributed_exception() -> None:
    operation = _op(0, CollectiveKind.ALL_REDUCE, shape=(1,))
    program = DistributedProgram(
        2,
        {0: RankProgram(0, (operation,)), 1: RankProgram(1, (operation,))},
    )
    events = {
        0: (_error_event(0, "[rank 0]: pid 123 failed at localhost:29400"),),
        1: (_error_event(1, "[rank 1]: pid 987 failed at localhost:19300"),),
    }

    predicate = derive_failure_predicate(program, events)

    assert predicate is not None
    assert predicate.category is FailureCategory.DISTRIBUTED_EXCEPTION
    assert predicate.normalized_error is not None
    assert "<pid>" in predicate.normalized_error.message
    assert "<port>" in predicate.normalized_error.message
