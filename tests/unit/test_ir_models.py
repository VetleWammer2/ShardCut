from __future__ import annotations

from dataclasses import replace

import pytest

from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    IRValidationError,
    RankProgram,
    TensorSpec,
)


def _program() -> DistributedProgram:
    tensor = TensorSpec((8,), "torch.float32", "cpu")
    operation = CollectiveOperation(
        sequence=3,
        kind=CollectiveKind.ALL_REDUCE,
        tensor_specs=(tensor,),
        reduce_op="SUM",
    )
    return DistributedProgram(
        world_size=2,
        ranks={
            0: RankProgram(0, (operation,)),
            1: RankProgram(1, (operation,)),
        },
    )


def test_program_round_trip_is_deterministic() -> None:
    program = _program()
    encoded = program.to_dict()
    assert DistributedProgram.from_dict(encoded) == program
    assert list(encoded["ranks"]) == ["0", "1"]  # type: ignore[arg-type]


def test_tensor_numel_is_derived_from_shape() -> None:
    assert TensorSpec((2, 3, 4), "torch.float16", "cuda", 0).numel == 24
    assert TensorSpec((), "torch.float16", "cpu").numel == 1


def test_rank_operations_must_have_strictly_increasing_sequences() -> None:
    operation = CollectiveOperation(1, CollectiveKind.BARRIER)
    with pytest.raises(IRValidationError, match="strictly increasing"):
        RankProgram(0, (operation, operation))


def test_program_allows_partial_incident_but_can_require_complete() -> None:
    partial = replace(_program(), ranks={0: _program().ranks[0]})
    assert not partial.is_complete
    with pytest.raises(IRValidationError, match="missing execution rank"):
        partial.require_complete()


def test_program_validates_source_rank_against_world_size() -> None:
    operation = CollectiveOperation(0, CollectiveKind.BROADCAST, source_rank=2)
    with pytest.raises(IRValidationError, match="source_rank"):
        DistributedProgram(2, {0: RankProgram(0, (operation,))})


def test_collective_kind_rejects_unsupported_operation() -> None:
    with pytest.raises(IRValidationError, match="unsupported collective"):
        CollectiveOperation(0, "gather")  # type: ignore[arg-type]
