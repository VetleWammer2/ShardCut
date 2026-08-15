from __future__ import annotations

from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.reducer.ranks import (
    build_rank_reduction_candidate,
    find_rank_equivalence,
)
from shardcut.reducer.sequence import reduce_sequences
from shardcut.reducer.tensors import reduce_tensors


def _spec(shape: tuple[int, ...] = (32,), dtype: str = "float32") -> TensorSpec:
    return TensorSpec(shape=shape, dtype=dtype, device_type="cpu")


def _op(
    sequence: int,
    kind: CollectiveKind,
    *,
    shape: tuple[int, ...] = (32,),
    source_rank: int | None = None,
) -> CollectiveOperation:
    specs = () if kind is CollectiveKind.BARRIER else (_spec(shape),)
    return CollectiveOperation(
        sequence=sequence,
        kind=kind,
        tensor_specs=specs,
        reduce_op="SUM" if kind is CollectiveKind.ALL_REDUCE else None,
        source_rank=source_rank,
    )


def test_rank_equivalence_keeps_one_rank_per_behavior_class() -> None:
    normal = (
        _op(0, CollectiveKind.ALL_REDUCE),
        _op(1, CollectiveKind.BARRIER),
    )
    divergent = (
        _op(0, CollectiveKind.ALL_REDUCE),
        _op(1, CollectiveKind.BROADCAST, source_rank=0),
    )
    program = DistributedProgram(
        world_size=4,
        ranks={
            0: RankProgram(0, normal),
            1: RankProgram(1, normal),
            2: RankProgram(2, normal),
            3: RankProgram(3, divergent),
        },
    )

    equivalence = find_rank_equivalence(program)
    candidate = build_rank_reduction_candidate(program, equivalence)

    assert equivalence.classes == ((0, 1, 2), (3,))
    assert candidate is not None
    assert candidate.program.world_size == 2
    assert set(candidate.program.ranks) == {0, 1}
    assert candidate.program.ranks[1].operations[1].source_rank == 0


def test_rank_reduction_remaps_a_removed_broadcast_source() -> None:
    operation = _op(0, CollectiveKind.BROADCAST, source_rank=3)
    program = DistributedProgram(
        world_size=4,
        ranks={rank: RankProgram(rank, (operation,)) for rank in range(4)},
    )

    candidate = build_rank_reduction_candidate(program)

    assert candidate is not None
    assert candidate.program.world_size == 2
    assert all(rank.operations[0].source_rank == 0 for rank in candidate.program.ranks.values())


def test_sequence_ddmin_executes_candidates_and_removes_consistent_prefix() -> None:
    program = DistributedProgram(
        world_size=2,
        ranks={
            0: RankProgram(
                0,
                (
                    _op(0, CollectiveKind.BARRIER),
                    _op(1, CollectiveKind.ALL_REDUCE),
                ),
            ),
            1: RankProgram(
                1,
                (
                    _op(0, CollectiveKind.BARRIER),
                    _op(1, CollectiveKind.BROADCAST, source_rank=0),
                ),
            ),
        },
    )
    executed: list[DistributedProgram] = []

    def preserves_kind_mismatch(candidate: DistributedProgram) -> bool:
        executed.append(candidate)
        rank_zero = candidate.ranks[0].operations
        rank_one = candidate.ranks[1].operations
        return bool(rank_zero and rank_one and rank_zero[0].kind != rank_one[0].kind)

    result = reduce_sequences(program, preserves_kind_mismatch)

    assert executed
    assert result.candidates_accepted == 1
    assert result.program.operation_count == 2
    assert result.program.ranks[0].operations[0].sequence == 0
    assert result.program.ranks[0].operations[0].kind is CollectiveKind.ALL_REDUCE


def test_tensor_reduction_preserves_a_shape_mismatch_via_execution() -> None:
    program = DistributedProgram(
        world_size=2,
        ranks={
            0: RankProgram(0, (_op(0, CollectiveKind.ALL_REDUCE, shape=(64,)),)),
            1: RankProgram(1, (_op(0, CollectiveKind.ALL_REDUCE, shape=(32,)),)),
        },
    )
    executed: list[DistributedProgram] = []

    def preserves_shape_mismatch(candidate: DistributedProgram) -> bool:
        executed.append(candidate)
        left = candidate.ranks[0].operations[0].tensor_specs[0].shape
        right = candidate.ranks[1].operations[0].tensor_specs[0].shape
        return left != right

    result = reduce_tensors(program, preserves_shape_mismatch)
    shapes = {rank.operations[0].tensor_specs[0].shape for rank in result.program.ranks.values()}

    assert executed
    assert result.candidates_accepted >= 2
    assert len(shapes) == 2
    assert result.program.tensor_size_estimate == 2
