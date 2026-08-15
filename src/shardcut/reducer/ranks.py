"""Rank equivalence discovery and representative-program construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from shardcut.ir.models import CollectiveOperation, DistributedProgram, RankProgram
from shardcut.util.hashing import canonical_json


def _enum_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value


def operation_signature(operation: CollectiveOperation) -> str:
    """Return a rank-independent signature for an operation.

    Absolute sequence numbers are intentionally omitted: rank equivalence is
    about ordered behavior, while traces can retain non-zero sequence numbers
    after an earlier normalization pass.
    """

    return canonical_json(
        {
            "kind": _enum_value(operation.kind),
            "tensor_specs": operation.tensor_specs,
            "reduce_op": operation.reduce_op,
            "source_rank": operation.source_rank,
            "async_op": operation.async_op,
        }
    )


def rank_signature(rank_program: RankProgram) -> tuple[str, ...]:
    return tuple(operation_signature(op) for op in rank_program.operations)


@dataclass(frozen=True, slots=True)
class RankEquivalence:
    """Equivalence classes ordered by their first original rank."""

    classes: tuple[tuple[int, ...], ...]

    @property
    def representatives(self) -> tuple[int, ...]:
        return tuple(rank_class[0] for rank_class in self.classes)


@dataclass(frozen=True, slots=True)
class RankReductionCandidate:
    program: DistributedProgram
    equivalence: RankEquivalence
    representatives: tuple[int, ...]
    old_to_new: Mapping[int, int]


def find_rank_equivalence(program: DistributedProgram) -> RankEquivalence:
    """Group ranks with identical ordered normalized collective behavior."""

    grouped: dict[tuple[str, ...], list[int]] = {}
    for rank, rank_program in sorted(program.ranks.items()):
        grouped.setdefault(rank_signature(rank_program), []).append(rank)
    classes = tuple(tuple(ranks) for ranks in sorted(grouped.values(), key=lambda ranks: ranks[0]))
    return RankEquivalence(classes=classes)


def _representatives_for(
    equivalence: RankEquivalence,
) -> tuple[int, ...]:
    if len(equivalence.classes) >= 2:
        return equivalence.representatives
    only_class = equivalence.classes[0] if equivalence.classes else ()
    # torch.distributed structural behavior is not meaningful at world size one.
    return only_class[:2]


def _rank_mapping(
    equivalence: RankEquivalence,
    representatives: tuple[int, ...],
) -> dict[int, int]:
    mapping: dict[int, int] = {}
    if len(equivalence.classes) == 1 and len(representatives) == 2:
        mapping[representatives[0]] = 0
        mapping[representatives[1]] = 1
        for old_rank in equivalence.classes[0]:
            mapping.setdefault(old_rank, 0)
        return mapping
    for new_rank, rank_class in enumerate(equivalence.classes):
        for old_rank in rank_class:
            mapping[old_rank] = new_rank
    return mapping


def _remap_operation(
    operation: CollectiveOperation,
    old_to_new: Mapping[int, int],
) -> CollectiveOperation:
    source_rank = operation.source_rank
    if source_rank is not None:
        source_rank = old_to_new.get(source_rank, source_rank)
    return replace(operation, source_rank=source_rank)


def build_rank_reduction_candidate(
    program: DistributedProgram,
    equivalence: RankEquivalence | None = None,
) -> RankReductionCandidate | None:
    """Keep the minimum representatives and remap all rank-valued metadata.

    This is only a candidate construction. The engine must execute it before it
    can replace the current program.
    """

    equivalence = equivalence or find_rank_equivalence(program)
    representatives = _representatives_for(equivalence)
    if len(representatives) < 2 or len(representatives) >= program.world_size:
        return None
    old_to_new = _rank_mapping(equivalence, representatives)
    new_ranks: dict[int, RankProgram] = {}
    for new_rank, old_rank in enumerate(representatives):
        old_program = program.ranks[old_rank]
        operations = tuple(
            _remap_operation(operation, old_to_new) for operation in old_program.operations
        )
        new_ranks[new_rank] = replace(
            old_program,
            original_rank=new_rank,
            operations=operations,
        )
    candidate = replace(
        program,
        world_size=len(new_ranks),
        ranks=new_ranks,
    )
    return RankReductionCandidate(
        program=candidate,
        equivalence=equivalence,
        representatives=representatives,
        old_to_new=old_to_new,
    )
