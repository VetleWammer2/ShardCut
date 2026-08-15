"""Delta-debugging reduction over collective sequence positions."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from shardcut.ir.models import DistributedProgram

CandidateTest = Callable[[DistributedProgram], bool]


def sequence_ids(program: DistributedProgram) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                operation.sequence
                for rank_program in program.ranks.values()
                for operation in rank_program.operations
            }
        )
    )


def operation_count(program: DistributedProgram) -> int:
    return sum(len(rank.operations) for rank in program.ranks.values())


def remove_sequences(
    program: DistributedProgram,
    removed: Iterable[int],
) -> DistributedProgram:
    """Remove positions from every rank and compact surviving sequence IDs."""

    removed_set = frozenset(removed)
    survivors = tuple(seq for seq in sequence_ids(program) if seq not in removed_set)
    sequence_map = {old: new for new, old in enumerate(survivors)}
    ranks = {}
    for rank, rank_program in program.ranks.items():
        operations = tuple(
            replace(operation, sequence=sequence_map[operation.sequence])
            for operation in rank_program.operations
            if operation.sequence not in removed_set
        )
        ranks[rank] = replace(rank_program, operations=operations)
    return replace(program, ranks=ranks)


def _chunks(items: tuple[int, ...], count: int) -> tuple[tuple[int, ...], ...]:
    """Split ordered items into at most ``count`` non-empty contiguous chunks."""

    count = max(1, min(count, len(items)))
    quotient, remainder = divmod(len(items), count)
    result: list[tuple[int, ...]] = []
    start = 0
    for index in range(count):
        width = quotient + (1 if index < remainder else 0)
        result.append(items[start : start + width])
        start += width
    return tuple(result)


@dataclass(frozen=True, slots=True)
class SequenceReductionResult:
    program: DistributedProgram
    candidates_tested: int
    candidates_accepted: int


def reduce_sequences(
    program: DistributedProgram,
    accepts: CandidateTest,
    *,
    should_stop: Callable[[], bool] | None = None,
) -> SequenceReductionResult:
    """Run deterministic ddmin by deleting contiguous chunks.

    Granularity grows until individual positions are tested. After every
    accepted deletion the partitioning restarts on the smaller program. This
    includes prefix and suffix removal without making either a static shortcut.
    """

    current = program
    identifiers = sequence_ids(current)
    granularity = 2
    tested = 0
    accepted = 0
    while identifiers:
        if should_stop is not None and should_stop():
            break
        changed = False
        for chunk in _chunks(identifiers, granularity):
            if should_stop is not None and should_stop():
                break
            candidate = remove_sequences(current, chunk)
            tested += 1
            if accepts(candidate):
                current = candidate
                identifiers = sequence_ids(current)
                accepted += 1
                granularity = max(2, granularity - 1)
                changed = True
                break
        if changed:
            continue
        if granularity >= len(identifiers):
            break
        granularity = min(len(identifiers), granularity * 2)
    return SequenceReductionResult(
        program=current,
        candidates_tested=tested,
        candidates_accepted=accepted,
    )
