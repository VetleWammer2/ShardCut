"""Rank-stream comparison and concise incident diagnosis."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from shardcut.incident.models import CollectiveEvent, ParsedIncident
from shardcut.incident.schema import SCHEMA_VERSION
from shardcut.ir.models import DistributedProgram, RankProgram
from shardcut.ir.normalize import (
    NormalizationError,
    incident_to_program,
    longest_consistent_prefix,
    operation_contract_signature,
    rank_behavior_signature,
)
from shardcut.predicates.derive import derive_failure_predicate
from shardcut.predicates.models import FailureCategory, FailurePredicate


@dataclass(frozen=True, slots=True)
class RankClass:
    label: str
    ranks: tuple[int, ...]
    operation_kinds: tuple[str, ...]
    frontier_operation: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "ranks": list(self.ranks),
            "operation_kinds": list(self.operation_kinds),
            "frontier_operation": self.frontier_operation,
        }


@dataclass(frozen=True, slots=True)
class IncidentDiagnosis:
    schema_version: int
    incident_id: str | None
    world_size: int | None
    ranks_observed: tuple[int, ...]
    raw_event_count: int
    collective_count: int
    consistent_prefix_length: int
    first_inconsistent_sequence: int | None
    rank_classes: tuple[RankClass, ...]
    predicate: FailurePredicate | None
    reducible: bool
    unsupported_reason: str | None

    @property
    def failure_category(self) -> FailureCategory | None:
        return None if self.predicate is None else self.predicate.category

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "incident_id": self.incident_id,
            "world_size": self.world_size,
            "ranks_observed": list(self.ranks_observed),
            "raw_event_count": self.raw_event_count,
            "collective_count": self.collective_count,
            "consistent_prefix_length": self.consistent_prefix_length,
            "first_inconsistent_sequence": self.first_inconsistent_sequence,
            "failure_category": (None if self.predicate is None else self.predicate.category.value),
            "predicate": (None if self.predicate is None else self.predicate.to_dict()),
            "rank_classes": [rank_class.to_dict() for rank_class in self.rank_classes],
            "reducible": self.reducible,
            "unsupported_reason": self.unsupported_reason,
        }


def _grouped_rank_programs(
    program: DistributedProgram,
) -> tuple[tuple[int, ...], ...]:
    grouped: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for rank, rank_program in sorted(program.ranks.items()):
        grouped[rank_behavior_signature(rank_program)].append(rank)
    return tuple(
        tuple(ranks) for ranks in sorted(grouped.values(), key=lambda item: (-len(item), min(item)))
    )


def rank_equivalence_classes(
    program: DistributedProgram,
    *,
    frontier_position: int | None = None,
) -> tuple[RankClass, ...]:
    """Group ranks with identical normalized ordered behavior."""

    if frontier_position is None:
        frontier_position = longest_consistent_prefix(program)
    groups = _grouped_rank_programs(program)
    classes: list[RankClass] = []
    for index, ranks in enumerate(groups):
        if index == 0:
            label = "normal"
        elif len(groups) == 2:
            label = "divergent"
        else:
            label = f"divergent-{index}"
        representative: RankProgram = program.ranks[ranks[0]]
        frontier_operation = (
            representative.operations[frontier_position].kind.value
            if frontier_position < len(representative.operations)
            else None
        )
        classes.append(
            RankClass(
                label=label,
                ranks=ranks,
                operation_kinds=tuple(
                    operation.kind.value for operation in representative.operations
                ),
                frontier_operation=frontier_operation,
            )
        )
    return tuple(classes)


def find_first_inconsistent_frontier(
    program: DistributedProgram,
) -> tuple[int, int | None]:
    """Return ``(stream position, original sequence)`` for the first mismatch."""

    position = longest_consistent_prefix(program)
    operations = [
        rank_program.operations[position]
        for rank_program in program.ranks.values()
        if position < len(rank_program.operations)
    ]
    if not operations:
        return position, None
    if len(operations) == len(program.ranks):
        signatures = {operation_contract_signature(operation) for operation in operations}
        if len(signatures) == 1:
            return position, None
    return position, min(operation.sequence for operation in operations)


def _unsupported_reason(
    program: DistributedProgram, predicate: FailurePredicate | None
) -> str | None:
    if not program.is_complete:
        missing = sorted(set(range(program.world_size)).difference(program.ranks))
        return f"rank trace missing for execution rank(s) {missing}"
    if program.world_size < 2:
        return "distributed reproduction requires at least two ranks"
    if predicate is None:
        return "no supported structural distributed failure was found"
    frontier = longest_consistent_prefix(program)
    if any(
        operation.async_op
        for rank in program.ranks.values()
        for operation in rank.operations[frontier : frontier + 1]
    ):
        return (
            "the inconsistent frontier uses async_op=True; v0.1 records the "
            "invocation but cannot observe Work completion without changing behavior"
        )
    return None


def diagnose_program(
    program: DistributedProgram,
    *,
    events_by_rank: Mapping[int, Sequence[CollectiveEvent]] | None = None,
    incident_id: str | None = None,
    raw_event_count: int | None = None,
) -> IncidentDiagnosis:
    position, sequence = find_first_inconsistent_frontier(program)
    predicate = derive_failure_predicate(program, events_by_rank)
    if predicate is not None:
        sequence = predicate.sequence
    reason = _unsupported_reason(program, predicate)
    return IncidentDiagnosis(
        schema_version=SCHEMA_VERSION,
        incident_id=incident_id,
        world_size=program.world_size,
        ranks_observed=tuple(sorted(program.ranks)),
        raw_event_count=(
            sum(len(events) for events in events_by_rank.values())
            if raw_event_count is None and events_by_rank is not None
            else (raw_event_count or 0)
        ),
        collective_count=program.operation_count,
        consistent_prefix_length=position,
        first_inconsistent_sequence=sequence,
        rank_classes=rank_equivalence_classes(program, frontier_position=position),
        predicate=predicate,
        reducible=reason is None,
        unsupported_reason=reason,
    )


def _failed_normalization_diagnosis(
    incident: ParsedIncident, error: NormalizationError
) -> IncidentDiagnosis:
    return IncidentDiagnosis(
        schema_version=SCHEMA_VERSION,
        incident_id=incident.incident_id,
        world_size=incident.world_size,
        ranks_observed=tuple(sorted(incident.events_by_rank)),
        raw_event_count=incident.event_count,
        collective_count=0,
        consistent_prefix_length=0,
        first_inconsistent_sequence=None,
        rank_classes=(),
        predicate=None,
        reducible=False,
        unsupported_reason=str(error),
    )


def diagnose_incident(incident: ParsedIncident) -> IncidentDiagnosis:
    try:
        program = incident_to_program(incident)
    except NormalizationError as error:
        return _failed_normalization_diagnosis(incident, error)
    return diagnose_program(
        program,
        events_by_rank=incident.events_by_rank,
        incident_id=incident.incident_id,
        raw_event_count=incident.event_count,
    )


__all__ = [
    "IncidentDiagnosis",
    "RankClass",
    "diagnose_incident",
    "diagnose_program",
    "find_first_inconsistent_frontier",
    "rank_equivalence_classes",
]
