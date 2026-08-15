"""Convert versioned trace events into the storage-independent IR."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

from shardcut.incident.models import CollectiveEvent, EventPhase, ParsedIncident
from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)


class NormalizationError(ValueError):
    """Raised when otherwise valid events cannot form a symbolic program."""


_OPERATION_ALIASES = {
    "all_reduce": "all_reduce",
    "allreduce": "all_reduce",
    "broadcast": "broadcast",
    "barrier": "barrier",
    "all_gather_into_tensor": "all_gather_into_tensor",
    "_all_gather_base": "all_gather_into_tensor",
    "reduce_scatter_tensor": "reduce_scatter_tensor",
    "_reduce_scatter_base": "reduce_scatter_tensor",
}


def canonical_operation_name(operation: str) -> str:
    try:
        return _OPERATION_ALIASES[operation]
    except KeyError as error:
        raise NormalizationError(
            f"collective operation {operation!r} is not supported by ShardCut v0.1"
        ) from error


def _event_contract(event: CollectiveEvent) -> tuple[object, ...]:
    return (
        canonical_operation_name(event.operation),
        event.async_op,
        tuple(
            (
                tensor.shape,
                tensor.dtype,
                tensor.device_type,
                tensor.device_index,
                tensor.requires_grad,
            )
            for tensor in event.tensor_metadata
        ),
        event.reduce_op,
        event.source_rank,
    )


def event_to_operation(event: CollectiveEvent) -> CollectiveOperation:
    if event.process_group != "default":
        raise NormalizationError(
            f"process group {event.process_group!r} is outside the v0.1 default-group scope"
        )
    return CollectiveOperation(
        sequence=event.sequence,
        kind=CollectiveKind(canonical_operation_name(event.operation)),
        tensor_specs=tuple(
            TensorSpec(
                shape=tensor.shape,
                dtype=tensor.dtype,
                device_type=tensor.device_type,
                device_index=tensor.device_index,
                requires_grad=tensor.requires_grad,
            )
            for tensor in event.tensor_metadata
        ),
        reduce_op=event.reduce_op,
        source_rank=event.source_rank,
        async_op=event.async_op,
    )


def normalize_rank_events(rank: int, events: Iterable[CollectiveEvent]) -> RankProgram:
    """Collapse begin/terminal event pairs into one operation per sequence."""

    grouped: dict[int, list[CollectiveEvent]] = defaultdict(list)
    for event in events:
        if event.rank != rank:
            raise NormalizationError(f"rank {rank} stream contains an event for rank {event.rank}")
        grouped[event.sequence].append(event)

    operations: list[CollectiveOperation] = []
    for sequence, sequence_events in sorted(grouped.items()):
        begins = [event for event in sequence_events if event.phase is EventPhase.BEGIN]
        terminals = [event for event in sequence_events if event.phase is not EventPhase.BEGIN]
        if len(begins) > 1:
            raise NormalizationError(
                f"rank {rank} sequence {sequence} contains duplicate begin events"
            )
        if len(terminals) > 1:
            raise NormalizationError(
                f"rank {rank} sequence {sequence} contains multiple terminal events"
            )
        representative = begins[0] if begins else terminals[0]
        expected = _event_contract(representative)
        if any(_event_contract(event) != expected for event in sequence_events):
            raise NormalizationError(
                f"rank {rank} sequence {sequence} changes collective metadata "
                "between begin and terminal events"
            )
        operations.append(event_to_operation(representative))
    return RankProgram(original_rank=rank, operations=tuple(operations))


def events_to_program(
    events_by_rank: Mapping[int, Sequence[CollectiveEvent]],
    *,
    world_size: int | None = None,
) -> DistributedProgram:
    observed_world_sizes = {
        event.world_size for events in events_by_rank.values() for event in events
    }
    if len(observed_world_sizes) > 1:
        raise NormalizationError("rank streams disagree about world_size")
    if world_size is None:
        if observed_world_sizes:
            world_size = next(iter(observed_world_sizes))
        elif events_by_rank:
            world_size = max(events_by_rank) + 1
        else:
            raise NormalizationError("cannot infer world_size from an empty incident")
    elif observed_world_sizes and observed_world_sizes != {world_size}:
        raise NormalizationError("requested world_size disagrees with the collective events")
    ranks = {
        rank: normalize_rank_events(rank, events) for rank, events in sorted(events_by_rank.items())
    }
    return DistributedProgram(world_size=world_size, ranks=ranks)


def incident_to_program(incident: ParsedIncident) -> DistributedProgram:
    return events_to_program(
        incident.events_by_rank,
        world_size=incident.world_size,
    )


def tensor_contract_signature(spec: TensorSpec) -> tuple[object, ...]:
    """Return metadata that affects collective compatibility across ranks.

    CUDA device indices differ naturally between local ranks and requires_grad
    does not change the wire contract, so neither belongs in this signature.
    """

    return (spec.shape, spec.dtype, spec.device_type)


def operation_contract_signature(
    operation: CollectiveOperation,
) -> tuple[object, ...]:
    return (
        operation.kind.value,
        tuple(tensor_contract_signature(spec) for spec in operation.tensor_specs),
        operation.reduce_op,
        operation.source_rank,
    )


def operation_kind_signature(operation: CollectiveOperation) -> str:
    return operation.kind.value


def rank_behavior_signature(
    rank_program: RankProgram, *, include_metadata: bool = True
) -> tuple[object, ...]:
    if include_metadata:
        return tuple(
            operation_contract_signature(operation) for operation in rank_program.operations
        )
    return tuple(operation.kind.value for operation in rank_program.operations)


def longest_consistent_prefix(program: DistributedProgram) -> int:
    """Return the number of leading operation positions shared by every rank."""

    if not program.ranks:
        return 0
    operation_streams = [rank.operations for rank in program.ranks.values()]
    prefix = 0
    for operations_at_position in zip(*operation_streams, strict=False):
        signatures = {
            operation_contract_signature(operation) for operation in operations_at_position
        }
        if len(signatures) != 1:
            break
        prefix += 1
    return prefix


__all__ = [
    "NormalizationError",
    "canonical_operation_name",
    "event_to_operation",
    "events_to_program",
    "incident_to_program",
    "longest_consistent_prefix",
    "normalize_rank_events",
    "operation_contract_signature",
    "operation_kind_signature",
    "rank_behavior_signature",
    "tensor_contract_signature",
]
