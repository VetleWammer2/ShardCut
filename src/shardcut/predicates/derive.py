"""Derive exact structural predicates from normalized rank behavior."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from shardcut.incident.models import CollectiveEvent, EventPhase
from shardcut.ir.models import CollectiveOperation, DistributedProgram
from shardcut.ir.normalize import (
    longest_consistent_prefix,
    operation_contract_signature,
    rank_behavior_signature,
)
from shardcut.predicates.models import (
    FailureCategory,
    FailurePredicate,
    NormalizedException,
)

_LEADING_RANK = re.compile(
    r"^\s*(?:\[\s*rank\s*\d+\s*\]|rank\s*[:=]?\s*\d+)\s*[:\-]?\s*",
    re.IGNORECASE,
)
_MEMORY_ADDRESS = re.compile(r"\b0x[0-9a-fA-F]+\b")
_PID = re.compile(r"\b(?:pid|process(?:\s+id)?)\s*[:=#]?\s*\d+\b", re.IGNORECASE)
_HOST_PORT = re.compile(
    r"\b(localhost|(?:\d{1,3}\.){3}\d{1,3}|[A-Za-z0-9-]+\.[A-Za-z0-9.-]+):(\d{2,5})\b",
    re.IGNORECASE,
)
_NAMED_PORT = re.compile(r"\bport\s*[:=]?\s*\d+\b", re.IGNORECASE)
_ISO_TIMESTAMP = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_TEMP_PATH = re.compile(
    r"(?:"
    r"(?:[A-Za-z]:[\\/]Users[\\/][^\\/\s]+[\\/]AppData[\\/]Local[\\/]Temp|"
    r"[A-Za-z]:[\\/]tmp|/(?:tmp|var/tmp|private/tmp|run/user|dev/shm))"
    r"(?:[\\/][^\s'\";,\)\]]+)*"
    r")",
    re.IGNORECASE,
)
_WHITESPACE = re.compile(r"\s+")


def normalize_error_message(message: str) -> str:
    """Remove execution-unstable tokens without erasing collective semantics."""

    normalized = _LEADING_RANK.sub("", message)
    normalized = _MEMORY_ADDRESS.sub("<address>", normalized)
    normalized = _PID.sub("pid=<pid>", normalized)
    normalized = _HOST_PORT.sub(r"\1:<port>", normalized)
    normalized = _NAMED_PORT.sub("port=<port>", normalized)
    normalized = _ISO_TIMESTAMP.sub("<timestamp>", normalized)
    normalized = _TEMP_PATH.sub("<temporary-path>", normalized)
    return _WHITESPACE.sub(" ", normalized).strip()


def normalize_exception(error_type: str, message: str) -> NormalizedException:
    return NormalizedException(
        error_type=error_type.strip(),
        message=normalize_error_message(message),
    )


def _rank_class_labels(program: DistributedProgram) -> dict[int, str]:
    grouped: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for rank, rank_program in sorted(program.ranks.items()):
        grouped[rank_behavior_signature(rank_program)].append(rank)
    groups = sorted(grouped.values(), key=lambda ranks: (-len(ranks), min(ranks)))
    result: dict[int, str] = {}
    for index, ranks in enumerate(groups):
        if index == 0:
            label = "normal"
        elif len(groups) == 2:
            label = "divergent"
        else:
            label = f"divergent-{index}"
        for rank in ranks:
            result[rank] = label
    return result


def _ordered_observations(
    program: DistributedProgram,
    position: int,
) -> tuple[tuple[str, CollectiveOperation | None], ...]:
    labels = _rank_class_labels(program)
    by_observation: dict[tuple[object, ...], tuple[str, CollectiveOperation | None]] = {}
    for rank, rank_program in sorted(program.ranks.items()):
        operation = (
            rank_program.operations[position] if position < len(rank_program.operations) else None
        )
        signature = ("<missing>",) if operation is None else operation_contract_signature(operation)
        by_observation.setdefault(signature, (labels[rank], operation))
    return tuple(by_observation.values())


def _operation_names(
    observations: tuple[tuple[str, CollectiveOperation | None], ...],
) -> tuple[str, ...]:
    return tuple(
        "<missing>" if operation is None else operation.kind.value for _, operation in observations
    )


def _sequence_at_frontier(
    observations: tuple[tuple[str, CollectiveOperation | None], ...],
) -> int | None:
    sequences = [operation.sequence for _, operation in observations if operation is not None]
    return min(sequences) if sequences else None


def _looks_like_single_omission(program: DistributedProgram, position: int) -> bool:
    tails = [
        tuple(operation.kind for operation in rank_program.operations[position:])
        for rank_program in program.ranks.values()
    ]
    unique_tails = tuple(dict.fromkeys(tails))
    if len(unique_tails) != 2:
        return False
    left, right = unique_tails
    if not left or not right:
        return True
    # A strict one-element deletion aligns the remaining rank behavior.  The
    # swapped A,B / B,A pattern intentionally remains an order mismatch.
    left_omits = len(right) == len(left) + 1 and right[1:] == left
    right_omits = len(left) == len(right) + 1 and left[1:] == right
    return left_omits or right_omits


_METADATA_FIELD_ORDER = (
    "tensor_count",
    "shape",
    "dtype",
    "device_type",
    "source_rank",
    "reduce_op",
)


def _metadata_value(operation: CollectiveOperation, field: str) -> object:
    if field == "tensor_count":
        return len(operation.tensor_specs)
    if field == "shape":
        return [list(spec.shape) for spec in operation.tensor_specs]
    if field == "dtype":
        return [spec.dtype for spec in operation.tensor_specs]
    if field == "device_type":
        return [spec.device_type for spec in operation.tensor_specs]
    if field == "source_rank":
        return operation.source_rank
    if field == "reduce_op":
        return operation.reduce_op
    raise AssertionError(f"unknown metadata field {field}")


def _metadata_differences(
    operations: Sequence[CollectiveOperation],
) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]]:
    differences: list[str] = []
    values_by_field: list[tuple[str, tuple[str, ...]]] = []
    for field in _METADATA_FIELD_ORDER:
        values = tuple(_metadata_value(operation, field) for operation in operations)
        canonical = tuple(
            json.dumps(value, sort_keys=True, separators=(",", ":")) for value in values
        )
        if len(set(canonical)) > 1:
            differences.append(field)
            values_by_field.append((field, canonical))
    return tuple(differences), tuple(values_by_field)


def _derive_exception(
    events_by_rank: Mapping[int, Sequence[CollectiveEvent]] | None,
) -> FailurePredicate | None:
    if not events_by_rank:
        return None
    normalized_events: list[tuple[int, CollectiveEvent, NormalizedException]] = []
    for rank, events in sorted(events_by_rank.items()):
        for event in events:
            if (
                event.phase is EventPhase.ERROR
                and event.error_type is not None
                and event.error_message is not None
            ):
                normalized_events.append(
                    (
                        rank,
                        event,
                        normalize_exception(event.error_type, event.error_message),
                    )
                )
    if not normalized_events:
        return None
    counts = Counter(item[2] for item in normalized_events)
    normalized_error, _ = counts.most_common(1)[0]
    matching = [item for item in normalized_events if item[2] == normalized_error]
    operations = tuple(dict.fromkeys(item[1].operation for item in matching))
    if len(operations) == 1 and len(matching) > 1:
        operations = tuple(operations[0] for _ in range(min(2, len(matching))))
    return FailurePredicate(
        category=FailureCategory.DISTRIBUTED_EXCEPTION,
        sequence=min(item[1].sequence for item in matching),
        involved_rank_classes=tuple(f"error-{index}" for index in range(len(operations))),
        observed_operations=operations,
        normalized_error=normalized_error,
    )


def derive_failure_predicate(
    program: DistributedProgram,
    events_by_rank: Mapping[int, Sequence[CollectiveEvent]] | None = None,
) -> FailurePredicate | None:
    """Derive the first representable structural failure in a rank program."""

    if not program.ranks:
        return _derive_exception(events_by_rank)
    frontier = longest_consistent_prefix(program)
    max_operations = max(len(rank.operations) for rank in program.ranks.values())
    if frontier >= max_operations:
        return _derive_exception(events_by_rank)

    observations = _ordered_observations(program, frontier)
    labels = tuple(label for label, _ in observations)
    operations = tuple(operation for _, operation in observations if operation is not None)
    operation_names = _operation_names(observations)
    sequence = _sequence_at_frontier(observations)
    if len(operations) != len(observations):
        return FailurePredicate(
            category=FailureCategory.MISSING_COLLECTIVE,
            sequence=sequence,
            involved_rank_classes=labels,
            observed_operations=operation_names,
        )
    kinds = {operation.kind for operation in operations}
    if len(kinds) > 1:
        category = (
            FailureCategory.MISSING_COLLECTIVE
            if _looks_like_single_omission(program, frontier)
            else FailureCategory.COLLECTIVE_KIND_MISMATCH
        )
        return FailurePredicate(
            category=category,
            sequence=sequence,
            involved_rank_classes=labels,
            observed_operations=operation_names,
        )
    differences, values = _metadata_differences(operations)
    if differences:
        return FailurePredicate(
            category=FailureCategory.COLLECTIVE_METADATA_MISMATCH,
            sequence=sequence,
            involved_rank_classes=labels,
            observed_operations=operation_names,
            metadata_differences=differences,
            metadata_values=values,
        )
    # A frontier can differ only in IR fields intentionally excluded from the
    # collective contract (for example async_op). Such a case is not one of the
    # supported structural failure classes.
    return _derive_exception(events_by_rank)


__all__ = [
    "derive_failure_predicate",
    "normalize_error_message",
    "normalize_exception",
]
