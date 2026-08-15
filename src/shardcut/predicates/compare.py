"""Semantic comparison for original and candidate failure predicates."""

from __future__ import annotations

from shardcut.predicates.models import FailureCategory, FailurePredicate


def _operation_pattern(predicate: FailurePredicate) -> tuple[str, ...]:
    # Rank-class names and concrete rank IDs deliberately do not participate in
    # equality: verified rank reduction replaces each behavior class with a new
    # execution rank. Multiplicity is retained because it distinguishes a
    # missing branch from a homogeneous exception.
    return tuple(sorted(predicate.observed_operations))


def compare_predicates(expected: FailurePredicate, observed: FailurePredicate) -> bool:
    """Return whether *observed* preserves the same structural property.

    Absolute sequence numbers and concrete metadata values may shrink during
    reduction.  The category, operation pattern, mismatching metadata fields,
    and normalized exception signature remain invariant.
    """

    if expected.category is not observed.category:
        return False
    if _operation_pattern(expected) != _operation_pattern(observed):
        return False
    if expected.category is FailureCategory.COLLECTIVE_METADATA_MISMATCH:
        return set(expected.metadata_differences) == set(observed.metadata_differences)
    if expected.category is FailureCategory.DISTRIBUTED_EXCEPTION:
        return expected.normalized_error == observed.normalized_error
    return True


__all__ = ["compare_predicates"]
