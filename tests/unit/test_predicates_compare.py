from __future__ import annotations

from shardcut.predicates.compare import compare_predicates
from shardcut.predicates.derive import normalize_error_message
from shardcut.predicates.models import (
    FailureCategory,
    FailurePredicate,
    NormalizedException,
)


def test_error_normalization_removes_unstable_values() -> None:
    left = normalize_error_message(
        "[rank 3]: pid 8123 connected to localhost:29431 at 0x7ffee; "
        "temporary /tmp/torch-run-abc/file"
    )
    right = normalize_error_message(
        "[rank 7]: pid 9911 connected to localhost:12345 at 0xabcdef; "
        "temporary /tmp/torch-run-xyz/file"
    )
    assert left == right
    assert "8123" not in left
    assert "29431" not in left


def test_error_normalization_preserves_meaningful_tensor_metadata() -> None:
    normalized = normalize_error_message(
        "all_reduce shape:4096 dtype torch.float64 differs from shape:2048"
    )
    assert "4096" in normalized
    assert "2048" in normalized
    assert "torch.float64" in normalized


def test_predicate_comparison_ignores_reduced_sequence_and_rank_labels() -> None:
    expected = FailurePredicate(
        FailureCategory.MISSING_COLLECTIVE,
        4,
        ("normal", "divergent"),
        ("all_reduce", "<missing>"),
    )
    reduced = FailurePredicate(
        FailureCategory.MISSING_COLLECTIVE,
        0,
        ("rank-class-a", "rank-class-b"),
        ("<missing>", "all_reduce"),
    )
    assert compare_predicates(expected, reduced)


def test_metadata_comparison_preserves_differing_fields_not_concrete_sizes() -> None:
    expected = FailurePredicate(
        FailureCategory.COLLECTIVE_METADATA_MISMATCH,
        2,
        ("normal", "divergent"),
        ("all_reduce", "all_reduce"),
        metadata_differences=("shape",),
        metadata_values=(("shape", ("[[4096]]", "[[2048]]")),),
    )
    reduced = FailurePredicate(
        FailureCategory.COLLECTIVE_METADATA_MISMATCH,
        0,
        ("normal", "divergent"),
        ("all_reduce", "all_reduce"),
        metadata_differences=("shape",),
        metadata_values=(("shape", ("[[2]]", "[[1]]")),),
    )
    wrong_field = FailurePredicate(
        FailureCategory.COLLECTIVE_METADATA_MISMATCH,
        0,
        ("normal", "divergent"),
        ("all_reduce", "all_reduce"),
        metadata_differences=("dtype",),
        metadata_values=(("dtype", ('["torch.float32"]', '["torch.float64"]')),),
    )
    assert compare_predicates(expected, reduced)
    assert not compare_predicates(expected, wrong_field)


def test_distributed_exception_requires_exact_normalized_signature() -> None:
    expected = FailurePredicate(
        FailureCategory.DISTRIBUTED_EXCEPTION,
        0,
        ("error",),
        ("all_reduce",),
        normalized_error=NormalizedException("DistBackendError", "connection closed"),
    )
    other = FailurePredicate(
        FailureCategory.DISTRIBUTED_EXCEPTION,
        0,
        ("error",),
        ("all_reduce",),
        normalized_error=NormalizedException("DistBackendError", "invalid tensor size"),
    )
    assert not compare_predicates(expected, other)


def test_failure_predicate_json_round_trip() -> None:
    predicate = FailurePredicate(
        FailureCategory.DISTRIBUTED_EXCEPTION,
        3,
        ("error",),
        ("broadcast",),
        normalized_error=NormalizedException("RuntimeError", "backend unavailable"),
    )
    assert FailurePredicate.from_dict(predicate.to_dict()) == predicate
