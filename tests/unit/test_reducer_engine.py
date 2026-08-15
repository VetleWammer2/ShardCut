from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.predicates.models import FailureCategory, FailurePredicate
from shardcut.reducer.engine import ReductionConfig, ReductionEngine
from shardcut.runner.base import CandidateRunner, Outcome, RunResult


def _operation(sequence: int, kind: CollectiveKind) -> CollectiveOperation:
    if kind is CollectiveKind.BARRIER:
        specs: tuple[TensorSpec, ...] = ()
    else:
        specs = (TensorSpec((64,), "float32", "cpu"),)
    return CollectiveOperation(
        sequence=sequence,
        kind=kind,
        tensor_specs=specs,
        reduce_op="SUM" if kind is CollectiveKind.ALL_REDUCE else None,
        source_rank=0 if kind is CollectiveKind.BROADCAST else None,
    )


def _program() -> DistributedProgram:
    normal = (
        _operation(0, CollectiveKind.BARRIER),
        _operation(1, CollectiveKind.ALL_REDUCE),
    )
    divergent = (
        _operation(0, CollectiveKind.BARRIER),
        _operation(1, CollectiveKind.BROADCAST),
    )
    return DistributedProgram(
        4,
        {
            0: RankProgram(0, normal),
            1: RankProgram(1, normal),
            2: RankProgram(2, normal),
            3: RankProgram(3, divergent),
        },
    )


PREDICATE = FailurePredicate(
    category=FailureCategory.COLLECTIVE_KIND_MISMATCH,
    sequence=1,
    observed_operations=("all_reduce", "broadcast"),
)


class StructuralKindMismatchRunner:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, candidate: DistributedProgram) -> RunResult:
        self.calls += 1
        for sequence in sorted(
            {
                operation.sequence
                for rank in candidate.ranks.values()
                for operation in rank.operations
            }
        ):
            operations = tuple(
                rank.operations[sequence].kind.value
                for rank in candidate.ranks.values()
                if len(rank.operations) > sequence
            )
            if len(set(operations)) > 1:
                predicate = FailurePredicate(
                    category=FailureCategory.COLLECTIVE_KIND_MISMATCH,
                    sequence=sequence,
                    observed_operations=tuple(sorted(set(operations))),
                )
                return RunResult(Outcome.REPRODUCED, predicate=predicate)
        return RunResult(Outcome.NOT_REPRODUCED, reason="no kind mismatch")


def test_engine_executes_rank_sequence_tensor_reduction_and_fresh_verification() -> None:
    runner = StructuralKindMismatchRunner()
    engine = ReductionEngine(runner, ReductionConfig(attempts=3, max_candidates=50))

    result = engine.reduce(_program(), PREDICATE)

    assert result.verified
    assert result.deterministic
    assert result.program.world_size == 2
    assert result.program.operation_count == 2
    assert result.program.tensor_size_estimate == 2
    assert result.reduced_predicate.sequence == 0
    assert len(result.verification_attempts) == 3
    assert result.stats.accepted_candidates >= 4
    assert result.stats.runner_invocations == runner.calls


def test_engine_enforces_unique_candidate_budget_but_still_verifies_current() -> None:
    runner = StructuralKindMismatchRunner()
    engine = ReductionEngine(runner, ReductionConfig(attempts=3, max_candidates=1))

    result = engine.reduce(_program(), PREDICATE)

    assert result.program.world_size == 4
    assert result.stats.candidate_count == 1
    assert result.stats.budget_exhausted
    assert len(result.verification_attempts) == 3
    assert result.stats.runner_invocations == 6


class InconclusiveRunner:
    def run(self, candidate: DistributedProgram) -> RunResult:
        del candidate
        return RunResult(Outcome.INCONCLUSIVE, reason="worker trace was incomplete")


def test_engine_does_not_collapse_inconclusive_initial_execution() -> None:
    result = ReductionEngine(InconclusiveRunner(), ReductionConfig(attempts=3)).reduce(
        _program(), PREDICATE
    )

    assert not result.verified
    assert result.verification_outcome is Outcome.INCONCLUSIVE
    assert len(result.verification_attempts) == 1
    assert result.stats.inconclusive_candidates == 1


@dataclass(frozen=True)
class ClassificationOnlyResult:
    classification: str
    predicate: FailurePredicate | None = None


class ClassificationOnlyRunner:
    def run(self, candidate: DistributedProgram) -> ClassificationOnlyResult:
        del candidate
        return ClassificationOnlyResult("INCONCLUSIVE")


def test_engine_tolerates_classification_only_test_doubles() -> None:
    result = ReductionEngine(
        cast(CandidateRunner, ClassificationOnlyRunner()),
        ReductionConfig(attempts=1),
    ).reduce(_program(), PREDICATE)

    assert result.verification_outcome is Outcome.INCONCLUSIVE
