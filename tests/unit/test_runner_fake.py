from __future__ import annotations

from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.predicates.derive import derive_failure_predicate
from shardcut.predicates.models import FailureCategory, FailurePredicate
from shardcut.runner.base import Outcome, RunResult
from shardcut.runner.fake import FakeRunner


def _operation(kind: CollectiveKind) -> CollectiveOperation:
    return CollectiveOperation(
        sequence=0,
        kind=kind,
        tensor_specs=(TensorSpec((1,), "float32", "cpu"),),
        reduce_op="SUM" if kind is CollectiveKind.ALL_REDUCE else None,
        source_rank=0 if kind is CollectiveKind.BROADCAST else None,
    )


def _mismatch_program() -> DistributedProgram:
    return DistributedProgram(
        world_size=2,
        ranks={
            0: RankProgram(0, (_operation(CollectiveKind.ALL_REDUCE),)),
            1: RankProgram(1, (_operation(CollectiveKind.BROADCAST),)),
        },
    )


def _expected() -> FailurePredicate:
    predicate = derive_failure_predicate(_mismatch_program())
    assert predicate is not None
    return predicate


def test_fake_runner_reports_reproduced_for_matching_structural_predicate() -> None:
    runner = FakeRunner(_expected())
    program = _mismatch_program()

    result = runner.run(program)

    assert result.outcome is Outcome.REPRODUCED
    assert result.predicate == _expected()
    assert result.reason == "candidate preserves the expected predicate"
    assert runner.calls == [program]


def test_fake_runner_reports_not_reproduced_for_no_or_different_predicate() -> None:
    expected = _expected()
    no_failure = FakeRunner(expected, evaluator=lambda _candidate: None)
    different = FailurePredicate(
        category=FailureCategory.MISSING_COLLECTIVE,
        sequence=0,
        observed_operations=("all_reduce", "<missing>"),
    )
    other_failure = FakeRunner(expected, evaluator=lambda _candidate: different)

    no_failure_result = no_failure.run(_mismatch_program())
    other_failure_result = other_failure.run(_mismatch_program())

    assert no_failure_result.outcome is Outcome.NOT_REPRODUCED
    assert no_failure_result.predicate is None
    assert other_failure_result.outcome is Outcome.NOT_REPRODUCED
    assert other_failure_result.predicate == different


def test_fake_runner_preserves_explicit_inconclusive_result() -> None:
    inconclusive = RunResult(
        outcome=Outcome.INCONCLUSIVE,
        timed_out=True,
        reason="partial worker trace",
    )
    runner = FakeRunner(_expected(), evaluator=lambda _candidate: inconclusive)

    result = runner.run(_mismatch_program())

    assert result is inconclusive
    assert result.outcome is Outcome.INCONCLUSIVE
    assert len(runner.calls) == 1
