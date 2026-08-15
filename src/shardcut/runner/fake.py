from __future__ import annotations

from collections.abc import Callable

from shardcut.ir.models import DistributedProgram
from shardcut.predicates.compare import compare_predicates
from shardcut.predicates.derive import derive_failure_predicate
from shardcut.predicates.models import FailurePredicate
from shardcut.runner.base import Outcome, RunResult

FakeEvaluation = Callable[[DistributedProgram], FailurePredicate | RunResult | None]


class FakeRunner:
    """Deterministic runner for reducer tests.

    The evaluator is still invoked for every cache miss, making candidate-budget and
    delta-debugging behavior observable without starting worker processes.
    """

    def __init__(
        self,
        expected_predicate: FailurePredicate,
        evaluator: FakeEvaluation | None = None,
    ) -> None:
        self.expected_predicate = expected_predicate
        self.evaluator = evaluator or derive_failure_predicate
        self.calls: list[DistributedProgram] = []

    def run(self, candidate: DistributedProgram) -> RunResult:
        self.calls.append(candidate)
        evaluated = self.evaluator(candidate)
        if isinstance(evaluated, RunResult):
            return evaluated
        if evaluated is None:
            return RunResult(
                outcome=Outcome.NOT_REPRODUCED,
                reason="candidate has no supported failure predicate",
            )
        reproduced = compare_predicates(self.expected_predicate, evaluated)
        return RunResult(
            outcome=(Outcome.REPRODUCED if reproduced else Outcome.NOT_REPRODUCED),
            predicate=evaluated,
            reason=(
                "candidate preserves the expected predicate"
                if reproduced
                else "candidate produced a different predicate"
            ),
        )
