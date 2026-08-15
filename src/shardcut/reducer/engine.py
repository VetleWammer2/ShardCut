"""Orchestration for execution-verified distributed-program reduction."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, cast

from shardcut.ir.models import DistributedProgram
from shardcut.predicates.compare import compare_predicates
from shardcut.predicates.models import FailurePredicate
from shardcut.reducer.cache import CandidateCache
from shardcut.reducer.ranks import build_rank_reduction_candidate
from shardcut.reducer.sequence import reduce_sequences
from shardcut.reducer.tensors import reduce_tensors
from shardcut.runner.base import CandidateRunner, Outcome, RunResult
from shardcut.util.hashing import candidate_hash


@dataclass(frozen=True, slots=True)
class ReductionConfig:
    attempts: int = 3
    required_reproductions: int | None = None
    max_candidates: int = 250

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("attempts must be at least 1")
        required = self.required_reproductions
        if required is None:
            object.__setattr__(self, "required_reproductions", self.attempts)
            required = self.attempts
        if required < 1 or required > self.attempts:
            raise ValueError("required_reproductions must be between 1 and attempts")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be at least 1")


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    key: str
    outcome: Outcome
    attempts: tuple[RunResult, ...]
    predicate_matches: tuple[bool, ...]
    successful_reproductions: int
    deterministic: bool
    from_cache: bool = False

    @property
    def observed_predicate(self) -> FailurePredicate | None:
        pairs = tuple(zip(self.attempts, self.predicate_matches, strict=True))
        for attempt, matches in reversed(pairs):
            observed = getattr(attempt, "predicate", None)
            if matches and observed is not None:
                return cast(FailurePredicate, observed)
        return None


@dataclass(frozen=True, slots=True)
class ReductionStats:
    candidate_count: int
    runner_invocations: int
    cache_hits: int
    accepted_candidates: int
    rejected_candidates: int
    inconclusive_candidates: int
    budget_exhausted: bool
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class ReductionResult:
    original_program: DistributedProgram
    program: DistributedProgram
    original_predicate: FailurePredicate
    reduced_predicate: FailurePredicate
    initial_evaluation: CandidateEvaluation | None
    verification_attempts: tuple[RunResult, ...]
    verification_outcome: Outcome
    deterministic: bool
    required_reproductions: int
    stats: ReductionStats

    @property
    def verified(self) -> bool:
        return self.verification_outcome is Outcome.REPRODUCED


def _outcome_value(value: Any) -> Outcome:
    if isinstance(value, Outcome):
        return value
    if isinstance(value, Enum):
        value = value.value
    try:
        return Outcome(str(value))
    except ValueError:
        return Outcome.INCONCLUSIVE


def _result_outcome(result: RunResult | Any) -> Outcome:
    value = getattr(result, "outcome", None)
    if value is None:
        value = getattr(result, "classification", None)
    return _outcome_value(value)


def _comparison_matches(expected: FailurePredicate, observed: FailurePredicate) -> bool:
    return compare_predicates(expected, observed)


def _predicate_matches(expected: FailurePredicate, result: RunResult) -> bool:
    if _result_outcome(result) is not Outcome.REPRODUCED:
        return False
    observed = getattr(result, "predicate", None)
    if observed is None:
        # Real runners are configured with the expected structural predicate and
        # may omit the duplicate value from their result.
        return True
    return _comparison_matches(expected, observed)


def _runner_identity(runner: CandidateRunner) -> Mapping[str, Any]:
    explicit = getattr(runner, "cache_identity", None)
    if callable(explicit):
        explicit = explicit()
    if explicit is not None:
        return {
            "runner": f"{type(runner).__module__}.{type(runner).__qualname__}",
            "configuration": explicit,
        }
    configuration = getattr(runner, "config", None)
    return {
        "runner": f"{type(runner).__module__}.{type(runner).__qualname__}",
        "configuration": configuration if configuration is not None else {},
    }


class ReductionEngine:
    """Reduce a program only when isolated executions preserve its predicate."""

    def __init__(
        self,
        runner: CandidateRunner,
        config: ReductionConfig | None = None,
        *,
        runner_configuration: Mapping[str, Any] | None = None,
    ) -> None:
        self.runner = runner
        self.config = config or ReductionConfig()
        self._runner_configuration = runner_configuration or _runner_identity(runner)
        self._reset_session()

    def _reset_session(self) -> None:
        # The candidate budget is also a hard upper bound for session memory.
        # Retaining that many keys prevents duplicate executions within a run.
        self.cache: CandidateCache[CandidateEvaluation] = CandidateCache(self.config.max_candidates)
        self._candidate_count = 0
        self._runner_invocations = 0
        self._accepted_candidates = 0
        self._rejected_candidates = 0
        self._inconclusive_candidates = 0
        self._budget_exhausted = False
        self._expected: FailurePredicate | None = None

    def _key(self, candidate: DistributedProgram) -> str:
        assert self._expected is not None
        configuration = {
            "runner": self._runner_configuration,
            "attempts": self.config.attempts,
            "required_reproductions": self.config.required_reproductions,
            "expected_predicate": self._expected,
        }
        return candidate_hash(candidate, configuration)

    def _safe_run(self, candidate: DistributedProgram) -> RunResult:
        self._runner_invocations += 1
        try:
            return self.runner.run(candidate)
        except Exception as error:
            # A runner boundary failure is evidence neither for nor against the
            # distributed predicate. Preserve its exact type and message.
            return RunResult(
                outcome=Outcome.INCONCLUSIVE,
                reason=f"runner raised {type(error).__name__}: {error}",
            )

    def _aggregate(
        self,
        key: str,
        attempts: tuple[RunResult, ...],
        matches: tuple[bool, ...],
    ) -> CandidateEvaluation:
        required = self.config.required_reproductions
        assert required is not None
        successes = sum(matches)
        if successes >= required:
            outcome = Outcome.REPRODUCED
        elif any(_result_outcome(attempt) is Outcome.INCONCLUSIVE for attempt in attempts):
            outcome = Outcome.INCONCLUSIVE
        else:
            outcome = Outcome.NOT_REPRODUCED
        deterministic = len(attempts) == self.config.attempts and successes == self.config.attempts
        return CandidateEvaluation(
            key=key,
            outcome=outcome,
            attempts=attempts,
            predicate_matches=matches,
            successful_reproductions=successes,
            deterministic=deterministic,
        )

    def _execute_attempts(
        self,
        candidate: DistributedProgram,
        key: str,
        *,
        always_run_all: bool,
    ) -> CandidateEvaluation:
        assert self._expected is not None
        attempts: list[RunResult] = []
        matches: list[bool] = []
        required = self.config.required_reproductions
        assert required is not None
        for attempt_index in range(self.config.attempts):
            result = self._safe_run(candidate)
            attempts.append(result)
            matches.append(_predicate_matches(self._expected, result))
            if always_run_all:
                continue
            remaining = self.config.attempts - attempt_index - 1
            if sum(matches) + remaining < required:
                break
            if sum(matches) >= required:
                break
        return self._aggregate(key, tuple(attempts), tuple(matches))

    def _evaluate(self, candidate: DistributedProgram) -> CandidateEvaluation | None:
        key = self._key(candidate)
        cached = self.cache.get(key)
        if cached is not None:
            return replace(cached, from_cache=True)
        if self._candidate_count >= self.config.max_candidates:
            self._budget_exhausted = True
            return None
        self._candidate_count += 1
        evaluation = self._execute_attempts(candidate, key, always_run_all=False)
        self.cache.put(key, evaluation)
        if evaluation.outcome is Outcome.REPRODUCED:
            self._accepted_candidates += 1
        elif evaluation.outcome is Outcome.INCONCLUSIVE:
            self._inconclusive_candidates += 1
        else:
            self._rejected_candidates += 1
        return evaluation

    def _accepts(self, candidate: DistributedProgram) -> bool:
        evaluation = self._evaluate(candidate)
        return evaluation is not None and evaluation.outcome is Outcome.REPRODUCED

    def _verify_final(self, candidate: DistributedProgram) -> CandidateEvaluation:
        # Final proof is fresh evidence. It intentionally bypasses exploratory
        # cache entries and records every configured attempt, even after failure.
        return self._execute_attempts(
            candidate,
            self._key(candidate),
            always_run_all=True,
        )

    def _stats(self, started: float) -> ReductionStats:
        return ReductionStats(
            candidate_count=self._candidate_count,
            runner_invocations=self._runner_invocations,
            cache_hits=self.cache.stats.hits,
            accepted_candidates=self._accepted_candidates,
            rejected_candidates=self._rejected_candidates,
            inconclusive_candidates=self._inconclusive_candidates,
            budget_exhausted=self._budget_exhausted,
            duration_seconds=time.monotonic() - started,
        )

    def reduce(
        self,
        program: DistributedProgram,
        predicate: FailurePredicate,
    ) -> ReductionResult:
        started = time.monotonic()
        self._reset_session()
        self._expected = predicate

        initial = self._evaluate(program)
        if initial is None or initial.outcome is not Outcome.REPRODUCED:
            outcome = initial.outcome if initial is not None else Outcome.INCONCLUSIVE
            attempts = initial.attempts if initial is not None else ()
            return ReductionResult(
                original_program=program,
                program=program,
                original_predicate=predicate,
                reduced_predicate=predicate,
                initial_evaluation=initial,
                verification_attempts=attempts,
                verification_outcome=outcome,
                deterministic=initial.deterministic if initial is not None else False,
                required_reproductions=cast(int, self.config.required_reproductions),
                stats=self._stats(started),
            )

        current = program
        rank_candidate = build_rank_reduction_candidate(current)
        if rank_candidate is not None and self._accepts(rank_candidate.program):
            current = rank_candidate.program

        sequence_result = reduce_sequences(
            current,
            self._accepts,
            should_stop=lambda: self._budget_exhausted,
        )
        current = sequence_result.program

        tensor_result = reduce_tensors(
            current,
            self._accepts,
            predicate=predicate,
            should_stop=lambda: self._budget_exhausted,
        )
        current = tensor_result.program

        final = self._verify_final(current)
        reduced_predicate = final.observed_predicate or predicate
        return ReductionResult(
            original_program=program,
            program=current,
            original_predicate=predicate,
            reduced_predicate=reduced_predicate,
            initial_evaluation=initial,
            verification_attempts=final.attempts,
            verification_outcome=final.outcome,
            deterministic=final.deterministic,
            required_reproductions=cast(int, self.config.required_reproductions),
            stats=self._stats(started),
        )
