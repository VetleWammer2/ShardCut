from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from shardcut.incident.parser import IncidentParseError, load_json_object
from shardcut.incident.schema import SCHEMA_VERSION
from shardcut.predicates.compare import compare_predicates
from shardcut.predicates.models import FailurePredicate
from shardcut.runner.base import Outcome, RunnerConfig, RunResult
from shardcut.runner.process import ManagedProcess
from shardcut.runner.torchrun import (
    _all_started,
    _read_markers,
    predicate_from_markers,
)
from shardcut.util.hashing import hash_file
from shardcut.util.ports import reserve_local_port


class ReproducerValidationError(ValueError):
    """Raised when a reproducer proof bundle is malformed or inconsistent."""


@dataclass(frozen=True, slots=True)
class ReproducerSpec:
    repro_path: Path
    proof_path: Path
    expected_predicate: FailurePredicate
    world_size: int
    backend: str
    verification_attempt_count: int
    required_successful_reproductions: int | None
    proof: dict[str, object]

    def required_reproductions_for(self, attempts: int) -> int:
        if attempts < 1:
            raise ReproducerValidationError("verification attempts must be at least 1")
        required = self.required_successful_reproductions
        if required is None:
            # Early schema-v1 proof bundles did not carry an explicit threshold.
            # They retain the historical behavior: every attempt requested by
            # the current verifier must reproduce.
            return attempts
        if required > attempts:
            raise ReproducerValidationError(
                f"verification requires {required} successful reproductions, "
                f"but only {attempts} attempt(s) were requested"
            )
        return required


@dataclass(frozen=True, slots=True)
class VerificationSummary:
    outcome: Outcome
    attempt_count: int
    required_successful_reproductions: int
    successful_reproductions: int
    deterministic: bool


def summarize_verification(
    outcomes: Sequence[Outcome],
    *,
    required_successful_reproductions: int,
) -> VerificationSummary:
    attempt_count = len(outcomes)
    if attempt_count < 1:
        raise ValueError("verification requires at least one attempt")
    if not 1 <= required_successful_reproductions <= attempt_count:
        raise ValueError("required successful reproductions must be between 1 and attempts")
    successful = sum(outcome is Outcome.REPRODUCED for outcome in outcomes)
    if successful >= required_successful_reproductions:
        outcome = Outcome.REPRODUCED
    elif any(item is Outcome.INCONCLUSIVE for item in outcomes):
        outcome = Outcome.INCONCLUSIVE
    else:
        outcome = Outcome.NOT_REPRODUCED
    return VerificationSummary(
        outcome=outcome,
        attempt_count=attempt_count,
        required_successful_reproductions=required_successful_reproductions,
        successful_reproductions=successful,
        deterministic=successful == attempt_count,
    )


_MISSING = object()


def _verification_policy(proof: dict[str, object]) -> tuple[int, int | None]:
    raw_attempts = proof.get("verification_attempts", _MISSING)
    raw_count = proof.get("verification_attempt_count", _MISSING)
    if raw_count is _MISSING:
        if raw_attempts is _MISSING:
            attempt_count = 1
        elif isinstance(raw_attempts, list) and raw_attempts:
            attempt_count = len(raw_attempts)
        else:
            raise ReproducerValidationError(
                "legacy proof verification_attempts must be a non-empty array"
            )
    else:
        if not isinstance(raw_count, int) or isinstance(raw_count, bool) or raw_count < 1:
            raise ReproducerValidationError(
                "proof verification_attempt_count must be a positive integer"
            )
        attempt_count = raw_count
        if raw_attempts is not _MISSING and (
            not isinstance(raw_attempts, list) or len(raw_attempts) != attempt_count
        ):
            raise ReproducerValidationError(
                "proof verification_attempt_count disagrees with verification_attempts"
            )

    raw_required = proof.get("required_successful_reproductions", _MISSING)
    if raw_required is _MISSING:
        return attempt_count, None
    if (
        not isinstance(raw_required, int)
        or isinstance(raw_required, bool)
        or not 1 <= raw_required <= attempt_count
    ):
        raise ReproducerValidationError(
            "proof required_successful_reproductions must be an integer between 1 "
            "and verification_attempt_count"
        )
    return attempt_count, raw_required


def load_reproducer_spec(
    repro_path: Path,
    *,
    backend_override: str | None = None,
) -> ReproducerSpec:
    supplied_repro = Path(repro_path)
    try:
        if supplied_repro.is_symlink():
            raise ReproducerValidationError(
                f"reproducer must not be a symbolic link: {supplied_repro}"
            )
        resolved_repro = supplied_repro.resolve()
        if not resolved_repro.is_file():
            raise ReproducerValidationError(f"reproducer is not a regular file: {resolved_repro}")
    except OSError as error:
        raise ReproducerValidationError(
            f"cannot inspect reproducer {supplied_repro}: {error}"
        ) from error
    proof_path = resolved_repro.parent / "proof.json"
    try:
        if proof_path.is_symlink():
            raise ReproducerValidationError(f"proof must not be a symbolic link: {proof_path}")
        if not proof_path.is_file():
            raise ReproducerValidationError(f"proof is not a regular file: {proof_path}")
    except OSError as error:
        raise ReproducerValidationError(f"cannot inspect proof {proof_path}: {error}") from error
    try:
        proof = load_json_object(proof_path, maximum_bytes=2 * 1024 * 1024)
    except IncidentParseError as error:
        raise ReproducerValidationError(str(error)) from error
    if proof.get("schema_version") != SCHEMA_VERSION:
        raise ReproducerValidationError("proof uses an unsupported schema version")
    raw_predicate = proof.get("reduced_predicate")
    if not isinstance(raw_predicate, dict):
        raise ReproducerValidationError("proof is missing reduced_predicate")
    expected = FailurePredicate.from_dict(raw_predicate)
    raw_world_size = proof.get("reduced_world_size")
    if (
        not isinstance(raw_world_size, int)
        or isinstance(raw_world_size, bool)
        or not 2 <= raw_world_size <= 8
    ):
        raise ReproducerValidationError("proof reduced_world_size must be between 2 and 8")
    raw_backend = backend_override or proof.get("backend_used")
    if raw_backend not in {"gloo", "nccl"}:
        raise ReproducerValidationError("proof backend must be gloo or nccl")
    raw_hashes = proof.get("generated_file_hashes")
    if not isinstance(raw_hashes, dict) or not isinstance(raw_hashes.get("repro.py"), str):
        raise ReproducerValidationError("proof is missing the repro.py content hash")
    if hash_file(resolved_repro) != raw_hashes["repro.py"]:
        raise ReproducerValidationError("repro.py does not match the hash recorded in proof.json")
    verification_attempt_count, required_successful_reproductions = _verification_policy(proof)
    return ReproducerSpec(
        repro_path=resolved_repro,
        proof_path=proof_path,
        expected_predicate=expected,
        world_size=raw_world_size,
        backend=raw_backend,
        verification_attempt_count=verification_attempt_count,
        required_successful_reproductions=required_successful_reproductions,
        proof=proof,
    )


class ReproducerRunner:
    def __init__(self, spec: ReproducerSpec, config: RunnerConfig) -> None:
        if spec.backend != config.backend:
            raise ValueError("reproducer spec and runner backend disagree")
        self.spec = spec
        self.config = config

    def _environment_failure(self) -> str | None:
        if not torch.distributed.is_available():
            return "torch.distributed is unavailable"
        if self.config.backend == "gloo" and not torch.distributed.is_gloo_available():
            return "PyTorch was built without Gloo"
        if self.config.backend == "nccl":
            if not torch.distributed.is_nccl_available():
                return "PyTorch was built without NCCL"
            if not torch.cuda.is_available():
                return "NCCL verification requested but CUDA is unavailable"
            if torch.cuda.device_count() < self.spec.world_size:
                return (
                    f"verification requires {self.spec.world_size} GPUs but only "
                    f"{torch.cuda.device_count()} are visible"
                )
        return None

    def run(self) -> RunResult:
        environment_failure = self._environment_failure()
        if environment_failure is not None:
            return RunResult(outcome=Outcome.INCONCLUSIVE, reason=environment_failure)
        temporary = Path(tempfile.mkdtemp(prefix="shardcut-verify-"))
        trace_directory = temporary / "traces"
        trace_directory.mkdir()
        environment = os.environ.copy()
        for name in tuple(environment):
            if name.startswith("SHARDCUT_CAPTURE_") or name in {
                "SHARDCUT_SESSION_DIR",
                "SHARDCUT_SESSION_ID",
                "SHARDCUT_SCHEMA_VERSION",
            }:
                environment.pop(name, None)
        environment["SHARDCUT_REPRO_BACKEND"] = self.config.backend
        environment["SHARDCUT_REPRO_TRACE_DIR"] = str(trace_directory)
        environment["MASTER_ADDR"] = "127.0.0.1"
        environment["MASTER_PORT"] = str(reserve_local_port())
        if os.name == "nt":
            environment["USE_LIBUV"] = "0"
        command = [
            self.config.python_executable,
            "-m",
            "shardcut.runner.worker_launcher",
            "--world-size",
            str(self.spec.world_size),
            "--script",
            str(self.spec.repro_path),
        ]
        started = time.monotonic()
        observed = None
        hard_timeout = False
        marker_error: str | None = None
        process_result = None
        last_markers = {}
        try:
            with ManagedProcess(
                command,
                cwd=self.spec.repro_path.parent,
                env=environment,
                max_output_bytes=self.config.max_output_bytes,
            ) as process:
                deadline = started + self.config.timeout_seconds
                while process.poll() is None:
                    try:
                        markers = _read_markers(trace_directory)
                    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
                        marker_error = str(error)
                        process.terminate_tree()
                        break
                    last_markers = markers
                    observed_now = predicate_from_markers(
                        markers,
                        world_size=self.spec.world_size,
                        sequence=self.spec.expected_predicate.sequence,
                        expected_category=self.spec.expected_predicate.category,
                        structural_hint=self.spec.expected_predicate,
                    )
                    if observed_now is not None:
                        observed = observed_now
                        process.terminate_tree()
                        break
                    if time.monotonic() >= deadline:
                        hard_timeout = True
                        process.terminate_tree()
                        break
                    time.sleep(self.config.poll_interval_seconds)
                process_result = process.finish(timeout_seconds=1.0)
            try:
                final_markers = _read_markers(trace_directory)
            except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
                marker_error = str(error)
                final_markers = last_markers
            if observed is None:
                observed = predicate_from_markers(
                    final_markers,
                    world_size=self.spec.world_size,
                    sequence=self.spec.expected_predicate.sequence,
                    expected_category=self.spec.expected_predicate.category,
                    structural_hint=self.spec.expected_predicate,
                )
            if marker_error is not None:
                outcome = Outcome.INCONCLUSIVE
                reason = f"reproducer trace could not be parsed: {marker_error}"
            elif observed is not None and compare_predicates(
                self.spec.expected_predicate, observed
            ):
                outcome = Outcome.REPRODUCED
                reason = "observed predicate matches proof.json"
            elif observed is not None:
                outcome = Outcome.NOT_REPRODUCED
                reason = "observed predicate differs from proof.json"
            elif process_result.exit_code == 0:
                outcome = Outcome.NOT_REPRODUCED
                reason = "reproducer completed without the expected predicate"
            elif not _all_started(final_markers, self.spec.world_size):
                outcome = Outcome.INCONCLUSIVE
                reason = "environment failed before process-group initialization"
            elif hard_timeout:
                outcome = Outcome.INCONCLUSIVE
                reason = "reproducer timed out without sufficient structural evidence"
            else:
                outcome = Outcome.INCONCLUSIVE
                reason = "reproducer failed with an unrelated error"
            return RunResult(
                outcome=outcome,
                predicate=observed,
                exit_code=process_result.exit_code,
                timed_out=hard_timeout,
                stdout=process_result.stdout,
                stderr=process_result.stderr,
                reason=reason,
                duration_seconds=time.monotonic() - started,
                rank_events=final_markers,
                temporary_directory=(temporary if self.config.keep_temporary else None),
            )
        finally:
            if not self.config.keep_temporary:
                shutil.rmtree(temporary, ignore_errors=True)


__all__ = [
    "ReproducerRunner",
    "ReproducerSpec",
    "ReproducerValidationError",
    "VerificationSummary",
    "load_reproducer_spec",
    "summarize_verification",
]
