from __future__ import annotations

import platform
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from shardcut.codegen.python import CodegenConfig, render_reproducer, render_test_repro
from shardcut.incident.schema import SCHEMA_VERSION
from shardcut.reducer.engine import ReductionResult
from shardcut.runner.base import RunResult
from shardcut.util.hashing import hash_file
from shardcut.util.json import atomic_write_json, atomic_write_text

_SAFE_INCIDENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")


@dataclass(frozen=True, slots=True)
class ReproducerBundle:
    directory: Path
    repro: Path
    test_repro: Path
    proof: Path
    environment: Path
    readme: Path


def _safe_bundle_directory(output_root: Path, incident_id: str) -> Path:
    if _SAFE_INCIDENT_ID.fullmatch(incident_id) is None:
        raise ValueError("incident ID cannot be used as a generated directory name")
    root = output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    candidate = root / incident_id
    if candidate.is_symlink():
        raise ValueError(f"refusing to write through a symlink: {candidate}")
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ValueError("generated directory escapes the selected output root") from error
    resolved.mkdir(parents=False, exist_ok=True)
    return resolved


def _attempt_dict(attempt: RunResult, number: int) -> dict[str, object]:
    return {
        "attempt": number,
        "outcome": attempt.outcome.value,
        "predicate": None if attempt.predicate is None else attempt.predicate.to_dict(),
        "exit_code": attempt.exit_code,
        "timed_out": attempt.timed_out,
        "reason": attempt.reason,
        "duration_seconds": round(attempt.duration_seconds, 6),
    }


def _uncertainties(result: ReductionResult, backend: str) -> list[str]:
    notes = ["Tensor values were not captured; generated tensors are deterministic zeros."]
    if any(
        operation.async_op
        for rank in result.program.ranks.values()
        for operation in rank.operations
    ):
        notes.append("async_op invocation return is recorded, but Work completion is not observed.")
    if backend == "gloo":
        notes.append("Gloo verification executes generated tensors on CPU.")
    return notes


def _artifact_readme(incident_id: str, world_size: int, backend: str) -> str:
    return f"""# ShardCut reproducer {incident_id}

This directory is a standalone structural reproducer generated and verified by ShardCut.
It does not import the source project or use its data or checkpoints.

```bash
SHARDCUT_REPRO_BACKEND={backend} torchrun --standalone --nproc-per-node={world_size} repro.py
python -m pytest test_repro.py
```

`proof.json` is the machine-readable record of the source predicate, reduction, and every final
verification attempt. `shardcut verify repro.py` repeats that comparison independently.
"""


def write_reproducer_bundle(
    *,
    output_root: Path,
    incident_id: str,
    result: ReductionResult,
    source_environment: Mapping[str, Any],
    backend: str,
    candidate_timeout_seconds: float,
    source_trace_event_count: int,
) -> ReproducerBundle:
    directory = _safe_bundle_directory(output_root, incident_id)
    repro = directory / "repro.py"
    test_repro = directory / "test_repro.py"
    proof = directory / "proof.json"
    environment = directory / "environment.json"
    readme = directory / "README.md"

    atomic_write_text(
        repro,
        render_reproducer(
            result.program,
            incident_id=incident_id,
            predicate=result.reduced_predicate,
            config=CodegenConfig(
                backend=backend,
                process_group_timeout_seconds=max(1, min(3600, int(candidate_timeout_seconds))),
            ),
        ),
    )
    atomic_write_text(test_repro, render_test_repro())
    atomic_write_text(
        readme,
        _artifact_readme(incident_id, result.program.world_size, backend),
    )
    environment_value = {
        "schema_version": SCHEMA_VERSION,
        "source_environment": dict(source_environment),
        "generation_environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "pytorch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        },
    }
    atomic_write_json(environment, environment_value)
    hashes = {path.name: hash_file(path) for path in (repro, test_repro, environment, readme)}
    proof_value = {
        "schema_version": SCHEMA_VERSION,
        "source_incident_id": incident_id,
        "original_predicate": result.original_predicate.to_dict(),
        "reduced_predicate": result.reduced_predicate.to_dict(),
        "original_world_size": result.original_program.world_size,
        "reduced_world_size": result.program.world_size,
        "source_trace_event_count": source_trace_event_count,
        "original_event_count": result.original_program.operation_count,
        "reduced_event_count": result.program.operation_count,
        "original_tensor_size_estimate": result.original_program.tensor_size_estimate,
        "reduced_tensor_size_estimate": result.program.tensor_size_estimate,
        "candidate_count": result.stats.candidate_count,
        "runner_invocations": result.stats.runner_invocations,
        "cache_hits": result.stats.cache_hits,
        "accepted_candidates": result.stats.accepted_candidates,
        "rejected_candidates": result.stats.rejected_candidates,
        "inconclusive_candidates": result.stats.inconclusive_candidates,
        "candidate_budget_exhausted": result.stats.budget_exhausted,
        "reduction_duration_seconds": round(result.stats.duration_seconds, 6),
        "verification_attempts": [
            _attempt_dict(attempt, index)
            for index, attempt in enumerate(result.verification_attempts, start=1)
        ],
        "verification_attempt_count": len(result.verification_attempts),
        "verification_outcome": result.verification_outcome.value,
        "required_successful_reproductions": result.required_reproductions,
        "deterministic": result.deterministic,
        "backend_used": backend,
        "candidate_timeout_seconds": candidate_timeout_seconds,
        "generated_file_hashes": hashes,
        "unsupported_or_uncertain_properties": _uncertainties(result, backend),
    }
    atomic_write_json(proof, proof_value)
    return ReproducerBundle(directory, repro, test_repro, proof, environment, readme)


__all__ = ["ReproducerBundle", "write_reproducer_bundle"]
