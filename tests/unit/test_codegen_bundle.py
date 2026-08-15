from __future__ import annotations

import json
from pathlib import Path

import pytest

from shardcut.codegen.bundle import write_reproducer_bundle
from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.predicates.models import FailureCategory, FailurePredicate
from shardcut.reducer.engine import ReductionResult, ReductionStats
from shardcut.runner.base import Outcome, RunResult
from shardcut.runner.reproducer import (
    ReproducerValidationError,
    load_reproducer_spec,
    summarize_verification,
)
from shardcut.util.hashing import hash_file


def _result() -> ReductionResult:
    tensor = TensorSpec((1,), "torch.float32", "cpu")
    program = DistributedProgram(
        2,
        {
            0: RankProgram(
                0,
                (
                    CollectiveOperation(
                        0,
                        CollectiveKind.ALL_REDUCE,
                        (tensor,),
                        reduce_op="SUM",
                    ),
                ),
            ),
            1: RankProgram(
                1,
                (
                    CollectiveOperation(
                        0,
                        CollectiveKind.BROADCAST,
                        (tensor,),
                        source_rank=0,
                    ),
                ),
            ),
        },
    )
    predicate = FailurePredicate(
        FailureCategory.COLLECTIVE_KIND_MISMATCH,
        0,
        ("normal", "divergent"),
        ("all_reduce", "broadcast"),
    )
    attempt = RunResult(
        outcome=Outcome.REPRODUCED,
        predicate=predicate,
        exit_code=1,
        reason="observed mismatch",
        duration_seconds=0.25,
    )
    return ReductionResult(
        original_program=program,
        program=program,
        original_predicate=predicate,
        reduced_predicate=predicate,
        initial_evaluation=None,
        verification_attempts=(attempt,),
        verification_outcome=Outcome.REPRODUCED,
        deterministic=True,
        required_reproductions=1,
        stats=ReductionStats(3, 4, 1, 2, 1, 0, False, 1.5),
    )


def test_bundle_writes_standalone_files_and_complete_proof(tmp_path: Path) -> None:
    bundle = write_reproducer_bundle(
        output_root=tmp_path,
        incident_id="01SAFE",
        result=_result(),
        source_environment={"torch_version": "test"},
        backend="gloo",
        candidate_timeout_seconds=7,
        source_trace_event_count=8,
    )

    compile(bundle.repro.read_text(encoding="utf-8"), "repro.py", "exec")
    compile(bundle.test_repro.read_text(encoding="utf-8"), "test_repro.py", "exec")
    proof = json.loads(bundle.proof.read_text(encoding="utf-8"))
    assert proof["verification_outcome"] == "REPRODUCED"
    assert proof["verification_attempts"][0]["outcome"] == "REPRODUCED"
    assert proof["verification_attempt_count"] == 1
    assert proof["required_successful_reproductions"] == 1
    assert proof["source_trace_event_count"] == 8
    assert proof["original_event_count"] == 2
    assert proof["candidate_count"] == 3
    assert proof["cache_hits"] == 1
    assert proof["generated_file_hashes"]["repro.py"] == hash_file(bundle.repro)
    assert "from shardcut" not in bundle.repro.read_text(encoding="utf-8")

    spec = load_reproducer_spec(bundle.repro)
    assert spec.world_size == 2
    assert spec.backend == "gloo"
    assert spec.verification_attempt_count == 1
    assert spec.required_successful_reproductions == 1
    assert spec.required_reproductions_for(3) == 1


@pytest.mark.parametrize("required", [0, True, 2, "1"])
def test_verify_rejects_an_invalid_required_reproduction_threshold(
    tmp_path: Path,
    required: object,
) -> None:
    bundle = write_reproducer_bundle(
        output_root=tmp_path,
        incident_id="01SAFE",
        result=_result(),
        source_environment={},
        backend="gloo",
        candidate_timeout_seconds=7,
        source_trace_event_count=4,
    )
    proof = json.loads(bundle.proof.read_text(encoding="utf-8"))
    proof["required_successful_reproductions"] = required
    bundle.proof.write_text(json.dumps(proof), encoding="utf-8")

    with pytest.raises(ReproducerValidationError, match="required_successful_reproductions"):
        load_reproducer_spec(bundle.repro)


def test_legacy_proof_without_threshold_requires_all_current_attempts(tmp_path: Path) -> None:
    bundle = write_reproducer_bundle(
        output_root=tmp_path,
        incident_id="01SAFE",
        result=_result(),
        source_environment={},
        backend="gloo",
        candidate_timeout_seconds=7,
        source_trace_event_count=4,
    )
    proof = json.loads(bundle.proof.read_text(encoding="utf-8"))
    del proof["required_successful_reproductions"]
    del proof["verification_attempt_count"]
    bundle.proof.write_text(json.dumps(proof), encoding="utf-8")

    spec = load_reproducer_spec(bundle.repro)

    assert spec.verification_attempt_count == 1
    assert spec.required_successful_reproductions is None
    assert spec.required_reproductions_for(3) == 3


def test_verify_rejects_fewer_attempts_than_the_proof_threshold(tmp_path: Path) -> None:
    bundle = write_reproducer_bundle(
        output_root=tmp_path,
        incident_id="01SAFE",
        result=_result(),
        source_environment={},
        backend="gloo",
        candidate_timeout_seconds=7,
        source_trace_event_count=4,
    )
    proof = json.loads(bundle.proof.read_text(encoding="utf-8"))
    recorded_attempt = proof["verification_attempts"][0]
    proof["verification_attempts"] = [recorded_attempt, recorded_attempt, recorded_attempt]
    proof["verification_attempt_count"] = 3
    proof["required_successful_reproductions"] = 2
    bundle.proof.write_text(json.dumps(proof), encoding="utf-8")
    spec = load_reproducer_spec(bundle.repro)

    assert spec.required_reproductions_for(3) == 2
    with pytest.raises(ReproducerValidationError, match="only 1 attempt"):
        spec.required_reproductions_for(1)


@pytest.mark.parametrize(
    ("outcomes", "required", "expected", "deterministic"),
    (
        ((Outcome.REPRODUCED,) * 3, 2, Outcome.REPRODUCED, True),
        (
            (Outcome.REPRODUCED, Outcome.NOT_REPRODUCED, Outcome.REPRODUCED),
            2,
            Outcome.REPRODUCED,
            False,
        ),
        (
            (Outcome.REPRODUCED, Outcome.NOT_REPRODUCED, Outcome.NOT_REPRODUCED),
            2,
            Outcome.NOT_REPRODUCED,
            False,
        ),
        (
            (Outcome.REPRODUCED, Outcome.INCONCLUSIVE, Outcome.NOT_REPRODUCED),
            2,
            Outcome.INCONCLUSIVE,
            False,
        ),
    ),
)
def test_verification_summary_preserves_threshold_tri_state_and_determinism(
    outcomes: tuple[Outcome, ...],
    required: int,
    expected: Outcome,
    deterministic: bool,
) -> None:
    summary = summarize_verification(
        outcomes,
        required_successful_reproductions=required,
    )

    assert summary.outcome is expected
    assert summary.deterministic is deterministic


def test_verify_rejects_a_reproducer_changed_after_proof(tmp_path: Path) -> None:
    bundle = write_reproducer_bundle(
        output_root=tmp_path,
        incident_id="01SAFE",
        result=_result(),
        source_environment={},
        backend="gloo",
        candidate_timeout_seconds=7,
        source_trace_event_count=4,
    )
    bundle.repro.write_text(
        bundle.repro.read_text(encoding="utf-8") + "\n# changed\n",
        encoding="utf-8",
    )

    with pytest.raises(ReproducerValidationError, match="does not match"):
        load_reproducer_spec(bundle.repro)


def test_verify_rejects_a_reproducer_symlink(tmp_path: Path) -> None:
    bundle = write_reproducer_bundle(
        output_root=tmp_path,
        incident_id="01SAFE",
        result=_result(),
        source_environment={},
        backend="gloo",
        candidate_timeout_seconds=7,
        source_trace_event_count=4,
    )
    linked_repro = tmp_path / "linked-repro.py"
    try:
        linked_repro.symlink_to(bundle.repro)
    except OSError as error:
        pytest.skip(f"file symlinks are unavailable: {error}")

    with pytest.raises(ReproducerValidationError, match="symbolic link"):
        load_reproducer_spec(linked_repro)


def test_verify_rejects_a_proof_symlink(tmp_path: Path) -> None:
    bundle = write_reproducer_bundle(
        output_root=tmp_path,
        incident_id="01SAFE",
        result=_result(),
        source_environment={},
        backend="gloo",
        candidate_timeout_seconds=7,
        source_trace_event_count=4,
    )
    stored_proof = bundle.directory / "stored-proof.json"
    bundle.proof.rename(stored_proof)
    try:
        bundle.proof.symlink_to(stored_proof)
    except OSError as error:
        stored_proof.rename(bundle.proof)
        pytest.skip(f"file symlinks are unavailable: {error}")

    with pytest.raises(ReproducerValidationError, match="symbolic link"):
        load_reproducer_spec(bundle.repro)


def test_bundle_rejects_an_unsafe_incident_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="incident ID"):
        write_reproducer_bundle(
            output_root=tmp_path,
            incident_id="../escape",
            result=_result(),
            source_environment={},
            backend="gloo",
            candidate_timeout_seconds=7,
            source_trace_event_count=4,
        )
