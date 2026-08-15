from __future__ import annotations

from pathlib import Path

import pytest
import torch

from shardcut.codegen.python import CodegenConfig, render_reproducer
from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.predicates.compare import compare_predicates
from shardcut.predicates.derive import derive_failure_predicate
from shardcut.predicates.models import FailureCategory, FailurePredicate
from shardcut.runner.base import Outcome, RunnerConfig
from shardcut.runner.gloo import GlooRunner
from shardcut.runner.reproducer import ReproducerRunner, ReproducerSpec

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
        reason="PyTorch Gloo backend is unavailable",
    ),
]


def test_gloo_runner_reproduces_two_rank_collective_kind_mismatch() -> None:
    tensor = TensorSpec((1,), "float32", "cpu")
    all_reduce = CollectiveOperation(
        sequence=0,
        kind=CollectiveKind.ALL_REDUCE,
        tensor_specs=(tensor,),
        reduce_op="SUM",
    )
    broadcast = CollectiveOperation(
        sequence=0,
        kind=CollectiveKind.BROADCAST,
        tensor_specs=(tensor,),
        source_rank=0,
    )
    program = DistributedProgram(
        world_size=2,
        ranks={
            0: RankProgram(0, (all_reduce,)),
            1: RankProgram(1, (broadcast,)),
        },
    )
    expected = derive_failure_predicate(program)
    assert expected is not None

    result = GlooRunner(expected, timeout_seconds=10).run(program)

    assert result.outcome is Outcome.REPRODUCED, (result.reason, result.stderr)
    assert result.predicate is not None
    assert compare_predicates(expected, result.predicate)
    assert not result.timed_out
    assert result.duration_seconds < 15
    assert result.temporary_directory is None
    assert set(result.rank_events) == {0, 1}
    assert all(
        any(event.phase == "begin" for event in stream) for stream in result.rank_events.values()
    )


def test_gloo_runner_reproduces_shifted_stream_missing_collective() -> None:
    tensor = TensorSpec((1,), "float32", "cpu")
    all_reduce = CollectiveOperation(
        sequence=0,
        kind=CollectiveKind.ALL_REDUCE,
        tensor_specs=(tensor,),
        reduce_op="SUM",
    )
    later_barrier = CollectiveOperation(sequence=1, kind=CollectiveKind.BARRIER)
    shifted_barrier = CollectiveOperation(sequence=0, kind=CollectiveKind.BARRIER)
    program = DistributedProgram(
        world_size=2,
        ranks={
            0: RankProgram(0, (all_reduce, later_barrier)),
            1: RankProgram(1, (shifted_barrier,)),
        },
    )
    expected = derive_failure_predicate(program)
    assert expected is not None
    assert expected.category is FailureCategory.MISSING_COLLECTIVE

    result = GlooRunner(expected, timeout_seconds=10).run(program)

    assert result.outcome is Outcome.REPRODUCED, (result.reason, result.stderr)
    assert result.predicate is not None
    assert result.predicate.category is FailureCategory.MISSING_COLLECTIVE
    assert set(result.rank_events) == {0, 1}


def _kind_mismatch_program() -> DistributedProgram:
    tensor = TensorSpec((1,), "float32", "cpu")
    return DistributedProgram(
        world_size=2,
        ranks={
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


def _metadata_mismatch_predicate() -> FailurePredicate:
    left = TensorSpec((1,), "float32", "cpu")
    right = TensorSpec((2,), "float32", "cpu")
    program = DistributedProgram(
        2,
        {
            0: RankProgram(
                0,
                (
                    CollectiveOperation(
                        0,
                        CollectiveKind.ALL_REDUCE,
                        (left,),
                        reduce_op="SUM",
                    ),
                ),
            ),
            1: RankProgram(
                1,
                (
                    CollectiveOperation(
                        0,
                        CollectiveKind.ALL_REDUCE,
                        (right,),
                        reduce_op="SUM",
                    ),
                ),
            ),
        },
    )
    predicate = derive_failure_predicate(program)
    assert predicate is not None
    return predicate


def test_gloo_runner_classifies_different_supported_predicate_as_not_reproduced() -> None:
    expected = _metadata_mismatch_predicate()
    program = _kind_mismatch_program()

    result = GlooRunner(expected, timeout_seconds=10).run(program)

    assert result.outcome is Outcome.NOT_REPRODUCED
    assert result.predicate is not None
    assert result.predicate.category is FailureCategory.COLLECTIVE_KIND_MISMATCH
    assert set(result.rank_events) == {0, 1}


def test_reproducer_runner_classifies_different_supported_predicate_as_not_reproduced(
    tmp_path: Path,
) -> None:
    expected = _metadata_mismatch_predicate()
    repro = tmp_path / "repro.py"
    repro.write_text(
        render_reproducer(
            _kind_mismatch_program(),
            incident_id="different-predicate",
            predicate=expected,
            config=CodegenConfig(backend="gloo", process_group_timeout_seconds=10),
        ),
        encoding="utf-8",
    )
    spec = ReproducerSpec(
        repro_path=repro,
        proof_path=tmp_path / "proof.json",
        expected_predicate=expected,
        world_size=2,
        backend="gloo",
        verification_attempt_count=1,
        required_successful_reproductions=1,
        proof={},
    )

    result = ReproducerRunner(
        spec,
        RunnerConfig(backend="gloo", timeout_seconds=10),
    ).run()

    assert result.outcome is Outcome.NOT_REPRODUCED
    assert result.predicate is not None
    assert result.predicate.category is FailureCategory.COLLECTIVE_KIND_MISMATCH
    assert set(result.rank_events) == {0, 1}


def test_reproducer_runner_returns_partial_validated_rank_trace(tmp_path: Path) -> None:
    repro = tmp_path / "partial.py"
    repro.write_text(
        "\n".join(
            (
                "import json, os, pathlib, time",
                "rank = int(os.environ['RANK'])",
                "if rank == 0:",
                "    root = pathlib.Path(os.environ['SHARDCUT_REPRO_TRACE_DIR'])",
                "    root.mkdir(parents=True, exist_ok=True)",
                "    event = {'rank': 0, 'phase': 'rank_start'}",
                "    (root / 'rank-000.jsonl').write_text(json.dumps(event) + '\\n')",
                "    time.sleep(60)",
                "raise SystemExit(2)",
            )
        ),
        encoding="utf-8",
    )
    expected = _metadata_mismatch_predicate()
    spec = ReproducerSpec(
        repro_path=repro,
        proof_path=tmp_path / "proof.json",
        expected_predicate=expected,
        world_size=2,
        backend="gloo",
        verification_attempt_count=1,
        required_successful_reproductions=1,
        proof={},
    )

    result = ReproducerRunner(
        spec,
        RunnerConfig(backend="gloo", timeout_seconds=1),
    ).run()

    assert result.outcome is Outcome.INCONCLUSIVE
    assert set(result.rank_events) == {0}
    assert result.rank_events[0][0].phase == "rank_start"
