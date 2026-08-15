from __future__ import annotations

from shardcut.incident.diagnosis import diagnose_program, rank_equivalence_classes
from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.predicates.models import FailureCategory


def _operation(sequence: int, kind: CollectiveKind) -> CollectiveOperation:
    specs = () if kind is CollectiveKind.BARRIER else (TensorSpec((4,), "torch.float32", "cpu"),)
    return CollectiveOperation(sequence, kind, specs)


def test_diagnosis_reports_frontier_rank_groups_and_reducibility() -> None:
    prefix = _operation(0, CollectiveKind.BARRIER)
    normal = RankProgram(0, (prefix, _operation(1, CollectiveKind.ALL_REDUCE)))
    program = DistributedProgram(
        4,
        {
            0: normal,
            1: RankProgram(1, normal.operations),
            2: RankProgram(2, normal.operations),
            3: RankProgram(3, (prefix,)),
        },
    )

    diagnosis = diagnose_program(program, incident_id="incident-1")

    assert diagnosis.first_inconsistent_sequence == 1
    assert diagnosis.failure_category is FailureCategory.MISSING_COLLECTIVE
    assert diagnosis.reducible
    assert diagnosis.rank_classes[0].label == "normal"
    assert diagnosis.rank_classes[0].ranks == (0, 1, 2)
    assert diagnosis.rank_classes[1].frontier_operation is None


def test_rank_equivalence_uses_metadata_not_just_operation_kind() -> None:
    left = CollectiveOperation(
        0,
        CollectiveKind.ALL_REDUCE,
        (TensorSpec((4,), "torch.float32", "cpu"),),
    )
    right = CollectiveOperation(
        0,
        CollectiveKind.ALL_REDUCE,
        (TensorSpec((2,), "torch.float32", "cpu"),),
    )
    classes = rank_equivalence_classes(
        DistributedProgram(
            2,
            {0: RankProgram(0, (left,)), 1: RankProgram(1, (right,))},
        )
    )
    assert len(classes) == 2


def test_diagnosis_marks_partial_rank_traces_unsupported() -> None:
    program = DistributedProgram(
        2,
        {0: RankProgram(0, (_operation(0, CollectiveKind.ALL_REDUCE),))},
    )
    diagnosis = diagnose_program(program)
    assert not diagnosis.reducible
    assert "missing" in (diagnosis.unsupported_reason or "")
