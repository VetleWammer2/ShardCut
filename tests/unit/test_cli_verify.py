from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

import shardcut.cli as cli
from shardcut.runner.base import Outcome, RunResult


@pytest.mark.parametrize(
    ("outcomes", "required", "expected", "exit_code", "deterministic"),
    (
        (
            (Outcome.REPRODUCED, Outcome.NOT_REPRODUCED, Outcome.REPRODUCED),
            2,
            Outcome.REPRODUCED,
            0,
            "no",
        ),
        (
            (Outcome.REPRODUCED, Outcome.NOT_REPRODUCED, Outcome.NOT_REPRODUCED),
            2,
            Outcome.NOT_REPRODUCED,
            1,
            "no",
        ),
        (
            (Outcome.REPRODUCED, Outcome.INCONCLUSIVE, Outcome.NOT_REPRODUCED),
            2,
            Outcome.INCONCLUSIVE,
            2,
            "no",
        ),
        (
            (Outcome.REPRODUCED, Outcome.REPRODUCED, Outcome.REPRODUCED),
            2,
            Outcome.REPRODUCED,
            0,
            "yes",
        ),
    ),
)
def test_cli_verify_applies_proof_threshold_and_reports_determinism(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    outcomes: tuple[Outcome, ...],
    required: int,
    expected: Outcome,
    exit_code: int,
    deterministic: str,
) -> None:
    remaining = iter(outcomes)
    spec = SimpleNamespace(
        backend="gloo",
        proof={},
        required_reproductions_for=lambda attempts: required,
    )

    class FakeRunner:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        def run(self) -> RunResult:
            outcome = next(remaining)
            return RunResult(outcome=outcome, reason="test outcome")

    monkeypatch.setattr(cli, "load_reproducer_spec", lambda *args, **kwargs: spec)
    monkeypatch.setattr(cli, "ReproducerRunner", FakeRunner)
    args = Namespace(
        reproducer=Path("repro.py"),
        backend=None,
        timeout=1.0,
        attempts=len(outcomes),
    )

    assert cli._verify(args) == exit_code

    output = capsys.readouterr().out
    assert f"Successful reproductions: {outcomes.count(Outcome.REPRODUCED)}/3" in output
    assert f"Deterministic: {deterministic}" in output
    assert output.rstrip().endswith(expected.value)
