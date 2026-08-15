from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from shardcut.ir.models import DistributedProgram
    from shardcut.predicates.models import FailurePredicate


class Outcome(str, Enum):
    """The only three conclusions an execution may produce."""

    REPRODUCED = "REPRODUCED"
    NOT_REPRODUCED = "NOT_REPRODUCED"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    backend: str = "gloo"
    timeout_seconds: float = 15.0
    poll_interval_seconds: float = 0.05
    python_executable: str = sys.executable
    max_output_bytes: int = 4 * 1024 * 1024
    max_candidate_tensor_bytes: int = 256 * 1024 * 1024
    keep_temporary: bool = False

    def __post_init__(self) -> None:
        if self.backend not in {"gloo", "nccl"}:
            raise ValueError(f"unsupported backend: {self.backend}")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if self.max_output_bytes < 1024:
            raise ValueError("max_output_bytes must be at least 1024")
        if self.max_candidate_tensor_bytes < 1024:
            raise ValueError("max_candidate_tensor_bytes must be at least 1024")


@dataclass(frozen=True, slots=True)
class RankTraceEvent:
    """One validated, bounded marker emitted by a generated candidate rank."""

    rank: int
    phase: str
    sequence: int | None
    operation: str | None
    tensor_specs: tuple[tuple[tuple[int, ...], str], ...]
    reduce_op: str | None
    source_rank: int | None
    error_type: str | None
    error_message: str | None


@dataclass(frozen=True, slots=True)
class RunResult:
    outcome: Outcome
    predicate: FailurePredicate | None = None
    exit_code: int | None = None
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    reason: str = ""
    duration_seconds: float = 0.0
    rank_events: Mapping[int, tuple[RankTraceEvent, ...]] = field(default_factory=dict)
    temporary_directory: Path | None = None


class CandidateRunner(Protocol):
    """Execution boundary used by the reducer."""

    def run(self, candidate: DistributedProgram) -> RunResult:
        """Execute one candidate in isolation and classify it."""
        ...
