from __future__ import annotations

from shardcut.predicates.models import FailurePredicate
from shardcut.runner.base import RunnerConfig
from shardcut.runner.torchrun import TorchDistributedRunner


class GlooRunner(TorchDistributedRunner):
    def __init__(
        self,
        expected_predicate: FailurePredicate,
        *,
        timeout_seconds: float = 15.0,
        keep_temporary: bool = False,
    ) -> None:
        super().__init__(
            expected_predicate,
            RunnerConfig(
                backend="gloo",
                timeout_seconds=timeout_seconds,
                keep_temporary=keep_temporary,
            ),
        )


__all__ = ["GlooRunner"]
