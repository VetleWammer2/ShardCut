from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch.distributed import distributed_c10d

from shardcut.capture.instrumentation import (
    SUPPORTED_COLLECTIVES,
    CollectiveInstrumentation,
)
from shardcut.capture.writer import TraceWriter


@pytest.fixture
def capture_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("SHARDCUT_WORKING_DIRECTORY", str(Path.cwd()))
    monkeypatch.delenv("SHARDCUT_CAPTURE_OWNER_PID", raising=False)
    return tmp_path


def _events(path: Path) -> list[dict[str, Any]]:
    trace = path / "ranks" / "rank-000.jsonl"
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def test_public_and_c10d_alias_share_one_wrapper_and_preserve_async_return(
    capture_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = object()
    calls: list[tuple[torch.Tensor, bool]] = []

    def all_reduce(
        tensor: torch.Tensor,
        op: Any = dist.ReduceOp.SUM,
        group: Any = None,
        async_op: bool = False,
    ) -> object:
        calls.append((tensor, async_op))
        return work

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(distributed_c10d, "all_reduce", all_reduce)
    instrumentation = CollectiveInstrumentation(
        TraceWriter(capture_environment, 0), "session", 1
    ).install()
    try:
        assert dist.all_reduce is distributed_c10d.all_reduce
        assert dist.all_reduce.__name__ == "all_reduce"
        tensor = torch.zeros((2, 3), dtype=torch.float32)
        returned = dist.all_reduce(tensor, async_op=True)
        assert returned is work
    finally:
        instrumentation.uninstall()

    assert calls == [(tensor, True)]
    events = _events(capture_environment)
    assert [event["phase"] for event in events] == ["begin", "return"]
    assert {event["sequence"] for event in events} == {0}
    assert events[0]["operation"] == "all_reduce"
    assert events[0]["async_op"] is True
    assert events[0]["reduce_op"] == "SUM"
    assert events[0]["tensor_metadata"] == [
        {
            "device_index": None,
            "device_type": "cpu",
            "dtype": "torch.float32",
            "numel": 6,
            "requires_grad": False,
            "shape": [2, 3],
        }
    ]
    assert all(not Path(frame["relative_path"]).is_absolute() for frame in events[0]["stack"])


def test_original_exception_is_reraised_and_recorded(
    capture_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failure = RuntimeError("ProcessGroup rank 0 failed on port 12345")

    def broadcast(
        tensor: torch.Tensor,
        src: int,
        group: Any = None,
        async_op: bool = False,
    ) -> None:
        raise failure

    monkeypatch.setattr(dist, "broadcast", broadcast)
    monkeypatch.setattr(distributed_c10d, "broadcast", broadcast)
    instrumentation = CollectiveInstrumentation(
        TraceWriter(capture_environment, 0), "session", 1
    ).install()
    try:
        with pytest.raises(RuntimeError) as raised:
            dist.broadcast(torch.zeros(1), src=0)
        assert raised.value is failure
    finally:
        instrumentation.uninstall()

    events = _events(capture_environment)
    assert [event["phase"] for event in events] == ["begin", "error"]
    assert events[-1]["error_type"] == "RuntimeError"
    assert events[-1]["error_message"] == str(failure)
    assert events[0]["source_rank"] == 0


def test_group_relative_broadcast_source_is_recorded(
    capture_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broadcast(
        tensor: torch.Tensor,
        src: int | None = None,
        group: Any = None,
        async_op: bool = False,
        group_src: int | None = None,
    ) -> None:
        return None

    monkeypatch.setattr(dist, "broadcast", broadcast)
    monkeypatch.setattr(distributed_c10d, "broadcast", broadcast)
    instrumentation = CollectiveInstrumentation(
        TraceWriter(capture_environment, 0), "session", 1
    ).install()
    try:
        dist.broadcast(torch.zeros(1), group_src=1)
    finally:
        instrumentation.uninstall()

    events = _events(capture_environment)
    assert [event["phase"] for event in events] == ["begin", "return"]
    assert events[0]["source_rank"] == 1


def test_non_default_process_group_is_not_captured(
    capture_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_group = object()
    called: list[object] = []

    def barrier(group: Any = None, async_op: bool = False, device_ids: Any = None) -> str:
        called.append(group)
        return "ok"

    monkeypatch.setattr(dist, "barrier", barrier)
    monkeypatch.setattr(distributed_c10d, "barrier", barrier)
    instrumentation = CollectiveInstrumentation(
        TraceWriter(capture_environment, 0), "session", 1
    ).install()
    try:
        assert dist.barrier(group=custom_group) == "ok"
    finally:
        instrumentation.uninstall()

    assert called == [custom_group]
    assert (capture_environment / "ranks" / "rank-000.jsonl").read_bytes() == b""


def test_delegating_public_api_does_not_double_record_alias(
    capture_environment: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def alias(
        tensor: torch.Tensor,
        op: Any = dist.ReduceOp.SUM,
        group: Any = None,
        async_op: bool = False,
    ) -> str:
        nonlocal calls
        calls += 1
        return "done"

    def public(
        tensor: torch.Tensor,
        op: Any = dist.ReduceOp.SUM,
        group: Any = None,
        async_op: bool = False,
    ) -> str:
        return distributed_c10d.all_reduce(tensor, op, group, async_op)

    monkeypatch.setattr(dist, "all_reduce", public)
    monkeypatch.setattr(distributed_c10d, "all_reduce", alias)
    instrumentation = CollectiveInstrumentation(
        TraceWriter(capture_environment, 0), "session", 1
    ).install()
    try:
        assert dist.all_reduce(torch.zeros(1)) == "done"
    finally:
        instrumentation.uninstall()

    assert calls == 1
    assert [event["phase"] for event in _events(capture_environment)] == [
        "begin",
        "return",
    ]


def test_all_mandatory_public_and_alias_entry_points_are_patched(
    capture_environment: Path,
) -> None:
    instrumentation = CollectiveInstrumentation(
        TraceWriter(capture_environment, 0), "session", 1
    ).install()
    try:
        for operation in SUPPORTED_COLLECTIVES:
            assert getattr(getattr(dist, operation), "__shardcut_wrapped__", False)
            alias = getattr(distributed_c10d, operation, None)
            if alias is not None:
                assert getattr(alias, "__shardcut_wrapped__", False)
    finally:
        instrumentation.uninstall()


def test_rank_lifecycle_is_separate_and_durably_marks_exit(
    capture_environment: Path,
) -> None:
    instrumentation = CollectiveInstrumentation(
        TraceWriter(capture_environment, 0), "session", 1
    ).install()
    lifecycle_path = capture_environment / "ranks" / "rank-000.lifecycle.json"
    instrumentation.mark_process_started()
    active = json.loads(lifecycle_path.read_text(encoding="utf-8"))

    instrumentation.uninstall()
    exited = json.loads(lifecycle_path.read_text(encoding="utf-8"))

    assert active["state"] == "active"
    assert exited["state"] == "exited"
    assert exited["rank"] == 0
    assert exited["world_size"] == 2
    assert exited["pid"] == active["pid"]
    assert exited["monotonic_ns"] >= active["monotonic_ns"]
    assert not (capture_environment / "ranks" / "rank-000.jsonl").read_text(encoding="utf-8")
