from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from shardcut.codegen.templates import REPRO_PREAMBLE, TEST_REPRO_TEMPLATE
from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    TensorSpec,
)
from shardcut.predicates.models import FailurePredicate

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_DTYPES = {
    "bool",
    "uint8",
    "int8",
    "int16",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
    "bfloat16",
    "complex64",
    "complex128",
}
_REDUCE_OPS = {"SUM", "PRODUCT", "MIN", "MAX", "BAND", "BOR", "BXOR", "AVG"}


class CodegenError(ValueError):
    """Raised when a symbolic program cannot be represented safely."""


@dataclass(frozen=True, slots=True)
class CodegenConfig:
    backend: str = "gloo"
    process_group_timeout_seconds: int = 10

    def __post_init__(self) -> None:
        if self.backend not in {"gloo", "nccl"}:
            raise CodegenError(f"unsupported backend: {self.backend}")
        if not 1 <= self.process_group_timeout_seconds <= 3600:
            raise CodegenError("process-group timeout must be between 1 and 3600 seconds")


def _dtype_expression(dtype: str) -> str:
    name = dtype.removeprefix("torch.")
    if name not in _DTYPES:
        raise CodegenError(f"unsupported tensor dtype: {dtype!r}")
    return f"torch.{name}"


def _shape_expression(shape: tuple[int, ...]) -> str:
    if not shape:
        return "()"
    if len(shape) == 1:
        return f"({shape[0]},)"
    return repr(tuple(shape))


def _tensor_line(name: str, spec: TensorSpec) -> str:
    return (
        f"    {name} = torch.zeros({_shape_expression(spec.shape)}, "
        f"dtype={_dtype_expression(spec.dtype)}, device=device, "
        f"requires_grad={spec.requires_grad!r})"
    )


def _metadata(operation: CollectiveOperation) -> dict[str, Any]:
    return {
        "async_op": operation.async_op,
        "tensor_specs": [
            {"shape": list(spec.shape), "dtype": spec.dtype} for spec in operation.tensor_specs
        ],
        "reduce_op": operation.reduce_op,
        "source_rank": operation.source_rank,
    }


def _require_tensors(operation: CollectiveOperation, count: int) -> None:
    if len(operation.tensor_specs) != count:
        raise CodegenError(
            f"{operation.kind.value} requires {count} tensor spec(s), "
            f"got {len(operation.tensor_specs)}"
        )


def _operation_lines(operation: CollectiveOperation, index: int) -> list[str]:
    names = [
        f"tensor_{index}_{tensor_index}" for tensor_index in range(len(operation.tensor_specs))
    ]
    lines = [
        _tensor_line(name, spec) for name, spec in zip(names, operation.tensor_specs, strict=True)
    ]
    metadata = repr(_metadata(operation))
    async_argument = f", async_op={operation.async_op!r}"
    kind = operation.kind
    if kind is CollectiveKind.BARRIER:
        _require_tensors(operation, 0)
        call = f"dist.barrier(async_op={operation.async_op!r})"
    elif kind is CollectiveKind.ALL_REDUCE:
        _require_tensors(operation, 1)
        reduce_name = operation.reduce_op or "SUM"
        if reduce_name not in _REDUCE_OPS:
            raise CodegenError(f"unsupported reduction operation: {reduce_name!r}")
        call = f"dist.all_reduce({names[0]}, op=dist.ReduceOp.{reduce_name}{async_argument})"
    elif kind is CollectiveKind.BROADCAST:
        _require_tensors(operation, 1)
        if operation.source_rank is None:
            raise CodegenError("broadcast operation is missing source_rank")
        call = f"dist.broadcast({names[0]}, src={operation.source_rank}{async_argument})"
    elif kind is CollectiveKind.ALL_GATHER_INTO_TENSOR:
        _require_tensors(operation, 2)
        call = f"dist.all_gather_into_tensor({names[0]}, {names[1]}{async_argument})"
    elif kind is CollectiveKind.REDUCE_SCATTER_TENSOR:
        _require_tensors(operation, 2)
        reduce_name = operation.reduce_op or "SUM"
        if reduce_name not in _REDUCE_OPS:
            raise CodegenError(f"unsupported reduction operation: {reduce_name!r}")
        call = (
            f"dist.reduce_scatter_tensor({names[0]}, {names[1]}, "
            f"op=dist.ReduceOp.{reduce_name}{async_argument})"
        )
    else:  # pragma: no cover - enum exhaustiveness guard
        raise CodegenError(f"unsupported collective kind: {kind}")
    lines.append(f"    _invoke({operation.sequence}, {kind.value!r}, {metadata}, lambda: {call})")
    return lines


def _rank_function(execution_rank: int, operations: tuple[CollectiveOperation, ...]) -> str:
    lines = [f"def _run_rank_{execution_rank}(device: torch.device) -> None:"]
    if not operations:
        lines.append("    return")
    for index, operation in enumerate(operations):
        lines.extend(_operation_lines(operation, index))
    return "\n".join(lines)


def render_reproducer(
    program: DistributedProgram,
    *,
    incident_id: str,
    predicate: FailurePredicate,
    config: CodegenConfig | None = None,
) -> str:
    config = config or CodegenConfig()
    if _SAFE_ID.fullmatch(incident_id) is None:
        raise CodegenError("incident ID contains unsafe characters")
    program.require_complete()
    functions = [
        _rank_function(rank, program.ranks[rank].operations) for rank in range(program.world_size)
    ]
    branch_lines: list[str] = []
    for rank in range(program.world_size):
        keyword = "if" if rank == 0 else "elif"
        branch_lines.append(f"        {keyword} rank == {rank}:")
        branch_lines.append(f"            _run_rank_{rank}(device)")
    branch_lines.extend(
        [
            "        else:",
            '            raise RuntimeError(f"unexpected execution rank {rank}")',
        ]
    )
    branch_block = "\n".join(branch_lines)
    category = predicate.category.value
    sequence = "none" if predicate.sequence is None else str(predicate.sequence)
    header = (
        f"# Generated by ShardCut 0.1 from incident {incident_id}.\n"
        f"# Predicate: {category} at sequence {sequence}.\n"
    )
    main = f"""\n\ndef main() -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = os.environ.get("SHARDCUT_REPRO_BACKEND", {config.backend!r})
    if backend not in {{"gloo", "nccl"}}:
        raise RuntimeError(f"unsupported reproduction backend: {{backend}}")
    if backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL reproduction requested but CUDA is unavailable")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    torch.manual_seed(0)
    dist.init_process_group(
        backend=backend,
        timeout=timedelta(seconds={config.process_group_timeout_seconds}),
    )
    _marker("rank_start", backend=backend)
    try:
{branch_block}
        _marker("rank_complete")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
"""
    return header + REPRO_PREAMBLE + "\n\n".join(functions) + main


def render_test_repro() -> str:
    return TEST_REPRO_TEMPLATE


__all__ = [
    "CodegenConfig",
    "CodegenError",
    "render_reproducer",
    "render_test_repro",
]
