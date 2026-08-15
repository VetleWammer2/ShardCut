from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from shardcut.codegen.python import CodegenConfig, render_reproducer
from shardcut.ir.models import DistributedProgram
from shardcut.predicates.compare import compare_predicates
from shardcut.predicates.derive import derive_failure_predicate, normalize_exception
from shardcut.predicates.models import (
    FailureCategory,
    FailurePredicate,
    NormalizedException,
)
from shardcut.runner.base import Outcome, RankTraceEvent, RunnerConfig, RunResult
from shardcut.runner.process import ManagedProcess
from shardcut.util.ports import reserve_local_port

_TRACE_NAME = re.compile(r"rank-(\d{3})\.jsonl\Z")
_MAX_TRACE_BYTES = 2 * 1024 * 1024
_MAX_TRACE_EVENTS = 10_000
_DTYPE_BYTES = {
    "torch.bool": 1,
    "torch.uint8": 1,
    "torch.int8": 1,
    "torch.int16": 2,
    "torch.float16": 2,
    "torch.bfloat16": 2,
    "torch.int32": 4,
    "torch.float32": 4,
    "torch.complex64": 8,
    "torch.int64": 8,
    "torch.float64": 8,
    "torch.complex128": 16,
}


class RunnerEnvironmentError(RuntimeError):
    """Raised for a backend that cannot run in the current environment."""


@dataclass(frozen=True, slots=True)
class _Marker(RankTraceEvent):
    @classmethod
    def from_mapping(cls, value: Mapping[str, Any], expected_rank: int) -> _Marker:
        rank = value.get("rank")
        phase = value.get("phase")
        if rank != expected_rank or not isinstance(phase, str):
            raise ValueError("marker rank or phase is invalid")
        raw_sequence = value.get("sequence")
        if raw_sequence is not None and (
            not isinstance(raw_sequence, int) or isinstance(raw_sequence, bool)
        ):
            raise ValueError("marker sequence is invalid")
        raw_operation = value.get("operation")
        if raw_operation is not None and not isinstance(raw_operation, str):
            raise ValueError("marker operation is invalid")
        raw_specs = value.get("tensor_specs", [])
        if not isinstance(raw_specs, list):
            raise ValueError("marker tensor_specs is invalid")
        specs: list[tuple[tuple[int, ...], str]] = []
        for raw_spec in raw_specs:
            if not isinstance(raw_spec, Mapping):
                raise ValueError("marker tensor spec is invalid")
            raw_shape = raw_spec.get("shape")
            dtype = raw_spec.get("dtype")
            if not isinstance(raw_shape, list) or not isinstance(dtype, str):
                raise ValueError("marker tensor shape or dtype is invalid")
            if any(
                not isinstance(item, int) or isinstance(item, bool) or item < 0
                for item in raw_shape
            ):
                raise ValueError("marker tensor dimension is invalid")
            specs.append((tuple(raw_shape), dtype))
        return cls(
            rank=rank,
            phase=phase,
            sequence=raw_sequence,
            operation=raw_operation,
            tensor_specs=tuple(specs),
            reduce_op=_optional_string(value.get("reduce_op")),
            source_rank=_optional_int(value.get("source_rank")),
            error_type=_optional_string(value.get("error_type")),
            error_message=_optional_string(value.get("error_message")),
        )


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("marker field must be a string or null")
    return value


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("marker field must be an integer or null")
    return value


def _read_markers(trace_directory: Path) -> dict[int, tuple[_Marker, ...]]:
    result: dict[int, tuple[_Marker, ...]] = {}
    if not trace_directory.is_dir():
        return result
    for path in trace_directory.iterdir():
        match = _TRACE_NAME.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        rank = int(match.group(1))
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _MAX_TRACE_BYTES:
            raise ValueError(f"candidate rank trace exceeds {_MAX_TRACE_BYTES} bytes")
        markers: list[_Marker] = []
        with path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                if index >= _MAX_TRACE_EVENTS:
                    raise ValueError("candidate rank trace contains too many events")
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    # A killed worker can leave only its last append incomplete.
                    if not line.endswith("\n"):
                        break
                    raise
                if not isinstance(value, Mapping):
                    raise ValueError("candidate marker must be a JSON object")
                markers.append(_Marker.from_mapping(value, rank))
        result[rank] = tuple(markers)
    return result


def _all_started(markers: Mapping[int, tuple[_Marker, ...]], world_size: int) -> bool:
    return set(markers) == set(range(world_size)) and all(
        any(marker.phase == "rank_start" for marker in markers[rank]) for rank in range(world_size)
    )


def _begins_at(
    markers: Mapping[int, tuple[_Marker, ...]], sequence: int | None
) -> dict[int, _Marker]:
    if sequence is None:
        return {}
    return {
        rank: marker
        for rank, stream in markers.items()
        for marker in stream
        if marker.phase == "begin" and marker.sequence == sequence
    }


def _observed_exception(
    markers: Mapping[int, tuple[_Marker, ...]],
) -> FailurePredicate | None:
    errors: list[tuple[_Marker, NormalizedException]] = []
    for stream in markers.values():
        for marker in stream:
            if (
                marker.phase == "error"
                and marker.error_type is not None
                and marker.error_message is not None
            ):
                errors.append(
                    (
                        marker,
                        normalize_exception(marker.error_type, marker.error_message),
                    )
                )
    if not errors:
        return None
    signature, _ = Counter(item[1] for item in errors).most_common(1)[0]
    matching = [marker for marker, normalized in errors if normalized == signature]
    operations = tuple(
        dict.fromkeys(marker.operation for marker in matching if marker.operation is not None)
    )
    if len(operations) == 1 and len(matching) > 1:
        operations = (operations[0], operations[0])
    return FailurePredicate(
        category=FailureCategory.DISTRIBUTED_EXCEPTION,
        sequence=min(
            (marker.sequence for marker in matching if marker.sequence is not None),
            default=None,
        ),
        involved_rank_classes=tuple(f"error-{index}" for index in range(len(operations))),
        observed_operations=operations,
        normalized_error=signature,
    )


def _marker_metadata(marker: _Marker, field: str) -> object:
    if field == "tensor_count":
        return len(marker.tensor_specs)
    if field == "shape":
        return [list(shape) for shape, _dtype in marker.tensor_specs]
    if field == "dtype":
        return [dtype for _shape, dtype in marker.tensor_specs]
    if field == "source_rank":
        return marker.source_rank
    if field == "reduce_op":
        return marker.reduce_op
    raise AssertionError(f"unknown marker metadata field {field}")


def predicate_from_markers(
    markers: Mapping[int, tuple[_Marker, ...]],
    *,
    world_size: int,
    sequence: int | None,
    expected_category: FailureCategory | None = None,
    structural_hint: FailurePredicate | None = None,
) -> FailurePredicate | None:
    """Derive observed structural evidence from standalone repro markers."""

    if not _all_started(markers, world_size):
        return None
    if expected_category is FailureCategory.DISTRIBUTED_EXCEPTION:
        return _observed_exception(markers)
    begins = _begins_at(markers, sequence)
    if begins and len(begins) < world_size:
        missing = set(range(world_size)).difference(begins)
        if any(
            any(marker.phase == "rank_complete" for marker in markers[rank]) for rank in missing
        ):
            observations: list[str] = []
            for rank in range(world_size):
                operation = begins[rank].operation if rank in begins else "<missing>"
                assert operation is not None
                if operation not in observations:
                    observations.append(operation)
            return FailurePredicate(
                category=FailureCategory.MISSING_COLLECTIVE,
                sequence=sequence,
                involved_rank_classes=tuple(f"class-{index}" for index in range(len(observations))),
                observed_operations=tuple(observations),
            )
    if (
        structural_hint is not None
        and structural_hint.category is FailureCategory.MISSING_COLLECTIVE
        and structural_hint.sequence == sequence
        and len(begins) == world_size
    ):
        # A rank that omits an operation and continues shifts every later local
        # sequence left by one. At the omitted frontier all ranks therefore
        # begin, but the candidate's one-deletion alignment (derived from its
        # complete symbolic streams) identifies this as an omission rather than
        # a plain order mismatch. Runtime markers must still match that hint.
        operations = tuple(
            dict.fromkeys(
                marker.operation for marker in begins.values() if marker.operation is not None
            )
        )
        if len(operations) > 1 and tuple(sorted(operations)) == tuple(
            sorted(structural_hint.observed_operations)
        ):
            return FailurePredicate(
                category=FailureCategory.MISSING_COLLECTIVE,
                sequence=sequence,
                involved_rank_classes=tuple(f"class-{index}" for index in range(len(operations))),
                observed_operations=operations,
            )
    if len(begins) == world_size:
        observed_kinds = tuple(dict.fromkeys(marker.operation for marker in begins.values()))
        if None not in observed_kinds and len(observed_kinds) > 1:
            operation_names = tuple(str(item) for item in observed_kinds)
            return FailurePredicate(
                category=FailureCategory.COLLECTIVE_KIND_MISMATCH,
                sequence=sequence,
                involved_rank_classes=tuple(
                    f"class-{index}" for index in range(len(operation_names))
                ),
                observed_operations=operation_names,
            )
        contracts = tuple(
            dict.fromkeys(
                (marker.tensor_specs, marker.reduce_op, marker.source_rank)
                for marker in begins.values()
            )
        )
        if len(contracts) > 1:
            fields: list[str] = []
            values: list[tuple[str, tuple[str, ...]]] = []
            for field in ("tensor_count", "shape", "dtype", "source_rank", "reduce_op"):
                rendered = tuple(
                    dict.fromkeys(
                        json.dumps(
                            _marker_metadata(marker, field),
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        for marker in begins.values()
                    )
                )
                if len(rendered) > 1:
                    fields.append(field)
                    values.append((field, rendered))
            operation = next(iter(begins.values())).operation
            if operation is None:
                return None
            return FailurePredicate(
                category=FailureCategory.COLLECTIVE_METADATA_MISMATCH,
                sequence=sequence,
                involved_rank_classes=tuple(f"class-{index}" for index in range(len(contracts))),
                observed_operations=tuple(operation for _ in contracts),
                metadata_differences=tuple(fields),
                metadata_values=tuple(values),
            )
    return _observed_exception(markers)


class TorchDistributedRunner:
    """Execute generated symbolic programs in isolated local rank processes."""

    def __init__(
        self,
        expected_predicate: FailurePredicate,
        config: RunnerConfig,
    ) -> None:
        self.expected_predicate = expected_predicate
        self.config = config
        self._validate_environment()

    def _validate_environment(self) -> None:
        if not torch.distributed.is_available():
            raise RunnerEnvironmentError("torch.distributed is unavailable")
        if self.config.backend == "gloo" and not torch.distributed.is_gloo_available():
            raise RunnerEnvironmentError("PyTorch was built without Gloo")
        if self.config.backend == "nccl":
            if not torch.distributed.is_nccl_available():
                raise RunnerEnvironmentError("PyTorch was built without NCCL")
            if not torch.cuda.is_available():
                raise RunnerEnvironmentError("NCCL requires visible CUDA devices")

    def run(self, candidate: DistributedProgram) -> RunResult:
        candidate.require_complete()
        allocation_bytes = 0
        for rank_program in candidate.ranks.values():
            for operation in rank_program.operations:
                for spec in operation.tensor_specs:
                    dtype = spec.dtype if spec.dtype.startswith("torch.") else f"torch.{spec.dtype}"
                    item_size = _DTYPE_BYTES.get(dtype)
                    if item_size is None:
                        return RunResult(
                            outcome=Outcome.INCONCLUSIVE,
                            reason=f"candidate uses unsupported dtype {spec.dtype!r}",
                        )
                    allocation_bytes += spec.numel * item_size
                    if allocation_bytes > self.config.max_candidate_tensor_bytes:
                        return RunResult(
                            outcome=Outcome.INCONCLUSIVE,
                            reason=(
                                "candidate tensor allocation estimate "
                                f"{allocation_bytes} exceeds the configured "
                                f"{self.config.max_candidate_tensor_bytes}-byte limit"
                            ),
                        )
        if self.config.backend == "nccl" and torch.cuda.device_count() < candidate.world_size:
            return RunResult(
                outcome=Outcome.INCONCLUSIVE,
                reason=(
                    f"candidate requires {candidate.world_size} GPUs but only "
                    f"{torch.cuda.device_count()} are visible"
                ),
            )
        static_predicate = derive_failure_predicate(candidate)
        render_predicate = static_predicate or self.expected_predicate
        probe_sequence = render_predicate.sequence
        temporary = Path(tempfile.mkdtemp(prefix="shardcut-candidate-"))
        trace_directory = temporary / "traces"
        trace_directory.mkdir()
        script = temporary / "candidate.py"
        script.write_text(
            render_reproducer(
                candidate,
                incident_id="candidate",
                predicate=render_predicate,
                config=CodegenConfig(
                    backend=self.config.backend,
                    process_group_timeout_seconds=max(
                        1, min(3600, int(self.config.timeout_seconds))
                    ),
                ),
            ),
            encoding="utf-8",
            newline="\n",
        )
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
        if os.name == "nt":
            # Some official CPU wheels omit libuv; this is a PyTorch-supported
            # rendezvous fallback and remains scoped to the candidate process.
            environment["USE_LIBUV"] = "0"
        port = reserve_local_port()
        environment["MASTER_ADDR"] = "127.0.0.1"
        environment["MASTER_PORT"] = str(port)
        command = [
            self.config.python_executable,
            "-m",
            "shardcut.runner.worker_launcher",
            "--world-size",
            str(candidate.world_size),
            "--script",
            str(script),
        ]
        started = time.monotonic()
        observed: FailurePredicate | None = None
        reproduced_evidence = False
        hard_timeout = False
        marker_error: str | None = None
        process_result = None
        last_markers: dict[int, tuple[_Marker, ...]] = {}
        try:
            with ManagedProcess(
                command,
                cwd=temporary,
                env=environment,
                max_output_bytes=self.config.max_output_bytes,
            ) as process:
                deadline = started + self.config.timeout_seconds
                while process.poll() is None:
                    try:
                        markers = _read_markers(trace_directory)
                    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
                        marker_error = str(error)
                        break
                    last_markers = markers
                    observed_now = predicate_from_markers(
                        markers,
                        world_size=candidate.world_size,
                        sequence=probe_sequence,
                        expected_category=self.expected_predicate.category,
                        structural_hint=static_predicate,
                    )
                    if observed_now is not None:
                        observed = observed_now
                        reproduced_evidence = compare_predicates(self.expected_predicate, observed)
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
                    world_size=candidate.world_size,
                    sequence=probe_sequence,
                    expected_category=self.expected_predicate.category,
                    structural_hint=static_predicate,
                )
            if observed is not None:
                reproduced_evidence = compare_predicates(self.expected_predicate, observed)

            if marker_error is not None:
                outcome = Outcome.INCONCLUSIVE
                reason = f"candidate trace could not be parsed: {marker_error}"
            elif reproduced_evidence:
                outcome = Outcome.REPRODUCED
                reason = "executed candidate emitted the expected structural evidence"
            elif observed is not None:
                outcome = Outcome.NOT_REPRODUCED
                reason = "candidate emitted a different supported structural predicate"
            elif process_result.exit_code == 0:
                outcome = Outcome.NOT_REPRODUCED
                reason = "candidate completed successfully without the expected predicate"
            elif not _all_started(final_markers, candidate.world_size):
                outcome = Outcome.INCONCLUSIVE
                reason = "workers failed before process-group initialization completed"
            elif hard_timeout:
                outcome = Outcome.INCONCLUSIVE
                reason = "candidate timed out without sufficient structural evidence"
            else:
                outcome = Outcome.INCONCLUSIVE
                reason = "candidate failed with an unrelated or unsupported error"
            kept_path = temporary if self.config.keep_temporary else None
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
                temporary_directory=kept_path,
            )
        finally:
            if not self.config.keep_temporary:
                shutil.rmtree(temporary, ignore_errors=True)


__all__ = ["RunnerEnvironmentError", "TorchDistributedRunner"]
