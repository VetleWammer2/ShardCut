from __future__ import annotations

REPRO_PREAMBLE = """from __future__ import annotations

import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable, TypeVar

import torch
import torch.distributed as dist


T = TypeVar("T")
_EVENT_PREFIX = "SHARDCUT_REPRO_EVENT "


def _marker(phase: str, **fields: Any) -> None:
    record = {
        "schema_version": 1,
        "phase": phase,
        "rank": int(os.environ.get("RANK", "-1")),
        "monotonic_ns": time.monotonic_ns(),
        **fields,
    }
    line = json.dumps(record, sort_keys=True, separators=(",", ":"))
    print(_EVENT_PREFIX + line, file=sys.stderr, flush=True)
    trace_directory = os.environ.get("SHARDCUT_REPRO_TRACE_DIR")
    if trace_directory:
        path = Path(trace_directory) / f"rank-{record['rank']:03d}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\\n") as handle:
            handle.write(line + "\\n")
            handle.flush()
            if phase in {"begin", "error", "rank_start", "rank_complete"}:
                os.fsync(handle.fileno())


def _invoke(
    sequence: int,
    operation: str,
    metadata: dict[str, Any],
    call: Callable[[], T],
) -> T:
    _marker("begin", sequence=sequence, operation=operation, **metadata)
    try:
        result = call()
    except BaseException as error:
        _marker(
            "error",
            sequence=sequence,
            operation=operation,
            error_type=type(error).__name__,
            error_message=str(error)[:16384],
            **metadata,
        )
        raise
    _marker(
        "return",
        sequence=sequence,
        operation=operation,
        completion_observed=not metadata["async_op"],
        **metadata,
    )
    return result

"""


TEST_REPRO_TEMPLATE = """from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
_TRACE_NAME = re.compile(r"rank-(\\d{3})\\.jsonl\\Z")
_MAX_TRACE_FILES = 8
_MAX_TRACE_BYTES = 2 * 1024 * 1024
_MAX_TRACE_LINE_BYTES = 64 * 1024
_MAX_TRACE_EVENTS = 10_000
_MAX_PROOF_BYTES = 2 * 1024 * 1024
_MAX_REPRO_BYTES = 16 * 1024 * 1024
_MAX_SEQUENCE = 1_000_000
_MAX_MONOTONIC_NS = 2**63 - 1
_MAX_TENSOR_DIMENSIONS = 64
_MAX_TENSOR_DIMENSION = 2**63 - 1
_MAX_DTYPE_LENGTH = 128
_MAX_ERROR_TYPE_LENGTH = 512
_MAX_ERROR_MESSAGE_LENGTH = 16_384
_FAILURE_CATEGORIES = {
    "MISSING_COLLECTIVE",
    "COLLECTIVE_KIND_MISMATCH",
    "COLLECTIVE_METADATA_MISMATCH",
    "DISTRIBUTED_EXCEPTION",
}
_PHASES = {"rank_start", "begin", "return", "error", "rank_complete"}
_OPERATIONS = {
    "all_reduce",
    "broadcast",
    "barrier",
    "all_gather_into_tensor",
    "reduce_scatter_tensor",
}
_TENSOR_COUNTS = {
    "all_reduce": 1,
    "broadcast": 1,
    "barrier": 0,
    "all_gather_into_tensor": 2,
    "reduce_scatter_tensor": 2,
}
_REDUCE_OPERATIONS = {"SUM", "PRODUCT", "MIN", "MAX", "BAND", "BOR", "BXOR", "AVG"}
_COMMON_MARKER_FIELDS = {"schema_version", "phase", "rank", "monotonic_ns"}
_COLLECTIVE_MARKER_FIELDS = _COMMON_MARKER_FIELDS | {
    "sequence",
    "operation",
    "async_op",
    "tensor_specs",
    "reduce_op",
    "source_rank",
}
_MISSING = object()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON input contains duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"JSON input contains non-finite JSON value {value}")


def _string_array(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"proof {name} must be an array of strings")
    return value


def _validate_predicate(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("proof reduced_predicate must be an object")
    category = value.get("category")
    if not isinstance(category, str) or category not in _FAILURE_CATEGORIES:
        raise ValueError("proof predicate category is unsupported")
    if "sequence" not in value:
        raise ValueError("proof predicate is missing sequence")
    sequence = value["sequence"]
    if sequence is not None and (
        not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0
    ):
        raise ValueError("proof predicate sequence must be a non-negative integer or null")
    _string_array(value.get("observed_operations", []), "observed_operations")
    differences = _string_array(
        value.get("metadata_differences", []), "metadata_differences"
    )
    if category == "COLLECTIVE_METADATA_MISMATCH" and not differences:
        raise ValueError("metadata mismatch proof is missing metadata_differences")
    normalized_error = value.get("normalized_error")
    if category == "DISTRIBUTED_EXCEPTION":
        if not isinstance(normalized_error, dict) or not isinstance(
            normalized_error.get("error_type"), str
        ) or not isinstance(normalized_error.get("message"), str):
            raise ValueError("distributed exception proof has an invalid normalized_error")
    elif normalized_error is not None:
        raise ValueError("only a distributed exception proof may contain normalized_error")
    return value


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("repro.py must be a regular non-symlink file")
    digest = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while chunk := handle.read(64 * 1024):
            total_bytes += len(chunk)
            if total_bytes > _MAX_REPRO_BYTES:
                raise ValueError(f"repro.py exceeds {_MAX_REPRO_BYTES} bytes")
            digest.update(chunk)
    return digest.hexdigest()


def _verification_policy(proof: dict[str, Any]) -> tuple[int, int]:
    raw_attempts = proof.get("verification_attempts", _MISSING)
    raw_count = proof.get("verification_attempt_count", _MISSING)
    if raw_count is _MISSING:
        if raw_attempts is _MISSING:
            attempt_count = 1
        elif isinstance(raw_attempts, list) and raw_attempts:
            attempt_count = len(raw_attempts)
        else:
            raise ValueError("legacy proof verification_attempts must be a non-empty array")
    else:
        if (
            not isinstance(raw_count, int)
            or isinstance(raw_count, bool)
            or raw_count < 1
        ):
            raise ValueError("proof verification_attempt_count must be a positive integer")
        attempt_count = raw_count
        if raw_attempts is not _MISSING and (
            not isinstance(raw_attempts, list) or len(raw_attempts) != attempt_count
        ):
            raise ValueError(
                "proof verification_attempt_count disagrees with verification_attempts"
            )

    raw_required = proof.get("required_successful_reproductions", _MISSING)
    if raw_required is _MISSING:
        # Early schema-v1 bundles ran the standalone test once.  Missing policy
        # fields therefore mean all attempts configured for this invocation.
        return attempt_count, attempt_count
    if (
        not isinstance(raw_required, int)
        or isinstance(raw_required, bool)
        or not 1 <= raw_required <= attempt_count
    ):
        raise ValueError(
            "proof required_successful_reproductions must be an integer between 1 "
            "and verification_attempt_count"
        )
    return attempt_count, raw_required


def _load_proof(
    path: Path, repro_path: Path
) -> tuple[dict[str, Any], int, str, float, int, int]:
    if path.is_symlink() or not path.is_file():
        raise ValueError("proof.json must be a regular non-symlink file")
    with path.open("rb") as handle:
        payload = handle.read(_MAX_PROOF_BYTES + 1)
    if len(payload) > _MAX_PROOF_BYTES:
        raise ValueError(f"proof.json exceeds {_MAX_PROOF_BYTES} bytes")
    try:
        proof = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("proof.json is not valid UTF-8 JSON") from error
    if not isinstance(proof, dict):
        raise ValueError("proof.json must contain a JSON object")
    if proof.get("schema_version") != 1:
        raise ValueError("proof.json uses an unsupported schema version")
    expected = _validate_predicate(proof.get("reduced_predicate"))
    world_size = proof.get("reduced_world_size")
    if (
        not isinstance(world_size, int)
        or isinstance(world_size, bool)
        or not 2 <= world_size <= 8
    ):
        raise ValueError("proof reduced_world_size must be an integer between 2 and 8")
    backend = proof.get("backend_used")
    if not isinstance(backend, str) or backend not in {"gloo", "nccl"}:
        raise ValueError("proof backend_used must be gloo or nccl")
    raw_timeout = proof.get("candidate_timeout_seconds", 15.0)
    if not isinstance(raw_timeout, int | float) or isinstance(raw_timeout, bool):
        raise ValueError("proof candidate_timeout_seconds must be numeric")
    timeout = float(raw_timeout)
    if not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise ValueError("proof candidate_timeout_seconds must be finite and in (0, 3600]")
    hashes = proof.get("generated_file_hashes")
    if not isinstance(hashes, dict):
        raise ValueError("proof generated_file_hashes must be an object")
    expected_hash = hashes.get("repro.py")
    if not isinstance(expected_hash, str) or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
        raise ValueError("proof repro.py hash must be a lowercase SHA-256 digest")
    if _sha256(repro_path) != expected_hash:
        raise ValueError("repro.py does not match the SHA-256 digest in proof.json")
    attempt_count, required = _verification_policy(proof)
    return expected, world_size, backend, timeout, attempt_count, required


def _terminate_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        taskkill = Path(os.environ.get("SYSTEMROOT", r"C:\\Windows")) / "System32" / "taskkill.exe"
        subprocess.run(
            [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def _force_kill_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        _terminate_tree(process)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.poll() is None:
        process.kill()


def _reap_processes(processes: list[subprocess.Popen[str]]) -> None:
    for process in processes:
        _terminate_tree(process)
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _force_kill_tree(process)
            process.wait(timeout=5)


def _bounded_integer(value: object, name: str, maximum: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not 0 <= value <= maximum
    ):
        raise ValueError(f"candidate marker {name} must be an integer in [0, {maximum}]")
    return value


def _bounded_string(
    value: object, name: str, maximum: int, *, allow_empty: bool = False
) -> str:
    if (
        not isinstance(value, str)
        or (not allow_empty and not value)
        or len(value) > maximum
        or "\\x00" in value
    ):
        qualifier = "possibly empty" if allow_empty else "non-empty"
        raise ValueError(
            f"candidate marker {name} must be a {qualifier} string of at most {maximum} characters"
        )
    return value


def _validate_tensor_spec(value: object) -> None:
    if not isinstance(value, dict) or set(value) != {"shape", "dtype"}:
        raise ValueError("candidate marker tensor spec requires exactly shape and dtype")
    shape = value["shape"]
    if not isinstance(shape, list) or len(shape) > _MAX_TENSOR_DIMENSIONS:
        raise ValueError(
            f"candidate marker tensor shape must have at most {_MAX_TENSOR_DIMENSIONS} dimensions"
        )
    for dimension in shape:
        _bounded_integer(dimension, "tensor dimension", _MAX_TENSOR_DIMENSION)
    _bounded_string(value["dtype"], "tensor dtype", _MAX_DTYPE_LENGTH)


def _validate_marker(value: object, expected_rank: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("candidate trace event must be a JSON object")
    schema_version = value.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != 1
    ):
        raise ValueError("candidate marker uses an unsupported schema version")
    rank = _bounded_integer(value.get("rank"), "rank", _MAX_TRACE_FILES - 1)
    if rank != expected_rank:
        raise ValueError(
            f"candidate marker rank {rank} does not match trace filename rank {expected_rank}"
        )
    phase = value.get("phase")
    if not isinstance(phase, str) or phase not in _PHASES:
        raise ValueError("candidate marker phase is unsupported")
    _bounded_integer(value.get("monotonic_ns"), "monotonic_ns", _MAX_MONOTONIC_NS)

    if phase == "rank_start":
        expected_fields = _COMMON_MARKER_FIELDS | {"backend"}
    elif phase == "rank_complete":
        expected_fields = _COMMON_MARKER_FIELDS
    elif phase == "return":
        expected_fields = _COLLECTIVE_MARKER_FIELDS | {"completion_observed"}
    elif phase == "error":
        expected_fields = _COLLECTIVE_MARKER_FIELDS | {"error_type", "error_message"}
    else:
        expected_fields = _COLLECTIVE_MARKER_FIELDS
    if set(value) != expected_fields:
        missing = sorted(expected_fields.difference(value))
        unexpected = sorted(set(value).difference(expected_fields))
        raise ValueError(
            f"candidate marker fields are invalid for phase {phase}: "
            f"missing={missing}, unexpected={unexpected}"
        )

    if phase == "rank_start":
        backend = value["backend"]
        if not isinstance(backend, str) or backend not in {"gloo", "nccl"}:
            raise ValueError("candidate marker backend must be gloo or nccl")
        return value
    if phase == "rank_complete":
        return value

    _bounded_integer(value["sequence"], "sequence", _MAX_SEQUENCE)
    operation = value["operation"]
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise ValueError("candidate marker operation is unsupported")
    async_op = value["async_op"]
    if not isinstance(async_op, bool):
        raise ValueError("candidate marker async_op must be boolean")
    tensor_specs = value["tensor_specs"]
    expected_tensor_count = _TENSOR_COUNTS[operation]
    if not isinstance(tensor_specs, list) or len(tensor_specs) != expected_tensor_count:
        raise ValueError(
            f"candidate marker {operation} requires {expected_tensor_count} tensor specs"
        )
    for tensor_spec in tensor_specs:
        _validate_tensor_spec(tensor_spec)

    reduce_op = value["reduce_op"]
    if operation in {"all_reduce", "reduce_scatter_tensor"}:
        if reduce_op is not None and (
            not isinstance(reduce_op, str) or reduce_op not in _REDUCE_OPERATIONS
        ):
            raise ValueError("candidate marker reduction operation is unsupported")
    elif reduce_op is not None:
        raise ValueError(f"candidate marker {operation} must not contain a reduction operation")

    source_rank = value["source_rank"]
    if operation == "broadcast":
        _bounded_integer(source_rank, "source_rank", _MAX_TRACE_FILES - 1)
    elif source_rank is not None:
        raise ValueError(f"candidate marker {operation} must not contain source_rank")

    if phase == "return":
        completion_observed = value["completion_observed"]
        if not isinstance(completion_observed, bool) or completion_observed is async_op:
            raise ValueError("candidate marker completion_observed disagrees with async_op")
    elif phase == "error":
        _bounded_string(value["error_type"], "error_type", _MAX_ERROR_TYPE_LENGTH)
        _bounded_string(
            value["error_message"],
            "error_message",
            _MAX_ERROR_MESSAGE_LENGTH,
            allow_empty=True,
        )
    return value


def _events(directory: Path) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}
    if not directory.exists():
        return result
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("candidate trace path is not a regular directory")
    trace_paths: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        match = _TRACE_NAME.fullmatch(path.name)
        if match is None:
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"candidate trace is not a regular file: {path.name}")
        trace_paths.append((int(match.group(1)), path))
    if len(trace_paths) > _MAX_TRACE_FILES:
        raise ValueError(f"candidate emitted more than {_MAX_TRACE_FILES} rank traces")
    for rank, path in sorted(trace_paths):
        if path.stat().st_size > _MAX_TRACE_BYTES:
            raise ValueError(f"candidate rank trace exceeds {_MAX_TRACE_BYTES} bytes")
        records: list[dict[str, Any]] = []
        total_bytes = 0
        with path.open("rb") as handle:
            for index in range(_MAX_TRACE_EVENTS + 1):
                raw_line = handle.readline(_MAX_TRACE_LINE_BYTES + 1)
                if not raw_line:
                    break
                if len(raw_line) > _MAX_TRACE_LINE_BYTES:
                    raise ValueError(
                        f"candidate rank trace line exceeds {_MAX_TRACE_LINE_BYTES} bytes"
                    )
                total_bytes += len(raw_line)
                if total_bytes > _MAX_TRACE_BYTES:
                    raise ValueError(f"candidate rank trace exceeds {_MAX_TRACE_BYTES} bytes")
                if index >= _MAX_TRACE_EVENTS:
                    raise ValueError(
                        f"candidate rank trace contains more than {_MAX_TRACE_EVENTS} events"
                    )
                terminated = raw_line.endswith(b"\\n")
                try:
                    value = json.loads(
                        raw_line.decode("utf-8"),
                        object_pairs_hook=_unique_object,
                        parse_constant=_reject_constant,
                    )
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    # A killed worker can leave only its final append incomplete.
                    if not terminated:
                        break
                    raise ValueError(
                        f"candidate rank trace contains an invalid event at line {index + 1}"
                    ) from error
                records.append(_validate_marker(value, rank))
        result[rank] = records
    return result


def _reserve_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _contract(event: dict[str, Any]) -> tuple[Any, ...]:
    tensors = tuple(
        (tuple(item.get("shape", [])), item.get("dtype"))
        for item in event.get("tensor_specs", [])
    )
    return (tensors, event.get("reduce_op"), event.get("source_rank"))


def _operation_pattern(values: list[str]) -> tuple[str, ...]:
    return tuple(sorted(values))


def _metadata_fields(events: list[dict[str, Any]]) -> set[str]:
    accessors = {
        "tensor_count": lambda event: len(event.get("tensor_specs", [])),
        "shape": lambda event: [item.get("shape", []) for item in event.get("tensor_specs", [])],
        "dtype": lambda event: [item.get("dtype") for item in event.get("tensor_specs", [])],
        "source_rank": lambda event: event.get("source_rank"),
        "reduce_op": lambda event: event.get("reduce_op"),
    }
    return {
        field
        for field, accessor in accessors.items()
        if len({json.dumps(accessor(event), sort_keys=True) for event in events}) > 1
    }


def _normalize_message(message: str) -> str:
    value = re.sub(
        r"^\\s*(?:\\[\\s*rank\\s*\\d+\\s*\\]|rank\\s*[:=]?\\s*\\d+)\\s*[:\\-]?\\s*",
        "",
        message,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"\\b0x[0-9a-fA-F]+\\b", "<address>", value)
    value = re.sub(
        r"\\b(?:pid|process(?:\\s+id)?)\\s*[:=#]?\\s*\\d+\\b",
        "pid=<pid>",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"\\b\\d{4}-\\d{2}-\\d{2}[T ]\\d{2}:\\d{2}:\\d{2}(?:\\.\\d+)?"
        r"(?:Z|[+-]\\d{2}:?\\d{2})?\\b",
        "<timestamp>",
        value,
    )
    value = re.sub(
        r"\\b(localhost|(?:\\d{1,3}\\.){3}\\d{1,3}|[A-Za-z0-9-]+\\.[A-Za-z0-9.-]+):"
        r"(\\d{2,5})\\b",
        r"\\1:<port>",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"\\bport\\s*[:=]?\\s*\\d+\\b",
        "port=<port>",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(
        r"(?:"
        r"(?:[A-Za-z]:[\\\\/]Users[\\\\/][^\\\\/\\s]+"
        r"[\\\\/]AppData[\\\\/]Local[\\\\/]Temp|"
        r"[A-Za-z]:[\\\\/]tmp|/(?:tmp|var/tmp|private/tmp|run/user|dev/shm))"
        r"(?:[\\\\/][^\\s'\\\";,\\)\\]]+)*"
        r")",
        "<temporary-path>",
        value,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\\s+", " ", value).strip()


def _classify(
    events: dict[int, list[dict[str, Any]]],
    expected: dict[str, Any],
    world_size: int,
    *,
    hard_timeout: bool = False,
    exit_codes: list[int | None] | None = None,
) -> str:
    def negative_outcome() -> str:
        if hard_timeout:
            return "INCONCLUSIVE"
        if exit_codes is not None and any(code is None or code != 0 for code in exit_codes):
            return "INCONCLUSIVE"
        return "NOT_REPRODUCED"

    if set(events) != set(range(world_size)):
        return "INCONCLUSIVE"
    if any(
        not any(item.get("phase") == "rank_start" for item in stream)
        for stream in events.values()
    ):
        return "INCONCLUSIVE"
    category = expected["category"]
    sequence = expected.get("sequence")
    begins = {
        rank: next(
            (
                item
                for item in stream
                if item.get("phase") == "begin" and item.get("sequence") == sequence
            ),
            None,
        )
        for rank, stream in events.items()
    }
    present = [item for item in begins.values() if item is not None]
    if category == "MISSING_COLLECTIVE":
        completed_missing = any(
            begins[rank] is None
            and any(item.get("phase") == "rank_complete" for item in stream)
            for rank, stream in events.items()
        )
        operations = list(dict.fromkeys(
            begins[rank].get("operation") if begins[rank] is not None else "<missing>"
            for rank in range(world_size)
        ))
        shifted_missing = len(present) == world_size and len(operations) > 1
        matched = (
            bool(present)
            and (completed_missing or shifted_missing)
            and _operation_pattern(operations)
            == _operation_pattern(list(expected.get("observed_operations", [])))
        )
        return "REPRODUCED" if matched else negative_outcome()
    if category == "COLLECTIVE_KIND_MISMATCH":
        kinds = list(dict.fromkeys(str(item.get("operation")) for item in present))
        matched = (
            len(present) == world_size
            and len(kinds) > 1
            and _operation_pattern(kinds)
            == _operation_pattern(list(expected.get("observed_operations", [])))
        )
        return "REPRODUCED" if matched else negative_outcome()
    if category == "COLLECTIVE_METADATA_MISMATCH":
        contracts = {_contract(item) for item in present}
        raw_operations = [item.get("operation") for item in present]
        common_operation = (
            raw_operations[0]
            if raw_operations
            and isinstance(raw_operations[0], str)
            and all(operation == raw_operations[0] for operation in raw_operations)
            else None
        )
        operations = [common_operation for _ in contracts] if common_operation is not None else []
        matched = (
            len(present) == world_size
            and common_operation is not None
            and len(contracts) > 1
            and _metadata_fields(present) == set(expected.get("metadata_differences", []))
            and _operation_pattern(operations)
            == _operation_pattern(list(expected.get("observed_operations", [])))
        )
        return "REPRODUCED" if matched else negative_outcome()
    if category == "DISTRIBUTED_EXCEPTION":
        errors = [
            item
            for stream in events.values()
            for item in stream
            if item.get("phase") == "error"
        ]
        expected_error = expected.get("normalized_error")
        if not errors:
            return negative_outcome()
        if not isinstance(expected_error, dict):
            return negative_outcome()
        normalized = [
            (
                item,
                (
                    item.get("error_type"),
                    _normalize_message(str(item.get("error_message"))),
                ),
            )
            for item in errors
            if isinstance(item.get("error_type"), str)
            and isinstance(item.get("error_message"), str)
        ]
        if not normalized:
            return negative_outcome()
        signature, _count = Counter(signature for _item, signature in normalized).most_common(1)[0]
        matching = [
            item
            for item, normalized_signature in normalized
            if normalized_signature == signature
        ]
        operations = list(dict.fromkeys(
            str(item.get("operation"))
            for item in matching
            if item.get("operation") is not None
        ))
        if len(operations) == 1 and len(matching) > 1:
            operations = [operations[0], operations[0]]
        matched = (
            signature
            == (expected_error.get("error_type"), expected_error.get("message"))
            and _operation_pattern(operations)
            == _operation_pattern(list(expected.get("observed_operations", [])))
        )
        return "REPRODUCED" if matched else negative_outcome()
    return "INCONCLUSIVE"


def _observe(
    directory: Path,
    expected: dict[str, Any],
    world_size: int,
    *,
    hard_timeout: bool,
    exit_codes: list[int | None],
) -> tuple[str, str | None]:
    try:
        events = _events(directory)
    except (OSError, UnicodeError, ValueError) as error:
        return "INCONCLUSIVE", f"candidate trace is invalid: {error}"
    return (
        _classify(
            events,
            expected,
            world_size,
            hard_timeout=hard_timeout,
            exit_codes=exit_codes,
        ),
        None,
    )


def _run_attempt(
    expected: dict[str, Any], world_size: int, backend: str, timeout: float
) -> tuple[str, str | None]:
    with tempfile.TemporaryDirectory(prefix="shardcut-test-repro-") as temporary:
        trace_directory = Path(temporary) / "traces"
        environment = os.environ.copy()
        environment["SHARDCUT_REPRO_BACKEND"] = backend
        environment["SHARDCUT_REPRO_TRACE_DIR"] = str(trace_directory)
        if os.name == "nt":
            environment["USE_LIBUV"] = "0"
        environment["MASTER_ADDR"] = "127.0.0.1"
        environment["MASTER_PORT"] = str(_reserve_port())
        processes: list[subprocess.Popen[str]] = []
        hard_timeout = False
        try:
            for rank in range(world_size):
                rank_environment = environment.copy()
                rank_environment.update(
                    {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world_size)}
                )
                processes.append(
                    subprocess.Popen(
                        [sys.executable, str(ROOT / "repro.py")],
                        cwd=ROOT,
                        env=rank_environment,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        text=True,
                        start_new_session=os.name != "nt",
                        creationflags=(
                            subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                        ),
                    )
                )
            deadline = time.monotonic() + timeout
            while any(process.poll() is None for process in processes):
                if time.monotonic() >= deadline:
                    hard_timeout = True
                    for process in processes:
                        _terminate_tree(process)
                    break
                time.sleep(0.05)
        finally:
            _reap_processes(processes)
        return _observe(
            trace_directory,
            expected,
            world_size,
            hard_timeout=hard_timeout,
            exit_codes=[process.returncode for process in processes],
        )


def _summarize_outcomes(
    outcomes: list[str], required_successful_reproductions: int
) -> tuple[str, int, bool]:
    if not outcomes:
        raise ValueError("verification requires at least one attempt")
    if not 1 <= required_successful_reproductions <= len(outcomes):
        raise ValueError("required successful reproductions must be between 1 and attempts")
    successes = sum(outcome == "REPRODUCED" for outcome in outcomes)
    if successes >= required_successful_reproductions:
        final = "REPRODUCED"
    elif "INCONCLUSIVE" in outcomes:
        final = "INCONCLUSIVE"
    else:
        final = "NOT_REPRODUCED"
    return final, successes, successes == len(outcomes)


def test_reproducer() -> None:
    expected, world_size, backend, timeout, attempt_count, required = _load_proof(
        ROOT / "proof.json", ROOT / "repro.py"
    )
    outcomes: list[str] = []
    errors: list[str] = []
    for attempt_number in range(1, attempt_count + 1):
        observed, trace_error = _run_attempt(expected, world_size, backend, timeout)
        outcomes.append(observed)
        if trace_error is not None:
            errors.append(f"attempt {attempt_number}: {trace_error}")
        print(f"Attempt {attempt_number}: {observed}")
    final, successes, deterministic = _summarize_outcomes(outcomes, required)
    print(
        f"Successful reproductions: {successes}/{attempt_count} "
        f"(required {required})"
    )
    print(f"Deterministic: {'yes' if deterministic else 'no'}")
    detail = "" if not errors else "; " + "; ".join(errors)
    assert final == "REPRODUCED", (
        f"{final}: generated program did not preserve {expected}{detail}"
    )
"""
