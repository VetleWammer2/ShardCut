"""Verified simplification of tensor specifications."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, fields, replace
from enum import Enum
from typing import Any

from shardcut.ir.models import DistributedProgram, TensorSpec

CandidateTest = Callable[[DistributedProgram], bool]
TensorLocation = tuple[int, int, int]


def _numel(shape: tuple[int, ...]) -> int:
    return math.prod(shape)


def tensor_size_estimate(program: DistributedProgram) -> int:
    return sum(
        _numel(tuple(spec.shape))
        for rank in program.ranks.values()
        for operation in rank.operations
        for spec in operation.tensor_specs
    )


def _locations(program: DistributedProgram) -> Iterator[TensorLocation]:
    for rank, rank_program in sorted(program.ranks.items()):
        for operation_index, operation in enumerate(rank_program.operations):
            for spec_index in range(len(operation.tensor_specs)):
                yield rank, operation_index, spec_index


def _spec_at(program: DistributedProgram, location: TensorLocation) -> TensorSpec:
    rank, operation_index, spec_index = location
    return program.ranks[rank].operations[operation_index].tensor_specs[spec_index]


def _replace_spec(spec: TensorSpec, **changes: Any) -> TensorSpec:
    init_fields = {field.name for field in fields(spec) if field.init}
    if "shape" in changes and "numel" in init_fields:
        changes["numel"] = _numel(tuple(changes["shape"]))
    return replace(spec, **{key: value for key, value in changes.items() if key in init_fields})


def _replace_at(
    program: DistributedProgram,
    location: TensorLocation,
    spec: TensorSpec,
) -> DistributedProgram:
    rank, operation_index, spec_index = location
    rank_program = program.ranks[rank]
    operations = list(rank_program.operations)
    operation = operations[operation_index]
    specs = list(operation.tensor_specs)
    specs[spec_index] = spec
    operations[operation_index] = replace(operation, tensor_specs=tuple(specs))
    ranks = dict(program.ranks)
    ranks[rank] = replace(rank_program, operations=tuple(operations))
    return replace(program, ranks=ranks)


def _shape_cost(shape: tuple[int, ...]) -> tuple[int, int, int, tuple[int, ...]]:
    return _numel(shape), len(shape), sum(shape), shape


def shape_candidates(shape: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Return strictly smaller deterministic shape candidates."""

    candidates: set[tuple[int, ...]] = {()}
    if shape:
        candidates.add(tuple(1 for _ in shape))
    for index in range(len(shape)):
        candidates.add(shape[:index] + shape[index + 1 :])
    for index, dimension in enumerate(shape):
        values = {1, 2, max(1, dimension // 2)}
        power = 1
        while power < dimension:
            values.add(power)
            power *= 2
        for value in values:
            if 0 < value < dimension:
                candidate = list(shape)
                candidate[index] = value
                candidates.add(tuple(candidate))
    original_cost = _shape_cost(shape)
    return tuple(
        sorted(
            (candidate for candidate in candidates if _shape_cost(candidate) < original_cost),
            key=_shape_cost,
        )
    )


def _value(value: Any) -> str:
    if isinstance(value, Enum):
        return str(value.value)
    return str(value)


def _predicate_category(predicate: Any | None) -> str:
    if predicate is None:
        return ""
    return _value(getattr(predicate, "category", "")).upper()


def _declared_metadata_fields(predicate: Any | None) -> set[str]:
    if predicate is None:
        return set()
    result: set[str] = set()
    for attribute in ("metadata_differences", "differing_fields", "fields"):
        value = getattr(predicate, attribute, ())
        if isinstance(value, str):
            result.add(value.lower())
        else:
            with suppress(TypeError):
                result.update(str(item).lower() for item in value)
    details = getattr(predicate, "details", None)
    if isinstance(details, dict):
        result.update(str(key).lower() for key in details)
    return result


def _has_dtype_divergence(program: DistributedProgram) -> bool:
    by_position: dict[tuple[int, int], set[str]] = {}
    for rank_program in program.ranks.values():
        for operation in rank_program.operations:
            for index, spec in enumerate(operation.tensor_specs):
                by_position.setdefault((operation.sequence, index), set()).add(_value(spec.dtype))
    return any(len(dtypes) > 1 for dtypes in by_position.values())


def dtype_is_predicate_relevant(
    program: DistributedProgram,
    predicate: Any | None,
) -> bool:
    if "dtype" in _declared_metadata_fields(predicate):
        return True
    return "METADATA" in _predicate_category(predicate) and _has_dtype_divergence(program)


def _dtype_with_style(original: Any, name: str) -> Any:
    if not isinstance(original, str):
        return original
    return f"torch.{name}" if original.startswith("torch.") else name


def _replace_all_dtypes(program: DistributedProgram, name: str) -> DistributedProgram:
    current = program
    for location in tuple(_locations(current)):
        spec = _spec_at(current, location)
        dtype = _dtype_with_style(spec.dtype, name)
        if dtype != spec.dtype:
            current = _replace_at(current, location, _replace_spec(spec, dtype=dtype))
    return current


@dataclass(frozen=True, slots=True)
class TensorReductionResult:
    program: DistributedProgram
    candidates_tested: int
    candidates_accepted: int


def reduce_tensors(
    program: DistributedProgram,
    accepts: CandidateTest,
    *,
    predicate: Any | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TensorReductionResult:
    """Minimize shapes, then non-semantic dtypes, through executed candidates."""

    current = program
    tested = 0
    accepted = 0
    for location in tuple(_locations(current)):
        if should_stop is not None and should_stop():
            break
        # Restart candidates from the current accepted spec. Each accepted shape
        # has a strictly lower cost, so this loop cannot cycle.
        while True:
            spec = _spec_at(current, location)
            changed = False
            for shape in shape_candidates(tuple(spec.shape)):
                if should_stop is not None and should_stop():
                    break
                candidate = _replace_at(
                    current,
                    location,
                    _replace_spec(spec, shape=shape),
                )
                tested += 1
                if accepts(candidate):
                    current = candidate
                    accepted += 1
                    changed = True
                    break
            if not changed:
                break

    if not dtype_is_predicate_relevant(current, predicate):
        for dtype in ("uint8", "float16", "float32"):
            if should_stop is not None and should_stop():
                break
            candidate = _replace_all_dtypes(current, dtype)
            if candidate == current:
                continue
            tested += 1
            if accepts(candidate):
                current = candidate
                accepted += 1
                break
    return TensorReductionResult(
        program=current,
        candidates_tested=tested,
        candidates_accepted=accepted,
    )
