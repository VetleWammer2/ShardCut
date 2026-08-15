"""Storage-independent symbolic distributed-program representation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from itertools import pairwise
from types import MappingProxyType

from shardcut.incident.schema import (
    MAX_TENSOR_DIMENSIONS,
    MAX_TENSORS_PER_EVENT,
    MAX_WORLD_SIZE,
    MIN_WORLD_SIZE,
)


class IRValidationError(ValueError):
    """Raised when a symbolic program violates IR invariants."""


class UnsupportedCollectiveError(IRValidationError):
    """Raised for operations outside the ShardCut v0.1 replay surface."""


class CollectiveKind(str, Enum):
    ALL_REDUCE = "all_reduce"
    BROADCAST = "broadcast"
    BARRIER = "barrier"
    ALL_GATHER_INTO_TENSOR = "all_gather_into_tensor"
    REDUCE_SCATTER_TENSOR = "reduce_scatter_tensor"

    @classmethod
    def parse(cls, value: CollectiveKind | str) -> CollectiveKind:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise UnsupportedCollectiveError("collective kind must be a string")
        try:
            return cls(value)
        except ValueError as error:
            supported = ", ".join(item.value for item in cls)
            raise UnsupportedCollectiveError(
                f"unsupported collective {value!r}; supported operations: {supported}"
            ) from error


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise IRValidationError(f"{name} must be an integer >= {minimum}")
    return value


def _require_string(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise IRValidationError(f"{name} must be a non-empty string without NUL bytes")
    return value


def _expect_mapping(name: str, value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise IRValidationError(f"{name} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise IRValidationError(f"{name} keys must be strings")
    return value


def _expect_array(name: str, value: object) -> list[object] | tuple[object, ...]:
    if not isinstance(value, list | tuple):
        raise IRValidationError(f"{name} must be an array")
    return value


@dataclass(frozen=True, slots=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: str
    device_type: str
    device_index: int | None = None
    requires_grad: bool = False

    def __post_init__(self) -> None:
        try:
            shape = tuple(self.shape)
        except TypeError as error:
            raise IRValidationError("tensor shape must be an iterable of integers") from error
        object.__setattr__(self, "shape", shape)
        if len(shape) > MAX_TENSOR_DIMENSIONS:
            raise IRValidationError(
                f"tensor shape exceeds the {MAX_TENSOR_DIMENSIONS}-dimension limit"
            )
        for dimension in shape:
            _require_int("tensor shape dimension", dimension)
        _require_string("tensor dtype", self.dtype)
        _require_string("tensor device_type", self.device_type)
        if self.device_index is not None:
            _require_int("tensor device_index", self.device_index)
        if not isinstance(self.requires_grad, bool):
            raise IRValidationError("tensor requires_grad must be a boolean")

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    def to_dict(self) -> dict[str, object]:
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "device_type": self.device_type,
            "device_index": self.device_index,
            "numel": self.numel,
            "requires_grad": self.requires_grad,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> TensorSpec:
        data = _expect_mapping("tensor spec", value)
        required = {"shape", "dtype", "device_type"}
        missing = required.difference(data)
        if missing:
            raise IRValidationError(
                f"tensor spec is missing field(s): {', '.join(sorted(missing))}"
            )
        unknown = set(data).difference(required | {"device_index", "numel", "requires_grad"})
        if unknown:
            raise IRValidationError(
                f"tensor spec contains unknown field(s): {', '.join(sorted(unknown))}"
            )
        raw_shape = _expect_array("tensor shape", data["shape"])
        shape = tuple(_require_int("tensor shape dimension", item) for item in raw_shape)
        raw_numel = data.get("numel")
        if raw_numel is not None:
            numel = _require_int("tensor numel", raw_numel)
            if numel != math.prod(shape):
                raise IRValidationError("tensor numel does not match tensor shape")
        raw_index = data.get("device_index")
        index = None if raw_index is None else _require_int("tensor device_index", raw_index)
        requires_grad = data.get("requires_grad", False)
        if not isinstance(requires_grad, bool):
            raise IRValidationError("tensor requires_grad must be a boolean")
        return cls(
            shape=shape,
            dtype=_require_string("tensor dtype", data["dtype"]),
            device_type=_require_string("tensor device_type", data["device_type"]),
            device_index=index,
            requires_grad=requires_grad,
        )


@dataclass(frozen=True, slots=True)
class CollectiveOperation:
    sequence: int
    kind: CollectiveKind
    tensor_specs: tuple[TensorSpec, ...] = ()
    reduce_op: str | None = None
    source_rank: int | None = None
    async_op: bool = False

    def __post_init__(self) -> None:
        _require_int("collective sequence", self.sequence)
        object.__setattr__(self, "kind", CollectiveKind.parse(self.kind))
        try:
            tensor_specs = tuple(self.tensor_specs)
        except TypeError as error:
            raise IRValidationError("tensor_specs must be iterable") from error
        object.__setattr__(self, "tensor_specs", tensor_specs)
        if len(tensor_specs) > MAX_TENSORS_PER_EVENT:
            raise IRValidationError(
                f"collective has more than {MAX_TENSORS_PER_EVENT} tensor specs"
            )
        if any(not isinstance(item, TensorSpec) for item in tensor_specs):
            raise IRValidationError("tensor_specs entries must be TensorSpec instances")
        if self.reduce_op is not None:
            _require_string("reduce_op", self.reduce_op)
        if self.source_rank is not None:
            _require_int("source_rank", self.source_rank)
        if not isinstance(self.async_op, bool):
            raise IRValidationError("async_op must be a boolean")

    def to_dict(self) -> dict[str, object]:
        return {
            "sequence": self.sequence,
            "kind": self.kind.value,
            "tensor_specs": [spec.to_dict() for spec in self.tensor_specs],
            "reduce_op": self.reduce_op,
            "source_rank": self.source_rank,
            "async_op": self.async_op,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> CollectiveOperation:
        data = _expect_mapping("collective operation", value)
        required = {"sequence", "kind"}
        missing = required.difference(data)
        if missing:
            raise IRValidationError(
                f"collective operation is missing field(s): {', '.join(sorted(missing))}"
            )
        unknown = set(data).difference(
            required | {"tensor_specs", "reduce_op", "source_rank", "async_op"}
        )
        if unknown:
            raise IRValidationError(
                "collective operation contains unknown field(s): " + ", ".join(sorted(unknown))
            )
        raw_specs = _expect_array("tensor_specs", data.get("tensor_specs", []))
        specs = tuple(
            TensorSpec.from_dict(_expect_mapping("tensor spec", item)) for item in raw_specs
        )
        raw_reduce = data.get("reduce_op")
        if raw_reduce is not None and not isinstance(raw_reduce, str):
            raise IRValidationError("reduce_op must be a string or null")
        raw_source = data.get("source_rank")
        source = None if raw_source is None else _require_int("source_rank", raw_source)
        raw_async = data.get("async_op", False)
        if not isinstance(raw_async, bool):
            raise IRValidationError("async_op must be a boolean")
        raw_kind = data["kind"]
        if not isinstance(raw_kind, str):
            raise IRValidationError("collective kind must be a string")
        return cls(
            sequence=_require_int("collective sequence", data["sequence"]),
            kind=CollectiveKind.parse(raw_kind),
            tensor_specs=specs,
            reduce_op=raw_reduce,
            source_rank=source,
            async_op=raw_async,
        )


@dataclass(frozen=True, slots=True)
class RankProgram:
    original_rank: int
    operations: tuple[CollectiveOperation, ...]

    def __post_init__(self) -> None:
        _require_int("original_rank", self.original_rank)
        try:
            operations = tuple(self.operations)
        except TypeError as error:
            raise IRValidationError("rank operations must be iterable") from error
        object.__setattr__(self, "operations", operations)
        if any(not isinstance(item, CollectiveOperation) for item in operations):
            raise IRValidationError("rank operations entries must be CollectiveOperation instances")
        sequences = tuple(operation.sequence for operation in operations)
        if any(left >= right for left, right in pairwise(sequences)):
            raise IRValidationError(
                "rank operation sequences must be unique and strictly increasing"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "original_rank": self.original_rank,
            "operations": [operation.to_dict() for operation in self.operations],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> RankProgram:
        data = _expect_mapping("rank program", value)
        required = {"original_rank", "operations"}
        missing = required.difference(data)
        if missing:
            raise IRValidationError(
                f"rank program is missing field(s): {', '.join(sorted(missing))}"
            )
        unknown = set(data).difference(required)
        if unknown:
            raise IRValidationError(
                f"rank program contains unknown field(s): {', '.join(sorted(unknown))}"
            )
        raw_operations = _expect_array("rank operations", data["operations"])
        return cls(
            original_rank=_require_int("original_rank", data["original_rank"]),
            operations=tuple(
                CollectiveOperation.from_dict(_expect_mapping("collective operation", item))
                for item in raw_operations
            ),
        )


@dataclass(frozen=True, slots=True)
class DistributedProgram:
    world_size: int
    ranks: Mapping[int, RankProgram]

    def __post_init__(self) -> None:
        world_size = _require_int("world_size", self.world_size, minimum=MIN_WORLD_SIZE)
        if world_size > MAX_WORLD_SIZE:
            raise IRValidationError(f"world_size exceeds the v0.1 maximum of {MAX_WORLD_SIZE}")
        if not isinstance(self.ranks, Mapping):
            raise IRValidationError("ranks must be a mapping")
        ranks: dict[int, RankProgram] = {}
        for raw_rank, rank_program in self.ranks.items():
            rank = _require_int("execution rank", raw_rank)
            if rank >= world_size:
                raise IRValidationError(
                    f"execution rank {rank} must be smaller than world_size {world_size}"
                )
            if not isinstance(rank_program, RankProgram):
                raise IRValidationError("ranks values must be RankProgram instances")
            for operation in rank_program.operations:
                if operation.source_rank is not None and operation.source_rank >= world_size:
                    raise IRValidationError(
                        f"source_rank {operation.source_rank} must be smaller than "
                        f"world_size {world_size}"
                    )
            ranks[rank] = rank_program
        object.__setattr__(self, "ranks", MappingProxyType(dict(sorted(ranks.items()))))

    @property
    def rank_count(self) -> int:
        return len(self.ranks)

    @property
    def operation_count(self) -> int:
        return sum(len(rank.operations) for rank in self.ranks.values())

    @property
    def tensor_size_estimate(self) -> int:
        return sum(
            spec.numel
            for rank in self.ranks.values()
            for operation in rank.operations
            for spec in operation.tensor_specs
        )

    @property
    def is_complete(self) -> bool:
        return set(self.ranks) == set(range(self.world_size))

    def require_complete(self) -> None:
        if not self.is_complete:
            missing = sorted(set(range(self.world_size)).difference(self.ranks))
            raise IRValidationError(f"distributed program is missing execution rank(s): {missing}")

    def to_dict(self) -> dict[str, object]:
        return {
            "world_size": self.world_size,
            "ranks": {
                str(rank): rank_program.to_dict()
                for rank, rank_program in sorted(self.ranks.items())
            },
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> DistributedProgram:
        data = _expect_mapping("distributed program", value)
        required = {"world_size", "ranks"}
        missing = required.difference(data)
        if missing:
            raise IRValidationError(
                f"distributed program is missing field(s): {', '.join(sorted(missing))}"
            )
        unknown = set(data).difference(required)
        if unknown:
            raise IRValidationError(
                "distributed program contains unknown field(s): " + ", ".join(sorted(unknown))
            )
        raw_ranks = _expect_mapping("distributed program ranks", data["ranks"])
        ranks: dict[int, RankProgram] = {}
        for raw_rank, raw_program in raw_ranks.items():
            try:
                rank = int(raw_rank)
            except ValueError as error:
                raise IRValidationError(
                    f"execution rank key {raw_rank!r} is not an integer"
                ) from error
            if str(rank) != raw_rank or rank < 0:
                raise IRValidationError(f"execution rank key {raw_rank!r} is not canonical")
            ranks[rank] = RankProgram.from_dict(_expect_mapping("rank program", raw_program))
        return cls(
            world_size=_require_int("world_size", data["world_size"], minimum=1),
            ranks=ranks,
        )


__all__ = [
    "CollectiveKind",
    "CollectiveOperation",
    "DistributedProgram",
    "IRValidationError",
    "RankProgram",
    "TensorSpec",
    "UnsupportedCollectiveError",
]
