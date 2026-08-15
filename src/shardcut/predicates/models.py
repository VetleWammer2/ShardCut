"""Structural failure predicates preserved by executed reductions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum


class PredicateValidationError(ValueError):
    """Raised when a failure predicate is structurally invalid."""


class FailureCategory(str, Enum):
    MISSING_COLLECTIVE = "MISSING_COLLECTIVE"
    COLLECTIVE_KIND_MISMATCH = "COLLECTIVE_KIND_MISMATCH"
    COLLECTIVE_METADATA_MISMATCH = "COLLECTIVE_METADATA_MISMATCH"
    DISTRIBUTED_EXCEPTION = "DISTRIBUTED_EXCEPTION"


def _string(name: str, value: object, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise PredicateValidationError(f"{name} must be a string")
    if not allow_empty and not value:
        raise PredicateValidationError(f"{name} must not be empty")
    if "\x00" in value:
        raise PredicateValidationError(f"{name} must not contain NUL bytes")
    return value


def _string_tuple(name: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise PredicateValidationError(f"{name} must be an array of strings")
    return tuple(_string(name, item) for item in value)


@dataclass(frozen=True, slots=True)
class NormalizedException:
    error_type: str
    message: str

    def __post_init__(self) -> None:
        _string("normalized error_type", self.error_type)
        _string("normalized error message", self.message, allow_empty=True)

    @property
    def signature(self) -> str:
        return f"{self.error_type}: {self.message}"

    def to_dict(self) -> dict[str, str]:
        return {"error_type": self.error_type, "message": self.message}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> NormalizedException:
        if not isinstance(value, Mapping):
            raise PredicateValidationError("normalized_error must be an object")
        if set(value) != {"error_type", "message"}:
            raise PredicateValidationError(
                "normalized_error requires exactly error_type and message"
            )
        return cls(
            error_type=_string("normalized error_type", value["error_type"]),
            message=_string("normalized error message", value["message"], allow_empty=True),
        )


@dataclass(frozen=True, slots=True)
class FailurePredicate:
    category: FailureCategory
    sequence: int | None
    involved_rank_classes: tuple[str, ...] = ()
    observed_operations: tuple[str, ...] = ()
    normalized_error: NormalizedException | None = None
    metadata_differences: tuple[str, ...] = ()
    metadata_values: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        raw_category: object = self.category
        if not isinstance(raw_category, FailureCategory):
            if not isinstance(raw_category, str):
                raise PredicateValidationError("category is not a supported failure category")
            try:
                object.__setattr__(self, "category", FailureCategory(raw_category))
            except (TypeError, ValueError) as error:
                raise PredicateValidationError(
                    "category is not a supported failure category"
                ) from error
        if self.sequence is not None and (
            not isinstance(self.sequence, int)
            or isinstance(self.sequence, bool)
            or self.sequence < 0
        ):
            raise PredicateValidationError(
                "predicate sequence must be a non-negative integer or null"
            )
        classes = _string_tuple("involved_rank_classes", self.involved_rank_classes)
        operations = _string_tuple("observed_operations", self.observed_operations)
        differences = _string_tuple("metadata_differences", self.metadata_differences)
        object.__setattr__(self, "involved_rank_classes", classes)
        object.__setattr__(self, "observed_operations", operations)
        object.__setattr__(self, "metadata_differences", differences)
        if classes and operations and len(classes) != len(operations):
            raise PredicateValidationError(
                "involved_rank_classes and observed_operations must have equal lengths"
            )
        if self.normalized_error is not None and not isinstance(
            self.normalized_error, NormalizedException
        ):
            raise PredicateValidationError("normalized_error must be a NormalizedException or null")
        normalized_values: list[tuple[str, tuple[str, ...]]] = []
        seen_fields: set[str] = set()
        try:
            raw_values = tuple(self.metadata_values)
        except TypeError as error:
            raise PredicateValidationError("metadata_values must be iterable") from error
        for item in raw_values:
            if not isinstance(item, list | tuple) or len(item) != 2:
                raise PredicateValidationError(
                    "each metadata_values entry must be a field and value array"
                )
            field = _string("metadata field", item[0])
            values = _string_tuple("metadata field values", item[1])
            if field in seen_fields:
                raise PredicateValidationError(f"duplicate metadata value field {field!r}")
            seen_fields.add(field)
            normalized_values.append((field, values))
        object.__setattr__(self, "metadata_values", tuple(normalized_values))
        if self.category is FailureCategory.DISTRIBUTED_EXCEPTION:
            if self.normalized_error is None:
                raise PredicateValidationError("DISTRIBUTED_EXCEPTION requires normalized_error")
        elif self.normalized_error is not None:
            raise PredicateValidationError(
                "only DISTRIBUTED_EXCEPTION may contain normalized_error"
            )
        if self.category is FailureCategory.COLLECTIVE_METADATA_MISMATCH:
            if not differences:
                raise PredicateValidationError(
                    "COLLECTIVE_METADATA_MISMATCH requires metadata_differences"
                )
        elif differences or normalized_values:
            raise PredicateValidationError(
                "metadata fields are only valid for COLLECTIVE_METADATA_MISMATCH"
            )

    @property
    def differing_fields(self) -> tuple[str, ...]:
        return self.metadata_differences

    @property
    def fields(self) -> tuple[str, ...]:
        return self.metadata_differences

    @property
    def details(self) -> dict[str, tuple[str, ...]]:
        return dict(self.metadata_values)

    def to_dict(self) -> dict[str, object]:
        return {
            "category": self.category.value,
            "sequence": self.sequence,
            "involved_rank_classes": list(self.involved_rank_classes),
            "observed_operations": list(self.observed_operations),
            "normalized_error": (
                None if self.normalized_error is None else self.normalized_error.to_dict()
            ),
            "metadata_differences": list(self.metadata_differences),
            "metadata_values": {field: list(values) for field, values in self.metadata_values},
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> FailurePredicate:
        if not isinstance(value, Mapping):
            raise PredicateValidationError("failure predicate must be an object")
        required = {"category", "sequence"}
        missing = required.difference(value)
        if missing:
            raise PredicateValidationError(
                f"failure predicate is missing field(s): {', '.join(sorted(missing))}"
            )
        allowed = required | {
            "involved_rank_classes",
            "observed_operations",
            "normalized_error",
            "metadata_differences",
            "metadata_values",
        }
        unknown = set(value).difference(allowed)
        if unknown:
            raise PredicateValidationError(
                "failure predicate contains unknown field(s): " + ", ".join(sorted(unknown))
            )
        raw_category = value["category"]
        if not isinstance(raw_category, str):
            raise PredicateValidationError("category must be a string")
        try:
            category = FailureCategory(raw_category)
        except ValueError as error:
            raise PredicateValidationError(f"unknown failure category {raw_category!r}") from error
        raw_sequence = value["sequence"]
        if raw_sequence is not None and (
            not isinstance(raw_sequence, int) or isinstance(raw_sequence, bool) or raw_sequence < 0
        ):
            raise PredicateValidationError(
                "predicate sequence must be a non-negative integer or null"
            )
        raw_error = value.get("normalized_error")
        if raw_error is None:
            normalized_error = None
        elif isinstance(raw_error, Mapping):
            normalized_error = NormalizedException.from_dict(raw_error)
        else:
            raise PredicateValidationError("normalized_error must be an object or null")
        raw_metadata_values = value.get("metadata_values", {})
        if not isinstance(raw_metadata_values, Mapping):
            raise PredicateValidationError("metadata_values must be an object")
        metadata_values: list[tuple[str, tuple[str, ...]]] = []
        for field, values in raw_metadata_values.items():
            if not isinstance(field, str):
                raise PredicateValidationError("metadata_values keys must be strings")
            metadata_values.append((field, _string_tuple("metadata field values", values)))
        return cls(
            category=category,
            sequence=raw_sequence,
            involved_rank_classes=_string_tuple(
                "involved_rank_classes", value.get("involved_rank_classes", [])
            ),
            observed_operations=_string_tuple(
                "observed_operations", value.get("observed_operations", [])
            ),
            normalized_error=normalized_error,
            metadata_differences=_string_tuple(
                "metadata_differences", value.get("metadata_differences", [])
            ),
            metadata_values=tuple(metadata_values),
        )


__all__ = [
    "FailureCategory",
    "FailurePredicate",
    "NormalizedException",
    "PredicateValidationError",
]
