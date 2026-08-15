"""Deterministic hashing for reducer candidates and proof artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any


def _canonicalize(value: Any) -> Any:
    """Convert supported Python values into a deterministic JSON value.

    Candidate models are frozen dataclasses today, but keeping this conversion
    independent of their concrete classes makes the cache boundary explicit and
    prevents object reprs (which can contain addresses) from entering a key.
    """

    if value is None or isinstance(value, str | int | bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite floats cannot be hashed deterministically")
        return value
    if isinstance(value, Enum):
        return _canonicalize(value.value)
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _canonicalize(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        # JSON object keys are strings. Encode mappings as ordered pairs so that
        # integer rank keys cannot collide with user-provided string keys.
        pairs = [(_canonicalize(key), _canonicalize(item)) for key, item in value.items()]
        pairs.sort(key=lambda pair: canonical_json(pair[0]))
        return {"__mapping__": pairs}
    if isinstance(value, list | tuple):
        return [_canonicalize(item) for item in value]
    if isinstance(value, set | frozenset):
        items = [_canonicalize(item) for item in value]
        items.sort(key=canonical_json)
        return {"__set__": items}
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _canonicalize(to_dict())
    raise TypeError(f"unsupported value in stable hash: {type(value).__qualname__}")


def canonical_json(value: Any) -> str:
    """Return the canonical JSON representation used for content hashing."""

    return json.dumps(
        _canonicalize(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def stable_hash(value: Any) -> str:
    """Return a SHA-256 content hash for a supported value."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def candidate_hash(
    program: Any,
    runner_configuration: Mapping[str, Any] | Any | None = None,
) -> str:
    """Hash a complete symbolic program and the execution configuration.

    A result obtained with another backend, timeout, or runner implementation
    must never be reused accidentally. Callers should therefore supply the
    runner's stable cache identity when it has runtime configuration.
    """

    return stable_hash(
        {
            "format": "shardcut-candidate-v1",
            "program": program,
            "runner_configuration": runner_configuration or {},
        }
    )


def hash_file(path: Path, *, maximum_bytes: int = 16 * 1024 * 1024) -> str:
    """Hash a bounded regular file without loading it into memory."""

    if maximum_bytes < 1:
        raise ValueError("maximum_bytes must be positive")
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"artifact is not a regular file: {path}")
    if path.stat().st_size > maximum_bytes:
        raise ValueError(f"artifact exceeds the {maximum_bytes}-byte hashing limit: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(128 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
