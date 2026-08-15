from __future__ import annotations

import secrets
import time

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _encode_crockford(value: int, length: int) -> str:
    characters = ["0"] * length
    for index in range(length - 1, -1, -1):
        value, remainder = divmod(value, 32)
        characters[index] = _CROCKFORD[remainder]
    return "".join(characters)


def new_incident_id() -> str:
    """Return a sortable, ULID-shaped identifier without an external dependency."""

    timestamp_ms = time.time_ns() // 1_000_000
    randomness = secrets.randbits(80)
    return _encode_crockford(timestamp_ms, 10) + _encode_crockford(randomness, 16)
