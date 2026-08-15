"""Version and safety limits for the ShardCut incident format."""

from __future__ import annotations

from typing import Final

SCHEMA_VERSION: Final = 1
MIN_SUPPORTED_SCHEMA_VERSION: Final = SCHEMA_VERSION
MAX_SUPPORTED_SCHEMA_VERSION: Final = SCHEMA_VERSION

# v0.1 deliberately supports only a small, single-node process group.  Keeping
# this bound at the schema boundary also prevents hostile incident files from
# causing very large rank-indexed allocations downstream.
MIN_WORLD_SIZE: Final = 1
MAX_WORLD_SIZE: Final = 8

SUPPORTED_COLLECTIVES: Final = frozenset(
    {
        "all_reduce",
        "broadcast",
        "barrier",
        "all_gather_into_tensor",
        "reduce_scatter_tensor",
    }
)

MAX_SESSION_ID_LENGTH: Final = 256
MAX_HOSTNAME_LENGTH: Final = 255
MAX_PROCESS_GROUP_LENGTH: Final = 256
MAX_OPERATION_LENGTH: Final = 128
MAX_ERROR_TYPE_LENGTH: Final = 512
MAX_ERROR_MESSAGE_LENGTH: Final = 64 * 1024
MAX_STACK_FRAMES: Final = 128
MAX_STACK_PATH_LENGTH: Final = 4096
MAX_TENSOR_DIMENSIONS: Final = 64
MAX_TENSORS_PER_EVENT: Final = 64

# Parsing is streaming, but explicit limits are still needed so a single line
# or trace cannot consume unbounded disk bandwidth or memory.
DEFAULT_MAX_JSONL_LINE_BYTES: Final = 1024 * 1024
DEFAULT_MAX_EVENT_FILE_BYTES: Final = 64 * 1024 * 1024
DEFAULT_MAX_JSON_FILE_BYTES: Final = 4 * 1024 * 1024
DEFAULT_MAX_EVENTS_PER_FILE: Final = 1_000_000


class SchemaValidationError(ValueError):
    """Raised when a value does not conform to the v1 incident schema."""


class UnsupportedSchemaVersionError(SchemaValidationError):
    """Raised when an incident uses a schema this ShardCut cannot read."""

    def __init__(self, version: object) -> None:
        self.version = version
        if isinstance(version, int) and not isinstance(version, bool):
            if version > MAX_SUPPORTED_SCHEMA_VERSION:
                message = (
                    f"incident schema version {version} is newer than the maximum "
                    f"supported version {MAX_SUPPORTED_SCHEMA_VERSION}; upgrade ShardCut"
                )
            else:
                message = (
                    f"incident schema version {version} is not supported; "
                    f"this build supports version {SCHEMA_VERSION}"
                )
        else:
            message = "incident schema_version must be an integer"
        super().__init__(message)


def validate_schema_version(version: object) -> int:
    """Return *version* when it is the one supported incident schema version."""

    if not isinstance(version, int) or isinstance(version, bool) or version != SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError(version)
    return version
