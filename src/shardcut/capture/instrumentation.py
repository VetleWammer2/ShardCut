"""Non-invasive wrappers for ShardCut's supported default-group collectives."""

from __future__ import annotations

import atexit
import functools
import inspect
import os
import re
import socket
import threading
import time
import traceback
import warnings
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar, cast

from shardcut.capture.writer import TraceWriter, atomic_write_json

if TYPE_CHECKING:
    from shardcut.incident.models import StackFrame, TensorMetadata

P = ParamSpec("P")
R = TypeVar("R")

SUPPORTED_COLLECTIVES = (
    "all_reduce",
    "broadcast",
    "barrier",
    "all_gather_into_tensor",
    "reduce_scatter_tensor",
)
_TENSOR_PARAMETERS: Mapping[str, tuple[str, ...]] = {
    "all_reduce": ("tensor",),
    "broadcast": ("tensor",),
    "barrier": (),
    "all_gather_into_tensor": ("output_tensor", "input_tensor"),
    "reduce_scatter_tensor": ("output", "input"),
}
_GROUP_POSITION: Mapping[str, int] = {
    "all_reduce": 2,
    "broadcast": 2,
    "barrier": 0,
    "all_gather_into_tensor": 2,
    "reduce_scatter_tensor": 3,
}
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MAX_STACK_FRAMES = 16
_MAX_ERROR_CHARS = 16_384


class InstrumentationWarning(RuntimeWarning):
    """Capture instrumentation failed without changing target behavior."""


@dataclass(frozen=True)
class _Patch:
    module: ModuleType
    attribute: str
    original: Callable[..., Any]


@dataclass(frozen=True)
class _Invocation:
    async_op: bool
    tensors: tuple[Any, ...]
    reduce_op: str | None
    source_rank: int | None
    is_default_group: bool


@dataclass(frozen=True)
class _LifecycleIdentity:
    rank: int
    local_rank: int
    world_size: int
    pid: int


def _safe_int(name: str, *, default: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None:
        if default is None:
            raise RuntimeError(f"{name} is required for distributed capture")
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def _runtime_identity(dist: ModuleType) -> tuple[int, int, int]:
    env_world_size = _safe_int("WORLD_SIZE", default=1)
    env_rank = _safe_int("RANK", default=0)
    local_rank = _safe_int("LOCAL_RANK", default=env_rank)
    try:
        initialized = bool(dist.is_initialized())
    except (AttributeError, RuntimeError):
        initialized = False
    if initialized:
        # The wrapper only records the default process group.
        rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
    else:
        rank, world_size = env_rank, env_world_size
    if world_size < 1 or world_size > 8:
        raise RuntimeError(f"WORLD_SIZE {world_size} is outside ShardCut's 1-8 safety bound")
    if rank < 0 or rank >= world_size:
        raise RuntimeError(f"rank {rank} is invalid for world size {world_size}")
    if local_rank < 0:
        raise RuntimeError(f"LOCAL_RANK must be non-negative, got {local_rank}")
    return rank, local_rank, world_size


def _clean_text(value: object, limit: int) -> str:
    return _CONTROL_CHARACTERS.sub("?", str(value))[:limit]


def _stack_frames() -> list[StackFrame]:
    # Import model types lazily so importing the bootstrap remains cheap and
    # so capture is completely inert when its environment gate is disabled.
    from shardcut.incident.models import StackFrame

    configured_cwd = os.environ.get("SHARDCUT_WORKING_DIRECTORY")
    cwd = Path(configured_cwd or os.getcwd()).resolve()
    package_root = Path(__file__).resolve().parents[1]
    selected: list[StackFrame] = []
    for frame in traceback.extract_stack()[:-2]:
        raw_path = Path(frame.filename)
        try:
            resolved = raw_path.expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = raw_path
        try:
            resolved.relative_to(package_root)
        except ValueError:
            pass
        else:
            continue
        try:
            relative_path = resolved.relative_to(cwd).as_posix()
        except ValueError:
            # External library and interpreter paths are not useful enough to
            # justify persisting a local absolute path.
            relative_path = f"<external>/{resolved.name}"
        selected.append(
            StackFrame(
                relative_path=_clean_text(relative_path, 512),
                line=max(1, int(frame.lineno or 1)),
                function=_clean_text(frame.name, 256),
            )
        )
    return selected[-_MAX_STACK_FRAMES:]


def _tensor_metadata(tensor: Any) -> TensorMetadata:
    from shardcut.incident.models import TensorMetadata

    device = tensor.device
    return TensorMetadata(
        shape=tuple(int(dimension) for dimension in tensor.shape),
        dtype=str(tensor.dtype),
        device_type=str(device.type),
        device_index=device.index,
        numel=int(tensor.numel()),
        requires_grad=bool(tensor.requires_grad),
    )


def _canonical_reduce_op(op: Any, dist: ModuleType) -> str | None:
    if op is None:
        return None
    reduce_op = getattr(dist, "ReduceOp", None)
    for name in ("SUM", "PRODUCT", "MIN", "MAX", "BAND", "BOR", "BXOR", "AVG"):
        candidate = getattr(reduce_op, name, object())
        if op is candidate or op == candidate:
            return name
    # PREMUL_SUM can be a callable factory rather than a singleton.
    rendered = str(op)
    tail = rendered.rsplit(".", 1)[-1].upper()
    if tail in {"SUM", "PRODUCT", "MIN", "MAX", "BAND", "BOR", "BXOR", "AVG"}:
        return tail
    return _clean_text(rendered, 128)


def _signature_arguments(
    function: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    try:
        signature = inspect.signature(function)
        bound = signature.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except (TypeError, ValueError):
        # Metadata collection must never replace PyTorch's own argument error.
        return dict(kwargs)


def _is_default_group(group: Any, dist: ModuleType) -> bool:
    if group is None:
        return True
    world = getattr(getattr(dist, "group", None), "WORLD", None)
    if world is not None and group is world:
        return True
    try:
        from torch.distributed import distributed_c10d

        member_world = getattr(getattr(distributed_c10d, "GroupMember", None), "WORLD", None)
    except ImportError:
        member_world = None
    return member_world is not None and group is member_world


def _invocation_metadata(
    operation: str,
    function: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    dist: ModuleType,
) -> _Invocation:
    arguments = _signature_arguments(function, args, kwargs)
    tensors = tuple(
        arguments[name]
        for name in _TENSOR_PARAMETERS[operation]
        if name in arguments and arguments[name] is not None
    )
    # Known positional fallbacks cover extension/builtin functions for which
    # inspect.signature may not expose Python parameter names.
    if not tensors and _TENSOR_PARAMETERS[operation]:
        tensor_count = len(_TENSOR_PARAMETERS[operation])
        tensors = tuple(args[:tensor_count])
    group = arguments.get("group")
    if "group" not in arguments:
        group_position = _GROUP_POSITION[operation]
        if len(args) > group_position:
            group = args[group_position]
    async_op = bool(arguments.get("async_op", False))
    reduce_op: str | None = None
    if operation in {"all_reduce", "reduce_scatter_tensor"}:
        op = arguments.get("op", getattr(getattr(dist, "ReduceOp", None), "SUM", None))
        reduce_op = _canonical_reduce_op(op, dist)
    source_rank: int | None = None
    if operation == "broadcast":
        source = arguments.get("src")
        if source is None:
            source = arguments.get("group_src")
        if source is None and len(args) > 1:
            source = args[1]
        if source is not None:
            source_rank = int(source)
    return _Invocation(
        async_op=async_op,
        tensors=tensors,
        reduce_op=reduce_op,
        source_rank=source_rank,
        is_default_group=_is_default_group(group, dist),
    )


class CollectiveInstrumentation:
    """Own an installed set of collective patches and one rank trace writer."""

    def __init__(self, writer: TraceWriter, session_id: str, schema_version: int) -> None:
        if not session_id:
            raise ValueError("session_id may not be empty")
        self.writer = writer
        self.session_id = session_id
        self.schema_version = schema_version
        self._patches: list[_Patch] = []
        self._sequence = 0
        self._sequence_lock = threading.Lock()
        self._metadata_lock = threading.Lock()
        self._metadata_written = False
        self._lifecycle_lock = threading.Lock()
        self._lifecycle_identity: _LifecycleIdentity | None = None
        self._lifecycle_finished = False
        self._thread_state = threading.local()
        self._write_warning_emitted = False

    def _next_sequence(self) -> int:
        with self._sequence_lock:
            sequence = self._sequence
            self._sequence += 1
            return sequence

    def _warn_capture_error(self, error: Exception) -> None:
        if not self._write_warning_emitted:
            self._write_warning_emitted = True
            # A user's warnings-as-errors policy must not change the wrapped
            # collective's behavior.
            with suppress(InstrumentationWarning):
                warnings.warn(
                    f"ShardCut could not persist a trace event: {error}",
                    InstrumentationWarning,
                    stacklevel=3,
                )

    def _emit(self, event: Any) -> None:
        try:
            self.writer.write(event)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self._warn_capture_error(exc)

    def _emit_event(self, **attributes: Any) -> None:
        # Event construction includes inspecting user tensor metadata.  A
        # malformed call must still be rejected by PyTorch itself, not by the
        # recorder a few lines earlier.
        try:
            self._emit(self._event(**attributes))
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self._warn_capture_error(exc)

    def _event(
        self,
        *,
        operation: str,
        phase: str,
        sequence: int,
        invocation: _Invocation,
        stack: list[StackFrame],
        dist: ModuleType,
        error: BaseException | None = None,
    ) -> Any:
        from shardcut.incident.models import CollectiveEvent, EventPhase

        rank, local_rank, world_size = _runtime_identity(dist)
        self._write_rank_metadata(dist, rank, local_rank, world_size)
        return CollectiveEvent(
            schema_version=self.schema_version,
            session_id=self.session_id,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            pid=os.getpid(),
            hostname=_clean_text(socket.gethostname(), 255),
            sequence=sequence,
            process_group="default",
            phase=EventPhase(phase),
            operation=operation,
            async_op=invocation.async_op,
            tensor_metadata=tuple(_tensor_metadata(tensor) for tensor in invocation.tensors),
            reduce_op=invocation.reduce_op,
            source_rank=invocation.source_rank,
            monotonic_ns=time.monotonic_ns(),
            stack=tuple(stack),
            error_type=None if error is None else type(error).__name__,
            error_message=(None if error is None else _clean_text(error, _MAX_ERROR_CHARS)),
        )

    def _write_rank_metadata(
        self,
        dist: ModuleType,
        rank: int,
        local_rank: int,
        world_size: int,
    ) -> None:
        with self._metadata_lock:
            if self._metadata_written:
                return
            try:
                if not bool(dist.is_initialized()):
                    return
            except (AttributeError, RuntimeError):
                return
            try:
                atomic_write_json(
                    self.writer.session_dir / "ranks" / f"rank-{rank:03d}.meta.json",
                    {
                        "schema_version": self.schema_version,
                        "rank": rank,
                        "local_rank": local_rank,
                        "world_size": world_size,
                        "pid": os.getpid(),
                        "backend": str(dist.get_backend()),
                    },
                )
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                self._warn_capture_error(exc)
                return
            self._metadata_written = True

    def _write_lifecycle(self, identity: _LifecycleIdentity, state: str) -> None:
        atomic_write_json(
            self.writer.session_dir / "ranks" / f"rank-{identity.rank:03d}.lifecycle.json",
            {
                "schema_version": self.schema_version,
                "session_id": self.session_id,
                "rank": identity.rank,
                "local_rank": identity.local_rank,
                "world_size": identity.world_size,
                "pid": identity.pid,
                "state": state,
                "monotonic_ns": time.monotonic_ns(),
            },
        )

    def mark_process_started(self) -> None:
        """Durably publish rank ownership without creating a collective event."""

        try:
            import torch.distributed as dist

            rank, local_rank, world_size = _runtime_identity(dist)
            identity = _LifecycleIdentity(
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                pid=os.getpid(),
            )
            with self._lifecycle_lock:
                self._lifecycle_identity = identity
                self._lifecycle_finished = False
                self._write_lifecycle(identity, "active")
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self._warn_capture_error(exc)

    def mark_process_exited(self) -> None:
        """Publish that this rank's Python interpreter reached normal shutdown."""

        owner_pid = os.environ.get("SHARDCUT_CAPTURE_OWNER_PID")
        if owner_pid is not None and owner_pid != str(os.getpid()):
            return
        with self._lifecycle_lock:
            identity = self._lifecycle_identity
            if identity is None or self._lifecycle_finished:
                return
            try:
                self._write_lifecycle(identity, "exited")
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                self._warn_capture_error(exc)
                return
            self._lifecycle_finished = True

    def _wrap(
        self,
        operation: str,
        function: Callable[P, R],
        dist: ModuleType,
    ) -> Callable[P, R]:
        @functools.wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            # Protect against a public API function delegating to a patched
            # distributed_c10d alias.  One logical invocation gets one event.
            if getattr(self._thread_state, "inside", False):
                return function(*args, **kwargs)
            try:
                invocation = _invocation_metadata(
                    operation, function, cast(tuple[Any, ...], args), dict(kwargs), dist
                )
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                self._warn_capture_error(exc)
                return function(*args, **kwargs)
            if not invocation.is_default_group:
                return function(*args, **kwargs)

            self._thread_state.inside = True
            sequence = self._next_sequence()
            try:
                stack = _stack_frames()
            except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
                self._warn_capture_error(exc)
                stack = []
            try:
                self._emit_event(
                    operation=operation,
                    phase="begin",
                    sequence=sequence,
                    invocation=invocation,
                    stack=stack,
                    dist=dist,
                )
                try:
                    result = function(*args, **kwargs)
                except BaseException as exc:
                    self._emit_event(
                        operation=operation,
                        phase="error",
                        sequence=sequence,
                        invocation=invocation,
                        stack=stack,
                        dist=dist,
                        error=exc,
                    )
                    raise
                self._emit_event(
                    operation=operation,
                    phase="return",
                    sequence=sequence,
                    invocation=invocation,
                    stack=stack,
                    dist=dist,
                )
                return result
            finally:
                self._thread_state.inside = False

        wrapped_with_metadata = cast(Any, wrapped)
        wrapped_with_metadata.__shardcut_wrapped__ = True
        wrapped_with_metadata.__shardcut_original__ = function
        return wrapped

    def install(self) -> CollectiveInstrumentation:
        import torch.distributed as dist
        from torch.distributed import distributed_c10d

        modules = (dist, distributed_c10d)
        wrapper_cache: dict[tuple[str, Callable[..., Any]], Callable[..., Any]] = {}
        for module in modules:
            for operation in SUPPORTED_COLLECTIVES:
                current = getattr(module, operation, None)
                if current is None or not callable(current):
                    continue
                if getattr(current, "__shardcut_wrapped__", False):
                    continue
                cache_key = (operation, current)
                wrapper = wrapper_cache.get(cache_key)
                if wrapper is None:
                    wrapper = self._wrap(operation, current, dist)
                    wrapper_cache[cache_key] = wrapper
                self._patches.append(_Patch(module, operation, current))
                setattr(module, operation, wrapper)
        return self

    def uninstall(self) -> None:
        self.mark_process_exited()
        for patch in reversed(self._patches):
            current = getattr(patch.module, patch.attribute, None)
            if getattr(current, "__shardcut_wrapped__", False):
                setattr(patch.module, patch.attribute, patch.original)
        self._patches.clear()
        self.writer.close()

    def disable_after_fork(self) -> None:
        """Detach an inherited recorder in a forked non-rank child."""

        for patch in reversed(self._patches):
            current = getattr(patch.module, patch.attribute, None)
            if getattr(current, "__shardcut_wrapped__", False):
                setattr(patch.module, patch.attribute, patch.original)
        self._patches.clear()
        # Do not let an inherited atexit callback announce that the owning
        # distributed rank exited when only a helper child shuts down.
        self._lifecycle_identity = None
        self._lifecycle_finished = True
        self.writer.close_after_fork()


_installation_lock = threading.Lock()
_active_instrumentation: CollectiveInstrumentation | None = None


def _disable_in_forked_child() -> None:
    global _active_instrumentation
    active, _active_instrumentation = _active_instrumentation, None
    if active is not None:
        active.disable_after_fork()
    os.environ["SHARDCUT_CAPTURE_ENABLED"] = "0"


def install_from_environment() -> CollectiveInstrumentation | None:
    """Install capture exactly once when the ShardCut environment gate is set."""

    enabled = os.environ.get("SHARDCUT_CAPTURE_ENABLED", "").casefold()
    if enabled not in {"1", "true", "yes"}:
        return None
    # ``torchrun`` itself is a Python process and receives the injected
    # environment before it has assigned worker rank variables.  Instrument
    # only its rank-bearing children, never the launcher.
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return None
    owner_pid = os.environ.get("SHARDCUT_CAPTURE_OWNER_PID")
    if owner_pid is not None and owner_pid != str(os.getpid()):
        # Spawned data-loader and helper processes inherit rank variables but
        # are not members of the process group being observed.
        return None
    global _active_instrumentation
    with _installation_lock:
        if _active_instrumentation is not None:
            return _active_instrumentation
        session_id = os.environ.get("SHARDCUT_SESSION_ID")
        if not session_id:
            raise RuntimeError("SHARDCUT_SESSION_ID is required when capture is enabled")
        schema_version = _safe_int("SHARDCUT_SCHEMA_VERSION")
        from shardcut.incident.schema import SCHEMA_VERSION

        if schema_version != SCHEMA_VERSION:
            raise RuntimeError(
                f"capture schema {schema_version} is unsupported; expected {SCHEMA_VERSION}"
            )
        instrumentation = CollectiveInstrumentation(
            writer=TraceWriter.from_environment(),
            session_id=session_id,
            schema_version=schema_version,
        ).install()
        os.environ["SHARDCUT_CAPTURE_OWNER_PID"] = str(os.getpid())
        instrumentation.mark_process_started()
        _active_instrumentation = instrumentation
        register_at_fork = getattr(os, "register_at_fork", None)
        if register_at_fork is not None:
            register_at_fork(after_in_child=_disable_in_forked_child)
        atexit.register(instrumentation.writer.close)
        atexit.register(instrumentation.mark_process_exited)
        return instrumentation


def uninstall_instrumentation() -> None:
    """Restore all patched functions; primarily useful for in-process tests."""

    global _active_instrumentation
    with _installation_lock:
        if _active_instrumentation is None:
            return
        active, _active_instrumentation = _active_instrumentation, None
        active.uninstall()


def record_bootstrap_error(error: BaseException) -> None:
    """Best-effort evidence that Python started but instrumentation did not."""

    session = os.environ.get("SHARDCUT_SESSION_DIR")
    if not session:
        return
    rank_label = os.environ.get("RANK", f"pid-{os.getpid()}")
    if not rank_label.isdecimal():
        rank_label = f"pid-{os.getpid()}"
    path = Path(session).resolve() / "bootstrap-errors" / f"rank-{rank_label}.json"
    atomic_write_json(
        path,
        {
            "schema_version": os.environ.get("SHARDCUT_SCHEMA_VERSION"),
            "rank": os.environ.get("RANK"),
            "pid": os.getpid(),
            "error_type": type(error).__name__,
            "error_message": _clean_text(error, _MAX_ERROR_CHARS),
        },
    )


__all__ = [
    "SUPPORTED_COLLECTIVES",
    "CollectiveInstrumentation",
    "InstrumentationWarning",
    "install_from_environment",
    "record_bootstrap_error",
    "uninstall_instrumentation",
]
