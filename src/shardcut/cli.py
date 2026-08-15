from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from shardcut.capture import run_recorded_command
from shardcut.codegen.bundle import write_reproducer_bundle
from shardcut.incident.diagnosis import IncidentDiagnosis, diagnose_incident
from shardcut.incident.models import EventPhase, ParsedIncident
from shardcut.incident.parser import IncidentParseError, load_incident, load_json_object
from shardcut.incident.schema import (
    MAX_WORLD_SIZE,
    SCHEMA_VERSION,
    SchemaValidationError,
    UnsupportedSchemaVersionError,
)
from shardcut.ir.normalize import NormalizationError, incident_to_program
from shardcut.reducer import ReductionConfig, ReductionEngine
from shardcut.runner.base import Outcome, RunnerConfig
from shardcut.runner.gloo import GlooRunner
from shardcut.runner.nccl import NcclRunner
from shardcut.runner.reproducer import (
    ReproducerRunner,
    ReproducerValidationError,
    load_reproducer_spec,
    summarize_verification,
)
from shardcut.runner.torchrun import RunnerEnvironmentError
from shardcut.util.ids import new_incident_id
from shardcut.util.json import atomic_write_json


class CliError(RuntimeError):
    """Expected command-line failure with a concise user-facing message."""


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shardcut",
        description="Turn failed distributed PyTorch runs into executable reproducers.",
    )
    parser.add_argument("--version", action="version", version="ShardCut 0.1.0")
    subcommands = parser.add_subparsers(dest="subcommand", required=True)

    record = subcommands.add_parser("record", help="record an instrumented distributed command")
    record.add_argument("--stall-timeout", type=_positive_float, default=20.0)
    record.add_argument("--output", type=Path, default=Path(".shardcut/incidents"))
    record.add_argument("command", nargs=argparse.REMAINDER)
    record.set_defaults(handler=_record)

    inspect = subcommands.add_parser("inspect", help="inspect a recorded incident")
    inspect.add_argument("incident", type=Path)
    inspect.add_argument("--json", action="store_true", dest="as_json")
    inspect.set_defaults(handler=_inspect)

    reduce = subcommands.add_parser("reduce", help="execute and reduce a symbolic reproducer")
    reduce.add_argument("incident", type=Path)
    reduce.add_argument("--attempts", type=_positive_int, default=3)
    reduce.add_argument("--required-reproductions", type=_positive_int)
    reduce.add_argument("--candidate-timeout", type=_positive_float, default=15.0)
    reduce.add_argument("--max-candidates", type=_positive_int, default=250)
    reduce.add_argument("--backend", choices=("gloo", "nccl"))
    reduce.add_argument("--output", type=Path)
    reduce.set_defaults(handler=_reduce)

    verify = subcommands.add_parser("verify", help="independently verify a generated reproducer")
    verify.add_argument("reproducer", type=Path)
    verify.add_argument("--attempts", type=_positive_int, default=3)
    verify.add_argument("--timeout", type=_positive_float)
    verify.add_argument("--backend", choices=("gloo", "nccl"))
    verify.set_defaults(handler=_verify)
    return parser


def _command_arguments(raw: Sequence[str]) -> tuple[str, ...]:
    command = tuple(raw)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise CliError("record requires a command after '--'")
    return command


def _read_rank_metadata(incident_path: Path) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in _contained_rank_sidecars(
        incident_path,
        "rank-[0-9][0-9][0-9].meta.json",
    ):
        try:
            metadata = load_json_object(path, maximum_bytes=64 * 1024)
            if metadata.get("schema_version") == SCHEMA_VERSION:
                result.append(metadata)
        except (IncidentParseError, SchemaValidationError):
            continue
    return result


def _contained_rank_sidecars(incident_path: Path, pattern: str) -> tuple[Path, ...]:
    ranks_directory = incident_path / "ranks"
    if ranks_directory.is_symlink() or not ranks_directory.is_dir():
        return ()
    try:
        incident_root = incident_path.resolve()
        ranks_root = ranks_directory.resolve()
        ranks_root.relative_to(incident_root)
    except (OSError, RuntimeError, ValueError):
        return ()
    paths: list[Path] = []
    for path in sorted(ranks_directory.glob(pattern)):
        try:
            if path.is_symlink() or not path.is_file():
                continue
            resolved = path.resolve()
            resolved.relative_to(ranks_root)
            paths.append(resolved)
            if len(paths) >= MAX_WORLD_SIZE:
                break
        except (OSError, RuntimeError, ValueError):
            continue
    return tuple(paths)


def _read_rank_lifecycle(incident: ParsedIncident) -> dict[int, str]:
    required = {
        "schema_version",
        "session_id",
        "rank",
        "local_rank",
        "world_size",
        "pid",
        "state",
        "monotonic_ns",
    }
    expected_world_size = incident.world_size
    expected_session = incident.manifest.get("session_id")
    observed_world_size: int | None = None
    result: dict[int, str] = {}
    for path in _contained_rank_sidecars(
        incident.path,
        "rank-[0-9][0-9][0-9].lifecycle.json",
    ):
        try:
            document = load_json_object(path, maximum_bytes=16 * 1024)
        except (IncidentParseError, SchemaValidationError):
            continue
        if set(document) != required or document.get("schema_version") != SCHEMA_VERSION:
            continue
        integer_fields = ("rank", "local_rank", "world_size", "pid", "monotonic_ns")
        if any(
            not isinstance(document.get(name), int) or isinstance(document.get(name), bool)
            for name in integer_fields
        ):
            continue
        rank = int(document["rank"])
        local_rank = int(document["local_rank"])
        world_size = int(document["world_size"])
        pid = int(document["pid"])
        monotonic_ns = int(document["monotonic_ns"])
        session_id = document["session_id"]
        state = document["state"]
        filename_rank = int(path.name[5:8])
        if (
            rank != filename_rank
            or not 1 <= world_size <= MAX_WORLD_SIZE
            or not 0 <= rank < world_size
            or not 0 <= local_rank < world_size
            or pid < 1
            or monotonic_ns < 0
            or not isinstance(session_id, str)
            or not session_id
            or len(session_id) > 256
            or not isinstance(state, str)
            or state not in {"active", "exited"}
            or (expected_world_size is not None and world_size != expected_world_size)
            or (isinstance(expected_session, str) and session_id != expected_session)
            or (observed_world_size is not None and world_size != observed_world_size)
        ):
            continue
        observed_world_size = world_size
        result[rank] = str(state)
    return result


def _backend_for_incident(incident: ParsedIncident) -> str | None:
    for document in (incident.manifest, incident.environment):
        backend = document.get("backend")
        if backend in {"gloo", "nccl"}:
            return str(backend)
    backends = {
        value.get("backend")
        for value in _read_rank_metadata(incident.path)
        if value.get("backend") in {"gloo", "nccl"}
    }
    if len(backends) == 1:
        return str(next(iter(backends)))
    device_types = {
        tensor.device_type
        for events in incident.events_by_rank.values()
        for event in events
        for tensor in event.tensor_metadata
    }
    if device_types == {"cpu"}:
        return "gloo"
    if device_types == {"cuda"}:
        return "nccl"
    return None


def _rank_progress_states(incident: ParsedIncident) -> dict[str, str]:
    result: dict[str, str] = {}
    for rank, events in incident.events_by_rank.items():
        if not events:
            result[str(rank)] = "observed_without_events"
            continue
        latest = events[-1]
        if latest.phase is EventPhase.ERROR:
            state = "collective_error"
        elif latest.phase is EventPhase.BEGIN:
            state = "inside_collective"
        else:
            state = "collective_returned"
        result[str(rank)] = state
    return result


def _rank_process_states(incident: ParsedIncident) -> dict[str, str]:
    lifecycle = _read_rank_lifecycle(incident)
    world_size = incident.world_size
    ranks = range(world_size) if world_size is not None else sorted(lifecycle)
    active_state = "active" if incident.status.get("state") == "recording" else "active_at_cleanup"
    return {
        str(rank): (
            "exited"
            if lifecycle.get(rank) == "exited"
            else active_state
            if lifecycle.get(rank) == "active"
            else "unobserved"
        )
        for rank in ranks
    }


def _finalize_diagnosis(incident_path: Path) -> tuple[ParsedIncident, IncidentDiagnosis]:
    incident = load_incident(incident_path)
    diagnosis = diagnose_incident(incident)
    backend = _backend_for_incident(incident)
    atomic_write_json(incident_path / "diagnosis.json", diagnosis.to_dict())
    manifest = dict(incident.manifest)
    manifest.update(
        {
            "world_size": diagnosis.world_size,
            "ranks_observed": list(diagnosis.ranks_observed),
            "backend": backend,
        }
    )
    atomic_write_json(incident_path / "manifest.json", manifest)
    status = dict(incident.status)
    status["rank_process_states"] = _rank_process_states(incident)
    status["rank_progress_states"] = _rank_progress_states(incident)
    atomic_write_json(incident_path / "status.json", status)
    return load_incident(incident_path), diagnosis


def _record(args: argparse.Namespace) -> int:
    command = _command_arguments(args.command)
    incident_id = new_incident_id()
    output_root = args.output.resolve()
    incident_path = output_root / incident_id
    if incident_path.exists():
        raise CliError(f"incident directory already exists: {incident_path}")
    print(f"Recording: {shlex.join(command)}")
    print(f"Incident: {incident_path}")
    result = run_recorded_command(
        command,
        incident_dir=incident_path,
        incident_id=incident_id,
        stall_timeout=args.stall_timeout,
        working_directory=Path.cwd(),
        base_environment=os.environ,
        warning_sink=lambda message: print(f"ShardCut warning: {message}", file=sys.stderr),
    )
    _incident, diagnosis = _finalize_diagnosis(incident_path)
    if result.stalled:
        print("Collective progress stopped.")
    elif result.exit_code == 0:
        print("Target command completed.")
    else:
        print(f"Target command exited with code {result.exit_code}.")
    if diagnosis.predicate is not None:
        print(
            "Failure captured: "
            f"{diagnosis.predicate.category.value} at sequence "
            f"{diagnosis.predicate.sequence}"
        )
    print(f"Incident captured: {incident_path}")
    if result.stalled:
        return 124
    if result.exit_code is None:
        return 1
    return result.exit_code if 0 <= result.exit_code <= 255 else 1


def _command_text(command: Mapping[str, Any]) -> str:
    raw = command.get("argv")
    if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
        return "<unavailable>"
    return _terminal_text(shlex.join(raw))


def _terminal_text(value: object, *, maximum_characters: int = 4096) -> str:
    """Render untrusted incident data without emitting terminal control codes."""

    if maximum_characters < 1:
        raise ValueError("maximum_characters must be positive")
    raw = str(value)
    truncated = len(raw) > maximum_characters
    raw = raw[:maximum_characters]
    replacements = {"\n": r"\n", "\r": r"\r", "\t": r"\t"}
    rendered: list[str] = []
    for character in raw:
        replacement = replacements.get(character)
        if replacement is not None:
            rendered.append(replacement)
            continue
        if unicodedata.category(character).startswith("C"):
            codepoint = ord(character)
            if codepoint <= 0xFF:
                rendered.append(f"\\x{codepoint:02x}")
            elif codepoint <= 0xFFFF:
                rendered.append(f"\\u{codepoint:04x}")
            else:
                rendered.append(f"\\U{codepoint:08x}")
            continue
        rendered.append(character)
    if truncated:
        rendered.append("...[truncated]")
    return "".join(rendered)


def _inspection_payload(
    incident: ParsedIncident, diagnosis: IncidentDiagnosis
) -> dict[str, object]:
    process_status = dict(incident.status)
    process_status["rank_process_states"] = _rank_process_states(incident)
    process_status["rank_progress_states"] = _rank_progress_states(incident)
    return {
        **diagnosis.to_dict(),
        "command": dict(incident.command),
        "backend": _backend_for_incident(incident),
        "process_status": process_status,
        "truncated_rank_files": list(incident.truncated_rank_files),
    }


def _inspect(args: argparse.Namespace) -> int:
    incident = load_incident(args.incident)
    diagnosis = diagnose_incident(incident)
    if args.as_json:
        print(json.dumps(_inspection_payload(incident, diagnosis), indent=2, sort_keys=True))
        return 0
    print(f"Incident: {_terminal_text(incident.incident_id)}")
    print(f"Command: {_command_text(incident.command)}")
    print(f"Backend: {_backend_for_incident(incident) or 'unknown'}")
    print(f"World size: {diagnosis.world_size if diagnosis.world_size is not None else 'unknown'}")
    ranks = ", ".join(str(rank) for rank in diagnosis.ranks_observed) or "none"
    print(f"Ranks observed: {ranks}")
    print(
        "Process exit: "
        f"state={_terminal_text(incident.status.get('state', 'unknown'))}, "
        f"code={_terminal_text(incident.status.get('exit_code', 'unknown'))}"
    )
    process_states = _rank_process_states(incident)
    if isinstance(process_states, Mapping):
        print(
            "Rank processes: "
            + ", ".join(f"rank {rank}={state}" for rank, state in process_states.items())
        )
    states = _rank_progress_states(incident)
    if isinstance(states, Mapping):
        print(
            "Rank progress: " + ", ".join(f"rank {rank}={state}" for rank, state in states.items())
        )
    print(
        f"Collectives: {diagnosis.collective_count} normalized invocations "
        f"({diagnosis.raw_event_count} raw events)"
    )
    frontier = diagnosis.first_inconsistent_sequence
    print(f"First inconsistent sequence: {frontier if frontier is not None else 'none'}")
    category = diagnosis.failure_category
    print(f"Failure category: {category.value if category is not None else 'UNSUPPORTED'}")
    print("Rank groups:")
    for rank_class in diagnosis.rank_classes:
        frontier_operation = _terminal_text(rank_class.frontier_operation or "<missing>")
        print(
            f"  {_terminal_text(rank_class.label)}: ranks {list(rank_class.ranks)}; "
            f"frontier={frontier_operation}"
        )
    print(f"Reducible: {'yes' if diagnosis.reducible else 'no'}")
    if diagnosis.unsupported_reason is not None:
        print(f"Unsupported reason: {_terminal_text(diagnosis.unsupported_reason)}")
    return 0


def _select_backend(incident: ParsedIncident, requested: str | None) -> str:
    if requested is not None:
        return requested
    recorded = _backend_for_incident(incident)
    if recorded is not None:
        return recorded
    if torch.cuda.is_available() and torch.distributed.is_nccl_available():
        return "nccl"
    print("ShardCut warning: backend was not recorded; using Gloo.", file=sys.stderr)
    return "gloo"


def _runner(backend: str, predicate: Any, timeout: float) -> GlooRunner | NcclRunner:
    if backend == "gloo":
        return GlooRunner(predicate, timeout_seconds=timeout)
    return NcclRunner(predicate, timeout_seconds=timeout)


def _default_reproducer_root(incident_path: Path) -> Path:
    parent = incident_path.resolve().parent
    if parent.name == "incidents":
        return parent.parent / "reproducers"
    return Path.cwd() / ".shardcut" / "reproducers"


def _reduce(args: argparse.Namespace) -> int:
    incident = load_incident(args.incident)
    diagnosis = diagnose_incident(incident)
    if not diagnosis.reducible or diagnosis.predicate is None:
        reason = diagnosis.unsupported_reason or "no supported failure predicate"
        raise CliError(f"incident is not reducible: {reason}")
    program = incident_to_program(incident)
    backend = _select_backend(incident, args.backend)
    required = args.required_reproductions
    if required is not None and required > args.attempts:
        raise CliError("--required-reproductions cannot exceed --attempts")
    runner = _runner(backend, diagnosis.predicate, args.candidate_timeout)
    engine = ReductionEngine(
        runner,
        ReductionConfig(
            attempts=args.attempts,
            required_reproductions=required,
            max_candidates=args.max_candidates,
        ),
    )
    print("Preserving failure:")
    print(f"  {diagnosis.predicate.category.value} at sequence {diagnosis.predicate.sequence}")
    result = engine.reduce(program, diagnosis.predicate)
    if not result.verified:
        print(f"Reduction failed: {result.verification_outcome.value}", file=sys.stderr)
        for index, attempt in enumerate(result.verification_attempts, start=1):
            print(f"  attempt {index}: {attempt.outcome.value} - {attempt.reason}", file=sys.stderr)
        return 3
    output_root = (
        args.output.resolve()
        if args.output is not None
        else _default_reproducer_root(incident.path)
    )
    bundle = write_reproducer_bundle(
        output_root=output_root,
        incident_id=incident.incident_id,
        result=result,
        source_environment=incident.environment,
        backend=backend,
        candidate_timeout_seconds=args.candidate_timeout,
        source_trace_event_count=incident.event_count,
    )
    print("Reduction:")
    print(f"  ranks       {program.world_size} -> {result.program.world_size}")
    print(f"  collectives {program.operation_count} -> {result.program.operation_count}")
    print(f"  tensor size {program.tensor_size_estimate} -> {result.program.tensor_size_estimate}")
    print(f"Candidates: {result.stats.candidate_count}; cache hits: {result.stats.cache_hits}")
    if result.stats.budget_exhausted:
        print("Candidate budget exhausted after producing the verified result.")
    print("Generated:")
    print(f"  {bundle.repro}")
    print(f"  {bundle.test_repro}")
    print(f"  {bundle.proof}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    spec = load_reproducer_spec(args.reproducer, backend_override=args.backend)
    required = spec.required_reproductions_for(args.attempts)
    raw_timeout = spec.proof.get("candidate_timeout_seconds", 15.0)
    if not isinstance(raw_timeout, int | float) or isinstance(raw_timeout, bool):
        raise ReproducerValidationError("proof candidate_timeout_seconds must be numeric")
    timeout = args.timeout if args.timeout is not None else float(raw_timeout)
    config = RunnerConfig(backend=spec.backend, timeout_seconds=timeout)
    runner = ReproducerRunner(spec, config)
    outcomes: list[Outcome] = []
    for attempt_number in range(1, args.attempts + 1):
        result = runner.run()
        outcomes.append(result.outcome)
        print(f"Attempt {attempt_number}: {result.outcome.value} - {result.reason}")
    summary = summarize_verification(
        outcomes,
        required_successful_reproductions=required,
    )
    print(
        f"Successful reproductions: {summary.successful_reproductions}/"
        f"{summary.attempt_count} (required {summary.required_successful_reproductions})"
    )
    print(f"Deterministic: {'yes' if summary.deterministic else 'no'}")
    exit_code = {
        Outcome.REPRODUCED: 0,
        Outcome.NOT_REPRODUCED: 1,
        Outcome.INCONCLUSIVE: 2,
    }[summary.outcome]
    print(summary.outcome.value)
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (
        CliError,
        IncidentParseError,
        SchemaValidationError,
        UnsupportedSchemaVersionError,
        NormalizationError,
        ReproducerValidationError,
        RunnerEnvironmentError,
        OSError,
        ValueError,
    ) as error:
        print(f"shardcut: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("shardcut: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
