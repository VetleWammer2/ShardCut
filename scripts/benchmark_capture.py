from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

_DURATION = re.compile(r"SHARDCUT_BENCH_DURATION_SECONDS=([0-9.]+)")


def _run(command: list[str], root: Path, *, expected_repeats: int) -> tuple[tuple[float, ...], str]:
    completed = subprocess.run(
        command,
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    output = completed.stdout + "\n" + completed.stderr
    durations = tuple(float(value) for value in _DURATION.findall(output))
    if completed.returncode != 0 or len(durations) != expected_repeats:
        raise RuntimeError(f"benchmark command failed ({completed.returncode}):\n{output}")
    return durations, output


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure ShardCut collective capture overhead")
    parser.add_argument("--operations", type=int, default=100)
    parser.add_argument("--warmup-operations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--tensor-size", type=int, default=1024)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.operations < 1 or args.warmup_operations < 0 or args.repeats < 1:
        parser.error("operations/repeats must be positive and warmup operations non-negative")
    if not 2 <= args.world_size <= 8:
        parser.error("world size must be between 2 and 8")
    if args.tensor_size < 1:
        parser.error("tensor size must be positive")

    root = Path(__file__).resolve().parents[1]
    workload = [
        sys.executable,
        "-m",
        "shardcut.runner.worker_launcher",
        "--world-size",
        str(args.world_size),
        "--script",
        str(root / "benchmarks" / "collective_microbench.py"),
        "--",
        "--operations",
        str(args.operations),
        "--warmup-operations",
        str(args.warmup_operations),
        "--repeats",
        str(args.repeats),
        "--tensor-size",
        str(args.tensor_size),
        "--backend",
        args.backend,
    ]
    baseline_samples, _ = _run(workload, root, expected_repeats=args.repeats)
    with tempfile.TemporaryDirectory(prefix="shardcut-benchmark-") as temporary:
        instrumented_command = [
            sys.executable,
            "-m",
            "shardcut",
            "record",
            "--stall-timeout",
            "30",
            "--output",
            str(Path(temporary) / "incidents"),
            "--",
            *workload,
        ]
        instrumented_samples, _ = _run(
            instrumented_command,
            root,
            expected_repeats=args.repeats,
        )

    baseline = statistics.median(baseline_samples)
    instrumented = statistics.median(instrumented_samples)

    result = {
        "schema_version": 1,
        "operation_count": args.operations,
        "operation_count_scope": "per_rank_per_repeat",
        "aggregate_timed_collective_calls": args.operations * args.world_size * args.repeats,
        "warmup_operation_count_per_rank": args.warmup_operations,
        "repeats": args.repeats,
        "backend": args.backend,
        "world_size": args.world_size,
        "tensor_size": args.tensor_size,
        "baseline_duration_seconds": baseline,
        "instrumented_duration_seconds": instrumented,
        "baseline_duration_samples_seconds": baseline_samples,
        "instrumented_duration_samples_seconds": instrumented_samples,
        "relative_overhead": (instrumented / baseline) - 1.0,
        "machine": platform.platform(),
        "hostname": platform.node(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_count": torch.cuda.device_count(),
        "gpu_names": [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ],
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
