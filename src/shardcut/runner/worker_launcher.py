from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from shardcut.util.ports import reserve_local_port


def launch_workers(
    *,
    script: Path,
    world_size: int,
    python_executable: str,
    environment: dict[str, str],
    script_arguments: tuple[str, ...] = (),
) -> int:
    """Launch a local rank set under the caller's existing process group."""

    if not 2 <= world_size <= 8:
        raise ValueError("world_size must be between 2 and 8")
    if not script.is_file():
        raise ValueError(f"worker script does not exist: {script}")
    environment.setdefault("MASTER_ADDR", "127.0.0.1")
    environment.setdefault("MASTER_PORT", str(reserve_local_port()))
    if os.name == "nt":
        environment["USE_LIBUV"] = "0"
    workers: list[subprocess.Popen[bytes]] = []
    try:
        for rank in range(world_size):
            worker_environment = environment.copy()
            worker_environment.update(
                {
                    "RANK": str(rank),
                    "LOCAL_RANK": str(rank),
                    "WORLD_SIZE": str(world_size),
                }
            )
            workers.append(
                subprocess.Popen(
                    [python_executable, str(script), *script_arguments],
                    cwd=script.parent,
                    env=worker_environment,
                    stdin=subprocess.DEVNULL,
                    shell=False,
                )
            )
        exit_codes = [worker.wait() for worker in workers]
    except BaseException:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
        for worker in workers:
            worker.wait()
        raise
    return next((code for code in exit_codes if code != 0), 0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal local rank launcher")
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("script_arguments", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    script_arguments = tuple(args.script_arguments)
    if script_arguments and script_arguments[0] == "--":
        script_arguments = script_arguments[1:]
    return launch_workers(
        script=args.script.resolve(),
        world_size=args.world_size,
        python_executable=sys.executable,
        environment=os.environ.copy(),
        script_arguments=script_arguments,
    )


if __name__ == "__main__":
    raise SystemExit(main())
