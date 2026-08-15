"""Automatic worker bootstrap, imported by Python only during ``record``.

The containing directory is prepended to the child process's ``PYTHONPATH``.
Outside an explicitly enabled ShardCut session this module has no side
effects and does not import PyTorch.
"""

from __future__ import annotations

import os
import sys


def _capture_enabled() -> bool:
    return os.environ.get("SHARDCUT_CAPTURE_ENABLED", "").casefold() in {
        "1",
        "true",
        "yes",
    }


if _capture_enabled():
    try:
        from shardcut.capture.instrumentation import install_from_environment

        install_from_environment()
    except Exception as exc:  # Python must still start so the incident is inspectable.
        try:
            from shardcut.capture.instrumentation import record_bootstrap_error

            record_bootstrap_error(exc)
        except Exception as record_error:
            print(
                "ShardCut could not persist bootstrap diagnostics: "
                f"{type(record_error).__name__}: {record_error}",
                file=sys.stderr,
                flush=True,
            )
        print(
            f"ShardCut capture bootstrap failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
