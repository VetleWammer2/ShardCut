# Contributing to ShardCut

ShardCut deliberately keeps its first release narrow: explicit eager-mode
`torch.distributed` collectives on one machine. Changes should preserve that reliable loop before
expanding scope.

## Development setup

Use Python 3.11 or newer in a virtual environment with a stable PyTorch release:

```bash
python -m pip install -r requirements-dev.lock
python -m pip install -e .
```

Run the same checks as CI:

```bash
python -m ruff format --check .
python -m ruff check .
python -m mypy src/shardcut
python -m pytest
python -m build
```

Distributed tests must have bounded timeouts and must clean up all descendants. Do not commit
incident or reproducer directories: they commonly contain machine-specific command metadata.

## Pull requests

Keep changes focused, add tests at the appropriate boundary, and document any newly supported or
unsupported call path. A reduction transformation is not valid unless a real or deterministic fake
runner executes every candidate and checks the predicate.
