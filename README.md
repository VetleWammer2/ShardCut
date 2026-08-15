# ShardCut

Turn failed distributed PyTorch runs into minimal, executable reproducers.

A four-rank job hangs because one rank skips a collective. ShardCut records the incident, reduces
the trace to the smallest verified rank program it can find, and generates a standalone `repro.py`
that preserves the structural failure without importing the original project.

ShardCut v0.1 focuses on explicit eager-mode `torch.distributed` collective traces and structural
desynchronization. It does not claim to diagnose every DDP or NCCL failure.

## The problem

A distributed hang often leaves a large training repository, several workers, and backend error
text that describes a symptom rather than the rank-level disagreement. Sharing that environment is
hard; reducing the source program automatically is unreliable.

ShardCut instead records metadata-only collective events, creates a typed symbolic program, and
accepts a smaller candidate only after executing it and observing the same normalized predicate.

## A 60-second example

This is a real CPU/Gloo session from the two-rank order-mismatch example. The validation host's
Windows PyTorch wheel lacked libuv support in `torchrun`, so this transcript uses ShardCut's local
rank launcher; capture, reduction, generated code, and verification are the same paths used for an
arbitrary recorded command.

```console
> $env:TORCH_CPP_LOG_LEVEL = "ERROR"
> python -m shardcut record --stall-timeout 1 --output .shardcut\readme2-incidents -- python -m shardcut.runner.worker_launcher --world-size 2 --script examples/order_mismatch/train.py
Recording: python -m shardcut.runner.worker_launcher --world-size 2 --script examples/order_mismatch/train.py
Incident: C:\workspace\shardcut\.shardcut\readme2-incidents\01M02STX4K0S18QCQGNBFFC6FX
Collective progress stopped.
Failure captured: COLLECTIVE_KIND_MISMATCH at sequence 1
Incident captured: C:\workspace\shardcut\.shardcut\readme2-incidents\01M02STX4K0S18QCQGNBFFC6FX

> python -m shardcut inspect .shardcut\readme2-incidents\01M02STX4K0S18QCQGNBFFC6FX
Incident: 01M02STX4K0S18QCQGNBFFC6FX
Command: python -m shardcut.runner.worker_launcher --world-size 2 --script examples/order_mismatch/train.py
Backend: gloo
World size: 2
Ranks observed: 0, 1
Process exit: state=captured, code=3221225786
Rank processes: rank 0=active_at_cleanup, rank 1=active_at_cleanup
Rank progress: rank 0=inside_collective, rank 1=inside_collective
Collectives: 4 normalized invocations (6 raw events)
First inconsistent sequence: 1
Failure category: COLLECTIVE_KIND_MISMATCH
Rank groups:
  normal: ranks [0]; frontier=all_reduce
  divergent: ranks [1]; frontier=broadcast
Reducible: yes

> python -m shardcut reduce .shardcut\readme2-incidents\01M02STX4K0S18QCQGNBFFC6FX --attempts 1 --candidate-timeout 8 --backend gloo --output .shardcut\readme2-reproducers
Preserving failure:
  COLLECTIVE_KIND_MISMATCH at sequence 1
Reduction:
  ranks       2 -> 2
  collectives 4 -> 2
  tensor size 64 -> 2
Candidates: 6; cache hits: 0
Generated:
  C:\workspace\shardcut\.shardcut\readme2-reproducers\01M02STX4K0S18QCQGNBFFC6FX\repro.py
  C:\workspace\shardcut\.shardcut\readme2-reproducers\01M02STX4K0S18QCQGNBFFC6FX\test_repro.py
  C:\workspace\shardcut\.shardcut\readme2-reproducers\01M02STX4K0S18QCQGNBFFC6FX\proof.json

> python -m shardcut verify .shardcut\readme2-reproducers\01M02STX4K0S18QCQGNBFFC6FX\repro.py --attempts 3 --timeout 8
Attempt 1: REPRODUCED - observed predicate matches proof.json
Attempt 2: REPRODUCED - observed predicate matches proof.json
Attempt 3: REPRODUCED - observed predicate matches proof.json
REPRODUCED
```

The recorded command returned status 124, ShardCut's confirmed-stall status.

On a supported Linux installation, record the same example through the normal user-facing command:

```bash
shardcut record --stall-timeout 5 -- \
  torchrun --standalone --nproc-per-node=2 examples/order_mismatch/train.py
```

The recorder always prints the finalized incident path. `reduce` writes `repro.py`, `test_repro.py`,
`proof.json`, `environment.json`, and a short artifact README. Generated incidents are intentionally
not committed.

The three mandatory examples were also run through the complete Gloo loop on the validation host:

| Example | Ranks | Rank-operations | Tensor elements | Independent verify |
| --- | ---: | ---: | ---: | --- |
| Missing collective | 4 -> 2 | 15 -> 1 | 61,440 -> 1 | 3/3 reproduced |
| Order mismatch | 2 -> 2 | 4 -> 2 | 64 -> 2 | 3/3 reproduced |
| Metadata mismatch | 2 -> 2 | 4 -> 2 | 5 -> 2 | 3/3 reproduced |

NCCL smoke testing was not executed on the validation host because no suitable NVIDIA GPU was
available. The repository includes `scripts/run_gpu_smoke.sh`; no NCCL compatibility result is
claimed from the Gloo runs above.

## Installation

ShardCut requires Linux, Python 3.11 or newer, and a stable PyTorch with distributed support. NCCL
is the production backend; Gloo is the CPU development and CI backend.

```bash
git clone https://github.com/VetleWammer2/ShardCut.git
cd ShardCut
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

PyPI publication is outside the v0.1 scope.

The runtime declaration stays broad at `torch>=2.1` because ShardCut uses documented distributed
APIs rather than release-private internals. CI currently validates the latest stable CPU wheel;
older stable releases are not yet matrix-tested, and NCCL validation remains separate.

## Supported scope

Captured and replayed collectives:

- `all_reduce`
- `broadcast`
- `barrier`
- `all_gather_into_tensor`
- `reduce_scatter_tensor`

Structural failure predicates:

- missing collective;
- collective order mismatch;
- metadata mismatch in shape, dtype, broadcast source, or reduction operation;
- matching normalized exception raised by a wrapped collective.

Capture is limited to the default process group, eager Python APIs, one machine, and 2–8 workers.
Public `torch.distributed` functions and corresponding `distributed_c10d` aliases are patched where
PyTorch exposes them.

## How capture works

`shardcut record` prepends a package-owned `sitecustomize.py` directory to the child-only
`PYTHONPATH`. The hook is inert unless the namespaced `SHARDCUT_CAPTURE_ENABLED` session variable is
set. Existing startup instrumentation is detected and reported before ShardCut takes temporary
precedence; the conflicting module is neither modified nor imported by the recorder.

Each rank appends to its own JSONL file. A metadata-only `begin` record is flushed and synchronized
before the real collective runs; return and error records follow without changing arguments,
results, exceptions, or `Work` objects. A quiet active rank never arms the stall timer. The parent
requires stronger evidence, such as incompatible unmatched begins or a rank lifecycle exit while a
peer remains inside the expected collective.

## Verified reduction

```mermaid
flowchart LR
    A[Unmodified distributed job] --> B[Versioned per-rank trace]
    B --> C[Typed symbolic program]
    C --> D[Structural predicate]
    D --> E[Executed candidate reduction]
    E --> F[Standalone repro + proof]
    F --> G[Independent verification]
```

Rank equivalence first proposes one representative per behavior class. Delta debugging removes
prefixes, suffixes, chunks, and individual operations. Tensor transforms shrink shapes and simplify
nonessential metadata while retaining fields that define a mismatch. Candidate results are cached
by a stable hash within one bounded reduction session. By default, the final candidate must
reproduce on all three configured verification attempts; a lower explicit
`--required-reproductions` threshold is recorded in the proof. The `deterministic` field remains
true only when every configured attempt reproduced, so an accepted flaky result is never presented
as deterministic. Inconclusive runs never count as success.

Both `shardcut verify --attempts N` and the generated `test_repro.py` apply the proof's
`required_successful_reproductions` threshold across fresh, independent executions. If that field is
absent from an early schema-v1 bundle, verification retains the legacy rule that every attempt in
the current invocation must reproduce. The standalone test uses the recorded
`verification_attempt_count`; older bundles without that count run once, matching their original
behavior.

## Generated output

The reproducer imports only Python's standard library and PyTorch. It initializes a bounded default
process group, creates deterministic tensors, and spells out rank-specific collective behavior. The
proof records the source and reduced predicates, size deltas, candidate/cache counts, every final
attempt, backend, artifact hashes, and uncertainty notes.

Run the generated test directly when sharing an artifact:

```bash
python -m pytest path/to/reproducer/test_repro.py
```

## Current limitations

ShardCut does not rewrite the original source or retain tensor values. Multi-node runs, non-default
groups, FSDP, DeepSpeed, Megatron-LM, pipeline/tensor/expert parallelism, numerical drift, CUDA
kernels, timing races, and topology-dependent NCCL diagnosis are outside v0.1. Async calls record
invocation and immediate API return, not later `Work` completion. Direct `ProcessGroup` and custom
C++ call paths cannot be reliably intercepted.

See [the complete limitations](docs/limitations.md) and [incident format](docs/incident-format.md).

## Development

```bash
python -m pip install -r requirements-dev.lock
python -m pip install -e .
python -m ruff format --check .
python -m ruff check .
python -m mypy src/shardcut
python -m pytest
python -m build
```

Run `python scripts/benchmark_capture.py` to measure capture overhead on the current machine. The
harness reports raw durations and environment metadata; this project makes no unmeasured overhead
claim. See [CONTRIBUTING.md](CONTRIBUTING.md) for process and test expectations.

## Roadmap

The next recommended milestone is stronger coverage of supported PyTorch versions and NCCL hardware,
followed by carefully scoped non-default process-group traces. Framework-specific integrations and
source rewriting remain separate future decisions, not implied v0.1 support.
