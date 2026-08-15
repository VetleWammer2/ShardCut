# Design

ShardCut v0.1 reduces a recorded symbolic collective program, not the user's Python source. This
keeps the generated artifact independent of models, datasets, checkpoints, and the original
repository.

```mermaid
flowchart LR
    A[Unmodified torchrun command] --> B[sitecustomize capture]
    B --> C[Per-rank JSONL traces]
    C --> D[Validated incident and normalized IR]
    D --> E[Structural failure predicate]
    E --> F[Executed rank / sequence / tensor reduction]
    F --> G[Standalone repro.py and proof.json]
    G --> H[Independent verify]
```

## Boundaries

- Capture owns PyTorch monkey-patching and append-only event durability.
- Incident parsing owns the untrusted JSON boundary and schema validation.
- The IR owns typed rank programs independent of JSON and PyTorch patching.
- Predicates describe the exact structural property a candidate must preserve.
- Reducers propose pure transformations through a runner interface.
- Real runners isolate rendezvous state, processes, ports, logs, and timeouts.
- Code generation consumes only the reduced IR and emits standard-library-plus-PyTorch code.

The reducer never accepts a transformation from static comparison alone. Static structure selects a
candidate; an execution outcome decides whether it survives.

## Stall evidence

Silence is not a collective stall. A durable unmatched `begin` on one rank while another rank is
merely quiet, active, or not yet observed does not arm a timer. Stronger evidence is required:
incompatible unmatched begins, or an atomic lifecycle signal showing that another rank exited
without entering the expected collective. Any valid trace or lifecycle progress resets the
confirmation window. Long inter-rank compute skew is therefore not classified as a collective
stall.

## Candidate isolation

Every real candidate gets a new temporary directory and loopback rendezvous port and is launched in
a new operating-system process group. Output is bounded in memory. Timeout and cleanup paths are
idempotent and terminate descendants before returning.
