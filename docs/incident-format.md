# Incident format v1

Incidents are directories of JSON and per-rank JSON Lines files. Pickle and executable
deserialization formats are never accepted.

```text
incident/
├── manifest.json
├── environment.json
├── command.json
├── stdout.log
├── stderr.log
├── ranks/rank-000.jsonl
├── ranks/rank-000.meta.json
├── ranks/rank-000.lifecycle.json
├── diagnosis.json
└── status.json
```

Every document and event carries `schema_version: 1`. A parser must reject a larger version instead
of guessing how to interpret it. The storage schema accepts a one-rank trace so an incomplete launch
can still be inspected, but such an incident is explicitly not reducible. Executable distributed
programs in v0.1 require world sizes from 2 through 8.

## Collective events

An event records session and rank identity, local sequence, operation, phase, async flag, tensor
metadata, reduction/source metadata, monotonic time, a short relative stack, and an optional bounded
raw error type/message. Error normalization happens when the failure predicate is derived. Tensor
payloads are never recorded. The rank metadata sidecar records bounded process identity and backend
information used by `inspect`; it is not part of the collective stream. The lifecycle sidecar is
an atomic `active`/`exited` signal used as stronger stall evidence when another rank is blocked. A
quiet active rank is never treated as having omitted a collective.

Each rank writes to its own append-only file. A `begin` line is flushed and synchronized before the
real collective call. A final truncated JSONL line is ignored as recoverable crash damage; malformed
complete lines and oversized inputs are rejected.

## Trust model

All incident paths, JSON fields, stack paths, command arguments, and generated names are untrusted.
Readers use explicit size limits and typed validation. Generated artifact names are allow-listed and
resolved beneath the selected output root.
