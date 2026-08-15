# Missing collective

Four ranks complete three reductions. The final rank then omits a fourth `all_reduce`.

```bash
set +e
shardcut record --stall-timeout 5 --output .shardcut/incidents -- \
  torchrun --standalone --nproc-per-node=4 examples/skip_collective/train.py
record_status=$?
set -e
test "$record_status" -ne 0

# Paste the incident path printed by record.
INCIDENT=.shardcut/incidents/PASTE_INCIDENT_ID
shardcut inspect "$INCIDENT"
shardcut reduce "$INCIDENT" --backend gloo
shardcut verify ".shardcut/reproducers/$(basename "$INCIDENT")/repro.py" --attempts 3
```

The workload is expected to return nonzero; status 124 specifically means the recorder confirmed a
structural stall and cleaned up the process group. For the complete NCCL flow on a machine with four visible GPUs, run
`scripts/run_gpu_smoke.sh`; it selects NCCL for recording, reduction, and verification.
