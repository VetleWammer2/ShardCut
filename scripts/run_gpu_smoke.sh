#!/usr/bin/env bash
set -euo pipefail

python - <<'PY'
import platform
import sys

import torch

print(f"machine={platform.platform()}")
print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"cuda={torch.version.cuda}")
print(f"gpu_count={torch.cuda.device_count()}")
for index in range(torch.cuda.device_count()):
    print(f"gpu_{index}={torch.cuda.get_device_name(index)}")
if not torch.distributed.is_nccl_available() or torch.cuda.device_count() < 4:
    raise SystemExit("NCCL and four visible GPUs are required for the complete smoke test")
PY

export SHARDCUT_EXAMPLE_BACKEND=nccl
run_root=".shardcut/gpu-smoke/$(date -u +%Y%m%dT%H%M%SZ)"
for example in skip_collective order_mismatch metadata_mismatch; do
  processes=2
  if [[ "$example" == "skip_collective" ]]; then
    processes=4
  fi
  incident_root="${run_root}/${example}/incidents"
  reproducer_root="${run_root}/${example}/reproducers"
  set +e
  python -m shardcut record --stall-timeout 10 --output "$incident_root" -- \
    torchrun --standalone --nproc-per-node="$processes" "examples/${example}/train.py"
  record_status=$?
  set -e
  if [[ $record_status -eq 0 ]]; then
    echo "Expected the ${example} workload to fail or stall" >&2
    exit 1
  fi
  incident="$(find "$incident_root" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
  python -m shardcut inspect "$incident"
  python -m shardcut reduce "$incident" --backend nccl --attempts 3 \
    --candidate-timeout 15 --max-candidates 250 --output "$reproducer_root"
  repro="$(find "$reproducer_root" -name repro.py -type f | sort | tail -n 1)"
  python -m shardcut verify "$repro" --backend nccl --attempts 3 --timeout 15
done

echo "NCCL smoke artifacts: ${run_root}"
