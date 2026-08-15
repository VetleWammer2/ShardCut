from __future__ import annotations

import argparse
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operations", type=int, default=100)
    parser.add_argument("--warmup-operations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tensor-size", type=int, default=1024)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend=args.backend, timeout=timedelta(seconds=60))
    tensor = torch.zeros(args.tensor_size, device=device)
    for _ in range(args.warmup_operations):
        dist.all_reduce(tensor)
    if args.backend == "nccl":
        torch.cuda.synchronize(device)
    for _ in range(args.repeats):
        dist.barrier()
        started = time.perf_counter()
        for _ in range(args.operations):
            dist.all_reduce(tensor)
        if args.backend == "nccl":
            torch.cuda.synchronize(device)
        duration = time.perf_counter() - started
        if dist.get_rank() == 0:
            print(f"SHARDCUT_BENCH_DURATION_SECONDS={duration:.9f}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
