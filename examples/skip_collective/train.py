from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def main() -> None:
    backend = os.environ.get("SHARDCUT_EXAMPLE_BACKEND", "gloo")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend=backend, timeout=timedelta(seconds=30))
    rank = dist.get_rank()
    tensor = torch.ones(4096, device=device)
    try:
        for _ in range(3):
            dist.all_reduce(tensor)

        # The final rank takes a valid local path that omits the fourth collective.
        if rank != dist.get_world_size() - 1:
            dist.all_reduce(tensor)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
