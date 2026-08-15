from __future__ import annotations

from shardcut.ir.models import (
    CollectiveKind,
    CollectiveOperation,
    DistributedProgram,
    RankProgram,
    TensorSpec,
)
from shardcut.reducer.cache import CandidateCache
from shardcut.util.hashing import candidate_hash, stable_hash


def _program(rank_order: tuple[int, ...] = (0, 1)) -> DistributedProgram:
    spec = TensorSpec(shape=(8,), dtype="float32", device_type="cpu")
    operation = CollectiveOperation(
        sequence=0,
        kind=CollectiveKind.ALL_REDUCE,
        tensor_specs=(spec,),
        reduce_op="SUM",
    )
    ranks = {rank: RankProgram(rank, (operation,)) for rank in rank_order}
    return DistributedProgram(world_size=2, ranks=ranks)


def test_candidate_hash_is_stable_and_includes_runner_configuration() -> None:
    first = candidate_hash(_program((0, 1)), {"backend": "gloo", "timeout": 5})
    reordered = candidate_hash(_program((1, 0)), {"timeout": 5, "backend": "gloo"})
    other_backend = candidate_hash(_program(), {"backend": "nccl", "timeout": 5})

    assert first == reordered
    assert first != other_backend
    assert stable_hash({"b": 2, "a": 1}) == stable_hash({"a": 1, "b": 2})


def test_candidate_cache_is_bounded_lru_and_tracks_hits() -> None:
    cache: CandidateCache[str] = CandidateCache(max_entries=2)
    cache.put("a", "A")
    cache.put("b", "B")
    assert cache.get("a") == "A"

    cache.put("c", "C")

    assert cache.get("b") is None
    assert cache.get("a") == "A"
    assert cache.get("c") == "C"
    assert len(cache) == 2
    assert cache.stats.hits == 3
    assert cache.stats.misses == 1
    assert cache.stats.evictions == 1
