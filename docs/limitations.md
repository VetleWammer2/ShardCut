# Current limitations

ShardCut v0.1 is intentionally limited to structural desynchronization visible through explicit,
eager-mode calls on the default `torch.distributed` process group.

Supported production topology is one Linux machine with 2–8 processes and NCCL. Gloo is supported
for CPU development and integration verification.

The bootstrap patches the five documented functions on `torch.distributed` and, when exposed,
`torch.distributed.distributed_c10d`. It cannot reliably intercept:

- direct `ProcessGroup` method calls or custom C++/operator dispatch;
- non-default process groups;
- references deliberately cached before Python's `sitecustomize` startup hook;
- framework-specific collective paths in FSDP, DeepSpeed, Megatron-LM, pipeline, tensor, or expert
  parallel runtimes;
- asynchronous `Work` completion (v0.1 records only invocation and immediate API return).

The reducer does not rewrite training source or preserve tensor values. It does not diagnose
numerical drift, NaNs, CUDA kernels, NCCL topology, timing races, or multi-node failures. A result is
reported as inconclusive when initialization fails, evidence is incomplete, or an unrelated runtime
error prevents comparison.

For a missing collective, silence alone is intentionally insufficient evidence: the other rank must
exit or emit incompatible collective progress while a peer is waiting. If a rank skips a collective
and then computes forever without exiting or making another collective call, v0.1 leaves the run
unclassified rather than mislabeling ordinary long compute as a stall.

Generated reproducers preserve the observed structural predicate. They are not claims about the
root cause in the original model or framework.
