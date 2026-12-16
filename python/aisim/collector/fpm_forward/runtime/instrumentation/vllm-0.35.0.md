# vLLM 0.35.0 grouped-cache probe

The adapter reads the initialized worker and scheduler at
[vLLM v0.35.0](https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914).
The manifest pins the files used for observation. The worker reads layer views
after warmup. The scheduler reads the shared block pool and its reserved null block.
The probe uses the GPU runner selected by `Worker._make_model_runner`.
The bundle checks the wheel's commit ID when present, and pins the runtime
source files independently of the generated `_version.py`.

- `KVCacheGroup` holds the per-layer specs and the manager policy. The manager
  identifies retention. FullAttentionManager holds complete history.
  `CircularBufferManager.max_allocated_blocks_per_request` returns one block,
  and its `prefix_cacheable` policy returns false.
- MambaManager supplies the checkpoint count and alignment in its parameters.
  The probe records one steady-state block and the manager's startup reservation.
  It exports the existing profile mode `align` when the manager caches state.
- Warm Mamba replay covers dense checkpoint retention
  (`prefix_cache_retention_interval=None`). The release defaults to sparse
  retention (`0`). Sparse retention can retain a decode state and delay a
  checkpoint allocation until the final prompt chunk. The importer refuses it.
- Grouped P/D uses one-token Mamba backoff and the transferable ring block.
  The estimate covers NIXL pull with matching TP and group geometry.
  The worker checks the connector source hashes and observes the DS state split.
  The importer uses validated contiguous layer pages in whole block rows.
  It leaves transfer widths unset for other layouts, including split kernel rows.
- Replay requires `prefill_schedule_interval=1`. Shared partial checkpoints,
  extensible allocations, sliding-window policies, and speculative cache groups
  require another audit. The probe requests fixed allocations and dense
  retention in the launch command. For P/D, leave the connector's
  `mamba_checkpoint_backoff` option at its default of false.

The probe observes cache initialization. It does not launch NIXL or measure
transfer bandwidth.
