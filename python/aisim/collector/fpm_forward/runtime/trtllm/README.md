# TRT-LLM FPM observer

This opt-in bundle observes the pinned TensorRT-LLM v1.3.0rc29 non-overlap
executor on one node with TP2/DP1. It uses the stock external serving client.
The pinned source is
[`py_executor.py` at v1.3.0rc29](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0rc29/tensorrt_llm/_torch/pyexecutor/py_executor.py).
The import loader verifies the installed package version and exact executor
bytes before installing the observer.

For the pilot, run separate prefill and decode sessions. Place the bundle
directory first on `PYTHONPATH` for the engine and its MPI workers and set:

| Environment variable | Value |
| --- | --- |
| `AISIMULATE_TRTLLM_FPM_OBSERVER` | `1` |
| `AISIMULATE_RUNTIME_CONTEXT` | Path to the per-session JSON context |
| `AISIMULATE_RUNTIME_INSTRUMENTATION` | Absolute path to the bundle's `manifest.json` |
| `AISIMULATE_RUNTIME_OBSERVATION_DIR` | Fresh shared writable output directory on the node |

The context contains `attempt_id`, `collector_attempt_id`, `configuration`,
`cell_id`, `phase`, `plan_sha256`, `run_id`, `grid_digest`, `bundle_sha256`
and `container_sha256`. `container_sha256` is the plan's serving image pin,
exactly 64 lowercase hexadecimal digits with no prefix. The observer raises at
the first batch when it, `run_id` or `grid_digest` is missing or malformed.

`collector-provenance.json` records `run_id`, `grid_digest`,
`runtime.image_digest` (`sha256:<container_sha256>`) next to
`runtime.backend_version`, and `rank_artifacts`, mapping `benchmark.json` to
the SHA-256 of its exact bytes. The collector rejects a rank file whose hash,
run or grid differs from that record, or an image digest other than the
plan's pin. Each publication, the latency checkpoint included, stages both
files in a new directory under `.aisim-published/`, then renames the
`.aisim-published/current` symlink to it. `benchmark.json` and
`collector-provenance.json` are fixed relative symlinks through `current`, so
an interrupted publication leaves the previous valid pair readable. Copy the
output directory with symlinks resolved or preserved, not dropped. The
collector loads the bundle's `manifest.json`
(schema `aisim-trtllm-fpm-observer/v1`) with `load_instrumentation`, which
accepts only this pinned manifest. The bundle hash is the SHA-256 of canonical JSON with sorted
keys and compact separators for `{"manifest": manifest, "files": files}`,
where `files` maps each manifest filename to its content SHA-256. Set
`decode_total_kv_read_tokens` for decode. The stock-client pilot may specify
`decode_kv_tolerance` up to 128 tokens to capture an achieved coordinate near
the target. The artifact always records the actual coordinate. An exact
collection plan uses zero tolerance.

The context may also set `power_window_s`, the minimum NVML energy window in
seconds. It is optional and defaults to `2.0`. It must be finite and at least
`2`; otherwise the observer raises when the final executor schedules its first
batch. The leader writes the value to `benchmark.json` as
`config.power_window_s`. That field is informational: no collector reader
checks it. The collector separately rejects any measured power window shorter
than two seconds.

Use the pinned eager TP2 Qwen3-32B-FP8 pilot settings, with block reuse, overlap
scheduling, chunked prefill and speculation disabled. Drive the batch-four
2,048-token prefill backlog or four concurrent decode requests near 8,192
prompt tokens each. Keep the import receipts, both rank records and the
GPU UUIDs, along with the rank artifact and provenance. Each engine process
writes its import receipt as
`runtime-instrumentation-imports-<hostname>-<pid>.json` with schema
`aisim-trtllm-fpm-observer-imports/v1`. The receipt records the hashes of this
loader, `observer.py` and the upstream `py_executor.py`. It is not the
collector's `aisimulate-runtime-instrumentation-imports/v1` binding, and the
vLLM runtime observation importer rejects it. Inspect the rank
records to confirm contiguous iteration IDs, per-rank timings, shape, counter
bounds and the out-of-span diagnostic.

Rank 0 reads the NVML counters of both GPUs at two boundaries: the anchor
completion and the closing completion. Both ranks meet at each boundary
through small files in the session directory. Rank 1 writes
`boundary-<iteration>-rank1.json` with its completion stamp and holds in its
completion hook until rank 0 writes `boundary-<iteration>-read.json`. Rank 0
waits for the rank 1 stamp, reads the counters, then writes the release.
Both waits happen after `_handle_responses` returns and before the next pass's
TP collectives, so neither rank can hold up the other inside a collective. The
read bracket (`before_s`, `after_s`) times only the counter reads. The closing
boundary is the completion after the one at which the window first reaches
`power_window_s`. Rank 0 announces it in `closing.json`, which rank 1 sees
before it can complete that iteration, so the window holds one more repeat
than the minimum. A rank that waits longer than 5 seconds records
`rank_boundary_timeout`, and the cell keeps its latency. The waits add time to
the first repeat after the anchor on both ranks.

The rank that writes its record second publishes the native rank artifact once
both rank records exist. A descriptor-held exclusive lock on `publish.lock`
in the session directory lets only one rank publish. The lock file stays in
place; closing its descriptor releases ownership even when staging fails,
without requiring file deletion. The leader publishes alone when its own record
already names a reason. At shutdown it waits up to 30 seconds for the peer's
record, then publishes without it, which reports `rank_boundary_mismatch`.
The lock guards ownership only. A completion receipt staged with the final
artifact pair records success when `current` switches. Publication I/O errors
are logged and retried at most three times per rank, releasing the lock between
attempts; exhausted retries leave the latency checkpoint readable and serving
continues. Final rank-record writes have a separate three-attempt budget per
rank. They retain the completed payload and retry without reopening NVML or
resampling the window. A rank becomes eligible to publish only after its
record is installed. Cleanup and the separate `published.json` diagnostic
cannot undo a committed generation. Diagnostic writes also have at most three attempts.
The integrated launch and publication
qualification are tracked separately in AISIM-2520 PR 3.
