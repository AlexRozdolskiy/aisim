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
The collector pilot below runs the integrated launch and qualifies the
published power.

## Run the collector pilot

From a one-node Slurm job with two assigned H200 SXM GPUs, use the
collector environment with the built AISim Rust extension, PyArrow and pynvml.
The stock OpenEngine bindings and Dynamo sidecar interpreter must be available
on the node. Use the following point file. The decode point may omit its zero
`total_prefill_tokens`:

```json
{
  "schema_version": 1,
  "prefill": [{"batch_size": 4, "total_prefill_tokens": 8192, "total_kv_read_tokens": 0}],
  "decode": [{"batch_size": 4, "total_prefill_tokens": 0, "total_kv_read_tokens": 32768}]
}
```

```bash
python -m collector.fpm_forward --backend trtllm --gpu h200_sxm \
  --model-path Qwen/Qwen3-32B-FP8 --fpm-max-gpus 2 \
  --fpm-benchmark-points-file points.json \
  --fpm-trtllm-model-snapshot "$SNAPSHOT" \
  --fpm-trtllm-bindings "$OPENENGINE_BINDINGS" \
  --fpm-trtllm-sidecar-python "$DYNAMO_PYTHON" \
  --fpm-artifact-root "$FRESH_ARTIFACT_ROOT" --fpm-database-root "$FRESH_DATABASE_ROOT"
```

Add `--plan-only` to print the fixed two-point plan without a Slurm allocation.
The pilot pins TP2/DP1, FP8 block weights, a BF16 KV cache, eager execution,
one warmup iteration and its own Slurm launch. The only arguments it accepts
are the ones in the command above, plus `--plan-only`, `--fpm-measure-power`,
`--fpm-worker-type aggregated` and the rc29 `--fpm-backend-version` and
`--fpm-runtime-backend-version`. Supplying any other argument is an input error
that names it, even when the value matches a default, such as
`--fpm-executor kubernetes` or `--fpm-gpu-counts 1 2`.

Before it launches anything, the collector checks the staged snapshot against
`trtllm_model_manifest.json`. That file holds the size and SHA-256 of every
file in Qwen3-32B-FP8 at revision `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`,
taken from the Hugging Face tree API for that revision. Each file must be
present with the listed size and hash. The snapshot may also contain the
repository's README, license and `.gitattributes`, and hidden directories of
download metadata. Any other file is an input error. All files, including
the seven weight shards (about 34 GB), are hashed in full and in parallel, so
storage read speed sets the time. `allocation.json` records the time as
`model_hash_seconds`.

Each phase serves identical seeded traffic with the observer off and on.
After the serving drive returns, the collector records `drive_finished_s` and
writes a shutdown request in the arm's shared raw directory. The container
launcher sends SIGTERM directly to the OpenEngine server, whose rc29 signal
handler stops gRPC and calls `llm.shutdown()`, including the observer's shutdown
hook. Signaling the local `srun` process would instead force Slurm tasks down
with SIGKILL. The collector waits up to 60 seconds for engine exit before
tearing down the frontend and sidecar, retaining forced Slurm termination as
the timeout fallback. `observer_published` reports whether the committed
`.aisim-published/current/publication.json` exists; the earlier latency
checkpoint and the diagnostic `published.json` marker do not establish that
final publication committed. An unfinished publication retains saved latency
with null power.

Before publishing a measured power value, the collector checks the session's
handshake files against both rank records. Both ranks must record the same
anchor and window iterations, and the last window iteration must be the one
announced in `closing.json`. For both boundaries, `boundary-<it>-rank1.json`
must hold rank 1's recorded completion time and `boundary-<it>-read.json` must
have status `read`. An `abandoned` read reports `rank_boundary_timeout`. Any
other missing or mismatched file reports `rank_boundary_mismatch`.

The collector then checks the leader's NVML read brackets against both rank
records. The opening read must start after both ranks complete the anchor
iteration and end before either rank schedules the first window iteration.
The closing read must start after both ranks complete the closing iteration and
end before `drive_finished_s`, because neither rank records a later step. Rank
0 cannot schedule its next iteration until its own read returns, so these
checks cannot detect an NVML stall on rank 0. Rank 0 also waits for rank 1's
closing completion before the closing read, and that wait is idle time inside
the window. The two read brackets plus that closing wait must therefore cover
at most 2% of the energy window. This is the pilot's accepted measurement-overhead
tolerance, not a bound on total power-measurement error. The opening wait ends
before the window starts and is not counted. `acceptance.json` records `nvml_read_s`,
`closing_wait_s` and `idle_budget_used`, the fraction of that 2% used. A
failed check reports `ambiguous_energy_boundaries`.

The observer publishes `benchmark.json` and `collector-provenance.json` in the
pod directory as relative symlinks through `.aisim-published/current`. The
collector reads them in place and never copies the pod directory.

The collector requires the same two GPU UUIDs across both phases, stores the
observed decode coordinate, records the number of other jobs on the node at
startup, and publishes a schema-8 pair through the shared finalizer.
`acceptance.json` reports the serving-frame rate and mean power deltas, the
clock evidence, including `nvml_read_s`, and the reason when a point has no
power. That reason comes from the observer's artifact or from the collector's
own checks. `profile-query.json` contains the native FPM query for both points.
The command exits unsuccessfully when either point lacks qualified power.
