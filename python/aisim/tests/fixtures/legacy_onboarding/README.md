<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

These synthetic requests and checkpoint were serialized with the actual
`SupportRequest` and `Checkpoint` implementations at pre-rename commit
`4d961bab6164b18c0752d7b5f67ceb2ac8e3e933` in this repository, using the synthetic
profile from `tests/unit/test_onboard_checkpoint.py`. They are not measured data
or a real user's approval. The two configurations exercise persisted v1 and v2
requests, accepted-profile hashes, request-file hashes and collection-context
hashes. `collection.json` is a synthetic immutable artifact.

Keep these bytes and hashes independent of the current writer. Resume tests
copy them to a new directory and exercise both public module entry points.

`plans-v2.json` and `policy-v1.json` / `policy-v2.json` were emitted by the
original plan and validation-policy writers at
`ba02b3071c1ed09e65c7d8682e959c292dedb677`. Plan fixtures cover aggregated,
prefill, decode and unresolved-runtime-version campaigns. Only the original
writer's package-resource lookup was pointed at the moved, byte-identical
hardware YAML files. The fixed plan-root placeholder makes these outputs
portable; tests substitute a temporary absolute root and recompute only the
generated-file hashes affected by that substitution. They never regenerate
the expected plan with the current writer.

`estimator-fields-v2.json` captures the six aggregated-plan files emitted by
`python/aisim/src/aisim/support/plan.py` at
`d942d340ce5d19127ccb7b846e7eb60383035b56`, before the `ais_perf_model` writer
migration. It uses the synthetic `_request()` input from
`tests/unit/test_support_plan.py` at that commit and the fixed absolute root
`/__aisim_historical_plan__`. The source module was loaded directly from
`git show d942d340ce5d19127ccb7b846e7eb60383035b56:python/aisim/src/aisim/support/plan.py`
and its `_plan_documents(request, root)` output was stored without conversion.
The test relocates that root and rebinds the generated-file hashes, then checks
the historical bytes against the real saved-plan reader, mixed-file rejection,
and explicit overwrite. The fixture contains no measured data.

The same file also captures `_plan_documents` from the published PR head
`c365465f11189336fbde4aac4726e607335585aa` (`canonical_unbound`) and the
prepared main revision `77aef4402f85d27b69e51c6cdf58f735c5122788`
(`legacy_hardware_bound`), using the same declared synthetic FPM request and
placeholder root. Each snapshot includes its serialized request; the profile
declares a linear cache and rank-local memory bounds without measured timings.
These independent snapshots verify both sides of the merge: canonical
estimator YAML without collection hardware binding, and legacy estimator YAML
with hardware binding. Explicit overwrite upgrades both to the merged writer.
Each capture uses `fpm_cli_args` from `support/fpm.py` at the same source
revision as `support/plan.py`, preserving the historical command defaults.
Tests verify the stored fixture hashes before relocating any paths.

`hardware-override-plan.json` was emitted by the plan and command writers at
pre-PR commit `582e54b5f85f628c25a6406e76ed1d139f8b76b5`. It uses the synthetic
aggregated request above retargeted to B200, with an SDK hardware root declaring
200,000,000,000 bytes of GPU memory. The historical writer saves the packaged
B200 YAML but prices memory with the SDK capacity. The test relocates paths and
their file hashes only, verifies the unchanged saved plan without operation
data, and rejects edited capacity evidence. These are synthetic declarations,
not measured hardware or serving results.

`hardware-override-collection.json` was emitted by that same pre-PR commit's
collector planner and renderer for `hardware-override-plan.json`, with local
synthetic model metadata and the 200 GB SDK override. It freezes the original
hardware-unbound collection plan and both phase placement manifests. Tests
relocate the root and rebind the collection hash, then verify overwrite, missing
generated-file repair and bounded smoke resume against the real archive loader.
The local metadata is included; no model or runtime is downloaded or launched.

`hardware-override-required-plan.json` uses the same pre-PR plan and command
writers and SDK override, with 173,945,500,000 declared weight bytes, 200 bytes
of other non-KV memory, and 128 KV bytes per token. At the request's 90% memory
fraction, packaged B200 capacity leaves 675,288 KV bytes (5,275 tokens), below
the 16,384-token context. The original 200 GB override leaves 6,054,499,800 KV
bytes (47,300,779 tokens). This fixture exercises legacy verification when the
current rendering refuses capacity, while fresh plans still refuse that request
and saved evidence must match exactly. It was generated and verified with the
historical writers, without operation data; only paths and their hashes are
rebound by the test.

`hardware-override-no-budget-plan.json` was emitted by the same pre-PR plan
and command writers at `582e54b5f85f628c25a6406e76ed1d139f8b76b5`, with
175,000,000,000 declared weight bytes and the same 200 bytes of other non-KV
memory. At 90%, packaged B200 leaves a negative KV budget
(`193273528320 * 0.9 - 175000000200 = -1053824712` bytes). The historical
200 GB SDK capacity leaves 4,999,999,800 bytes, or 39,062,498 whole 128-byte
KV tokens. It verifies the estimator's early capacity refusal can still reach
historical verification. It is synthetic declared evidence, not a measurement.

`hardware-override-grouped-no-budget-plan.json` was generated and verified with
the same pre-PR plan and command writers and 200 GB SDK override. It replaces
the linear cache with one full-attention group: one layer, 16 tokens per block,
and 2,048 bytes per page. The 175,000,000,000 declared weight bytes and 200
other non-KV bytes leave the same negative packaged budget and positive legacy
budget above. This exercises the native grouped-budget refusal before the
compatibility retry. These are synthetic declarations, not measured resources.

`hardware-override-observed-kv-plan.json` was emitted by the original plan and
command writers at `582e54b5f85f628c25a6406e76ed1d139f8b76b5`, with local
synthetic checkpoint metadata and a 312,000,000,000-byte GB300 SDK capacity.
Its synthetic runtime allocation is 279,680,000,000 KV bytes, or 2,185,000,000
128-byte tokens. At 90% utilization it fits the SDK budget of 280,800,000,000
bytes, but exceeds the packaged budget of
`floor(298013687808 * 0.9) = 268212319027` bytes. Native sizing must still
refuse a fresh packaged plan while allowing exact historical verification.
These declarations are not serving measurements or accuracy evidence.

`packaged-capacity-plan.json` was emitted by the same original writers with an
SDK capacity equal to the packaged B200 capacity, 193,273,528,320 bytes. It
retains the synthetic 1,200-byte non-KV bound and 128-byte token size above:
`floor((193273528320 * 0.9 - 1200) / 128) = 1358954486` tokens. It verifies
that collection of a packaged-priced historical plan does not require an
unavailable alternative SDK hardware source. Both fixtures preserve the
original writer's complete documents; tests relocate paths and their hashes.
