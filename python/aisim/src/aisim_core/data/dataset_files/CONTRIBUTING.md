# Contributing to the AISim dataset

The dataset holds measured data in one layout for four categories: `op-latency`, `fpm`, `e2e` and `eval`.
This guide applies to all of them. Coding agents: follow `AGENTS.md`.

## The naming rule

One canonical name per concept, everywhere in stored data. The names come from the registry
(`names_registry.json`): `b300_sxm`, `sglang`, `ttft`, `median`, `profile`. The registry also lists the
spellings sources use, so a converter (or an agent) can translate them. Readers never translate: a stored
name that is not canonical is reported, and the dashboard and gym ignore it until the dataset is fixed.

Why: a name is a join key. Two spellings of one GPU split a plot in two and silently drop data from a score.

Before you open a pull request, convert your data to canonical names and run:

```bash
aisim data validate <your-data-directory>
```

An external contribution that still contains aliases will be sent back with the checker's output.

The name check in `aisim data validate` reads configuration manifests. It does not read content-addressed
`aisim-eval/v1` records, so an eval-only directory can pass it with a non-canonical hardware or framework in
`truth.identity`. For eval records, convert the names by hand and confirm them with `aisim_core.data.names.normalize` before you commit.

## Schemas and compatibility

Every file declares a schema ID such as `aisim-e2e-metrics/v1`. Within a major version (`v1`):

| Change | Allowed |
|---|---|
| Add an optional field, column, or registered name | Yes (the schema minor increases) |
| Add a must-have field | No (needs a new major) |
| Remove or rename a field, or change its type or unit | No |
| Add a field the schema does not know | Yes; it is kept and ignored by the dashboard and gym until promoted |

Unknown fields seen in real data are reviewed at each schema upgrade and promoted to known fields. Until
then, keep them under `ext.<namespace>` (manifest) or `attrs` (rows).

## Per-category checklist

**op-latency**: one Parquet table per version directory, stamped `aisim-op-latency/v1`. `hardware` is the AISim
system name, `framework` an engine or a communication library (`sglang`, `vllm`, `trtllm`, `nccl`).

**fpm**: execution profiles under `data/fpm/<org>--<model>/<hardware>/<parallelism>/`. Identity fields
(`hardware`, `framework`, `precision`) use canonical names; precision values are the format names the
registry lists (`bfloat16`, `fp8`, `fp8_block`, `nvfp4`, ...).

**e2e**: a manifest (`origin`, `model_id`, `hardware`, `framework`, `framework_version`, `deployment`,
`parallelism`, `precision` are required), an observations table, a metrics table, and optionally requests
and series tables. Metrics are rows (`metric`, `statistic`, `value`, `unit`, `status`); a missing value is a
`missing` row, never zero. State who timed a metric (`observer`: `client` or `server`) when both exist.

**eval**: evaluation records follow `aisim-eval/v1`; hardware, framework and model names are canonical.

## Diagnostic comparisons

A diagnostic explains a discrepancy. Keep it separate from the independent cases used to
qualify a predictor. The following example uses invented numbers for a Qwen3.8-style
decode comparison. It illustrates the record shape and makes no performance claim.

| Case ID | Truth (ms) | Baseline (ms) | Candidate (ms) | Absolute error change |
| --- | ---: | ---: | ---: | ---: |
| short-control | 10 | 10 | 10 | 0 percentage points |
| one-long | 10 | 8 | 9.5 | −15 percentage points |

1. Store the measured observations under the appropriate data category. Identify the metric,
   units, observer, aggregation, measurement window, effective runtime settings and omissions.
   A serving observation of one decode step does not establish request latency. Keep missing
   client metrics missing.
2. For each prediction revision, use the same truth case IDs, input identities and truth table
   digest. The public validator must resolve `truth.configuration_ids` to indexed data.
   Use `aisim_core.data.eval.write_truth_table`, `compute_results` and `write_record`.
   Include the predictor fingerprint, actual data pins and the system specification digest.
   Never manufacture an identifier for an unknown configuration.
3. Use `tier: submitted` for a new unverified result. Include a truth assumption named
   `diagnostic` with boolean value `true` for a probe used to develop the fix. Name the metric
   in a separate `metric` assumption and document its unit. Report missing GPU accounting.
   Passing a schema check does not qualify a result.
4. Save the full per-case comparison separately when needed. The `worst_n` ranking can be
   truncated. Keep executable calculators, standalone reports and raw logs out of public
   dataset payloads. The default public profile also withholds linked findings artifacts.

### Publication checks

Use the same AISim validator revision on the full base and full candidate trees. In each case
set `ROOT` to that local dataset snapshot and write reports outside it.

```bash
aisim data validate "$ROOT"
python -m aisim_core.data.mirror validate --root "$ROOT" --repo ai-dynamo/aisim-data \
  --profile public --output "$REPORT"
```

Choose a different `REPORT` path for each snapshot. Check the manifest count and
`dataset_catalog_checked` in the first command. The second checks the public layout, file
references and disclosure rules. An early stop can leave other files unchecked. Report those
limits and any inherited findings explicitly. For eval-only changes also verify the records,
their sidecar hashes and the truth configuration links. Keep the category-specific checks and
source licensing review in the publication process.

## Redaction and licensing

Do not commit credentials, prompts, raw token streams, run URLs, container digests or internal host names
to the public dataset. Data derived from a third party needs its source, revision and license recorded, and
redistribution must be allowed by that license.
