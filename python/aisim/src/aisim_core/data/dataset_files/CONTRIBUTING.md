# Contributing to AISim Data

We welcome reproducible measurements, corrections and documentation through [dataset pull requests](https://huggingface.co/datasets/ai-dynamo/aisim-data/discussions).
Follow the dataset's `CODE_OF_CONDUCT.md`.
If you find sensitive data or a security issue, use the private channel in `SECURITY.md`.
Coding agents must also follow [AGENTS.md](AGENTS.md).

## Before you upload

A pull request on a public repository can expose every commit before a maintainer reviews it.
Prepare your change locally or in private staging.
Review the complete history that you plan to submit.

- Submit only material that you can distribute under the terms in the dataset's `LICENSE`.
- For third-party material, record the source, exact revision, license, changes and permission to redistribute.
- Preserve upstream licenses, copyright and attribution in the files and `THIRD_PARTY_NOTICES.md`.
- Identify any input dataset by reference, revision and checksum. Do not include its contents without redistribution rights.
- Keep secrets, personal data, prompts, token streams, private URLs, machine names, job identifiers, local paths and raw logs private.
- Inspect file names, archive members, embedded metadata, examples and commit messages. A later deletion leaves earlier commits accessible.

## Prepare a measurement

Start from the current `main` revision.
Use the AISim writers to generate manifests, indexes and catalog entries.
Document the workload, versions, effective settings, hardware, precision and parallelism.
Describe warmup, cache state, measurement boundaries, rank aggregation and the timing method.
Distinguish measured values from estimates.
Keep raw evidence private and record its digest when a reviewer needs to trace the result.

| Category | Contents |
| --- | --- |
| `op-latency` | Use the AISim system name and the framework or communication library. Mark operation tables with `aisim-op-latency/v1`. Document collection and reuse. |
| `fpm` | Identify the model, hardware, framework, version and parallelism. Include the execution profile or native step capture, units and measurement policy. |
| `e2e` | Include origin, model ID, hardware, framework, version, deployment, parallelism and precision. Provide observations and metrics with units, status and observer. Mark missing values as missing. |
| `host-cost` | Identify the CPU, framework version, tokenizer or endpoint, and timing method. Exclude host and scheduler identities. |

### Names and compatibility

Use one canonical spelling for each concept from the AISim `names_registry.json` registry.
Convert aliases before writing files with `aisim_core.data.names.normalize`.
For a new name, propose its kind, aliases and metric unit in AISim first.
For evaluation records, use `aisim-eval/v1` and normalize the names in `truth.identity` explicitly.
The manifest name validator does not inspect those records.

Within a schema major version, add only optional fields or registered names.
Keep source-specific fields in `ext.<namespace>` on manifests or `attrs` on rows.
Removing or renaming fields, changing types or units, and adding required fields require a new major version.

## Validate your change

Use a trusted [AISim installation](https://github.com/ai-dynamo/aisim/blob/main/DEVELOPMENT.md).
Run both commands from the complete dataset checkout with large files downloaded.
Write reports outside the checkout.

```bash
aisim data validate .
python -m aisim_core.data.mirror validate --root . --repo ai-dynamo/aisim-data --profile public --output ../aisim-data-validation.json
```

Record the AISim commit, dataset base, candidate revision and validation results.
If validation fails, report the errors and keep the change out of release pins.
For FPM changes, also run `aisim_core.data.fpm_checks.check_fpm_dataset(".", include_measurements=True)` in Python.
See the dataset's `COMPLIANCE.md` for merge requirements.

## Developer Certificate of Origin

Each contributor must sign off every commit with their own name and email.
The sign-off certifies the right to submit the contribution under the applicable license.
A cryptographic signature serves a separate purpose.

```bash
git commit -s -m "docs: describe the measurement boundary"
```

The commit message ends with a line like this one.

```text
Signed-off-by: Jane Smith <jane.smith@example.com>
```

For an API upload, include the same trailer in the commit description.
Use your own identity only.
Maintainers reject commits without a matching author sign-off.

[Developer Certificate of Origin 1.1](https://developercertificate.org/)

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
660 York Street, Suite 102,
San Francisco, CA 94110 USA

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```
