<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Released configuration adapter (test fixture)

This directory is the estimate-request adapter that AISim wheels up to 0.15.0
shipped as `aisim.sdk.config_adapter`. It was moved here, with its code
unchanged, from `python/aisim/src/aisim/sdk/config_adapter/` when the AIC SDK
was removed from the package.

It is not part of AISim. No wheel contains it and nothing under `aisim` or
`aisim_core` imports it. It exists only so that the E2E accuracy campaign tests
in `tests/test_e2e_accuracy_nightly.py` have a real adapter to stand in for the
one inside an older released wheel. Those tests load it as the top-level module
`released_config_adapter` through the `source_config_adapter` fixture.

Do not extend it. Delete it, together with the old-wheel branches in
`scripts/e2e_accuracy/` and `scripts/pages/` and their tests, when the campaign
stops evaluating wheels that ship the legacy command.
