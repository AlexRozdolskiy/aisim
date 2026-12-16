# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MTP draft ops are priced at the request batch, not the verification batch.

Every generation op is queried at ``batch * (nextn + 1)`` tokens, the target's
verification width, but one MTP step drafts a single token per request. The
model marks each draft op with the engine's typed query-width channel; these
tests pin the actual lookup, because narrowing the query is not the same as
scaling a verify-width latency down after the fact once the batch curve is
nonlinear.
"""

import copy

import pytest

from aisim_core.sdk import config, models

pytestmark = pytest.mark.integration

BF16 = "Qwen/Qwen3.8-Flash-Next"


@pytest.fixture(scope="module")
def real_database():
    from aisim_core.sdk.perf_database import get_database_view

    return get_database_view("h100_sxm", "vllm", "0.24.0", allow_unlisted_version=True)


def _model(nextn):
    return models.get_model(
        BF16,
        config.ModelConfig(tp_size=8, moe_tp_size=1, moe_ep_size=8, nextn=nextn),
        "vllm",
    )


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize("nextn", [1, 2])
def test_mtp_draft_gemm_is_priced_at_the_request_width(real_database, nextn):
    from aisim_core.sdk.engine import _evaluate_single_op

    model = _model(nextn)
    op = next(o for o in model.generation_ops if o._name == "draft_fc_embedding_gemm")
    assert op._draft_token_width == (1, nextn + 1)
    assert op._scale_factor == nextn

    batch = 1
    verify_batch = batch * model.verify_width
    priced = _evaluate_single_op(real_database, op, is_context=False, batch_size=verify_batch, s=64, x=verify_batch)

    unwrapped = copy.copy(op)
    del unwrapped._draft_token_width
    # Drop the step repetition too, so the lookups below isolate the width.
    unwrapped._scale_factor = 1.0
    request = _evaluate_single_op(real_database, unwrapped, is_context=False, batch_size=batch, s=64, x=batch)
    wide = _evaluate_single_op(
        real_database, unwrapped, is_context=False, batch_size=verify_batch, s=64, x=verify_batch
    )

    # The lookup runs at the request width, repeated once per draft step.
    assert float(priced) == pytest.approx(nextn * float(request), rel=1e-12)
    # Which is not the over-count this marker replaces: a verify-width latency
    # scaled down after the lookup.
    assert float(priced) != pytest.approx(nextn * float(wide), rel=1e-12)
