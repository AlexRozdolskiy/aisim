# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The zipf routing core (collector/helper.py ``_zipf_topk_ids_from_draws``), without torch.

The core turns one draw's random inputs into the routing and imports no
torch, so these tests run where CI has no torch. They feed it numpy draws;
``test_helper_moe_distribution.py`` checks, with real torch, that
``zipf_topk_ids`` hands it the draws of the point's torch generator. The
golden tests at the end pin the routing of the draws behind the published
``zipf_1.04`` rows (up to 64 tokens) and of one point past them (128 tokens),
rebuilt from torch's CPU generator without torch.
"""

import hashlib

import numpy as np
import pytest
from collector.helper import ZIPF_ROUTING_SEED, _zipf_topk_ids_from_draws

from tests.unit.collector._real_torch import real_torch

pytestmark = pytest.mark.unit


def _draw(rng, num_tokens, ep, *, num_experts=512, topk=10, exponent=1.04):
    order = rng.permutation(num_experts)
    uniform = rng.random((num_tokens, num_experts))
    return _zipf_topk_ids_from_draws(order, uniform, topk, ep, exponent)


def _distinct_per_rank(topk_ids, num_experts, ep):
    counts = np.bincount(topk_ids.ravel(), minlength=num_experts).reshape(ep, num_experts // ep)
    return (counts > 0).sum(axis=1).tolist()


@pytest.mark.parametrize(("num_tokens", "ep"), [(1, 1), (4, 2), (32, 2), (64, 4), (40, 8)])
def test_zipf_routing_gives_every_token_topk_distinct_experts(num_tokens, ep):
    topk_ids = _draw(np.random.default_rng(num_tokens), num_tokens, ep)
    assert topk_ids.shape == (num_tokens, 10) and topk_ids.dtype == np.int64
    assert all(len(set(row)) == 10 for row in topk_ids.tolist())
    assert int(topk_ids.min()) >= 0 and int(topk_ids.max()) < 512
    # Every token is counted: num_tokens * topk expert slots in all.
    assert int(np.bincount(topk_ids.ravel(), minlength=512).sum()) == num_tokens * 10


@pytest.mark.parametrize("ep", [2, 4, 8])
def test_zipf_routing_puts_the_busiest_rank_on_rank_zero(ep):
    rng = np.random.default_rng(ep)
    for _ in range(50):
        distinct = _distinct_per_rank(_draw(rng, 32, ep), 512, ep)
        assert distinct[0] == max(distinct)


def test_zipf_routing_follows_the_expert_order_popularity():
    # With the same Gumbel noise on every expert, a token takes the experts in
    # popularity order: order[0] first, then order[1].
    order = np.array([3, 1, 0, 2])
    uniform = np.full((1, 4), 0.5)
    assert _zipf_topk_ids_from_draws(order, uniform, 1, 1, 50.0).tolist() == [[3]]
    assert _zipf_topk_ids_from_draws(order, uniform, 2, 1, 50.0).tolist() == [[3, 1]]


@pytest.mark.parametrize(
    ("ep", "busiest", "typical"),
    # Serving's expert-distribution recorder (Qwen3.8-Flash-Next, H200 TP2/EP2,
    # 512 experts, top-10, 32 tokens) gives 71.8 distinct experts on rank 0 at EP2
    # and 36.4 on rank 0 at EP4 (experts 0..127); the fitted exponent 1.04 gives
    # 70.6 and 35.0 on a typical rank. The busiest rank sees more.
    # aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-moe-zipf-routing/
    # ("Busiest rank") has the figures.
    [(2, 75.0, 71.0), (4, 40.8, 35.5)],
)
def test_zipf_routing_reproduces_the_serving_fit(ep, busiest, typical):
    rng = np.random.default_rng(0)
    rank0, mean = [], []
    for _ in range(600):
        distinct = _distinct_per_rank(_draw(rng, 32, ep), 512, ep)
        rank0.append(distinct[0])
        mean.append(sum(distinct) / ep)
    assert sum(rank0) / len(rank0) == pytest.approx(busiest, abs=1.0)
    assert sum(mean) / len(mean) == pytest.approx(typical, abs=1.0)


@pytest.mark.parametrize(("num_experts", "topk", "ep"), [(512, 10, 3), (512, 10, 0), (512, 0, 2), (8, 9, 1)])
def test_zipf_routing_rejects_layouts_it_cannot_shard(num_experts, topk, ep):
    with pytest.raises(ValueError, match="zipf routing needs"):
        _draw(np.random.default_rng(0), 4, ep, num_experts=num_experts, topk=topk)


# --- The draws behind the published zipf_1.04 rows, and one pinned past them ------------
#
# aisim-data 110914c6 (H200) and 257447fc (B200, B300, GB300) hold zipf_1.04 MoE rows the
# collector at a7974eb85 measured. Each token point times five draws from
# zipf_routing_generator(tokens), torch.Generator(device="cpu").manual_seed(
# ZIPF_ROUTING_SEED + tokens); each draw takes torch.randperm(512), then
# torch.rand(tokens, 512, dtype=float64), and routes 10 experts per token at s = 1.04. CI
# has no torch, so _torch_cpu_draws rebuilds that stream in numpy:
# - the CPU generator is MT19937 seeded by init_genrand (ATen core/MT19937RNGEngine.h);
# - randperm of a small n swaps element i with i + random() % (n - i), i = 0 .. n - 2
#   (ATen native/TensorFactories.cpp randperm_cpu), one 32-bit output per swap;
# - a float64 uniform takes two outputs, (first << 32 | second) & (2**53 - 1), times 2**-53
#   (CPUGeneratorImpl::random64, core/TransformationHelper.h uniform_real).
# The rebuilt draws reproduce every per-draw count the GPU split run recorded from torch's
# own draws (aisim-data-internal:evidence/diagnostics/qwen38-flash-next-sglang/qwen38-moe-zipf-routing/
# split/split.json: EP2, all 18 token
# points; 32 tokens below), and test_zipf_topk_ids_reproduces_the_golden_draws checks them
# against torch wherever torch is installed.
#
# The golden values are the routing of those draws at a7974eb85. That commit took the top-k
# with torch.topk, the core with a stable argsort; on these draws the smallest relative gap
# between a row's sorted top-11 keys is above 1e-5, so the selection and its order depend
# neither on the sort nor on last-bit differences in log, and both give the ids below. A
# change to the draw order, the popularity, the Gumbel keys, the top-k order or the
# busiest-rank tie-break changes a hash and fails here.

_MT_UPPER, _MT_LOWER, _MT_MATRIX = np.uint32(0x80000000), np.uint32(0x7FFFFFFF), np.uint32(0x9908B0DF)


def _mt_twist(current, following, far):
    mixed = (current & _MT_UPPER) | (following & _MT_LOWER)
    odd = (mixed & np.uint32(1)).astype(bool)
    return far ^ (mixed >> np.uint32(1)) ^ np.where(odd, _MT_MATRIX, np.uint32(0))


def _mt19937(seed: int, count: int) -> np.ndarray:
    """The first ``count`` 32-bit outputs of MT19937 seeded by init_genrand(seed)."""
    words = [seed & 0xFFFFFFFF]
    for index in range(1, 624):
        words.append((1812433253 * (words[-1] ^ (words[-1] >> 30)) + index) & 0xFFFFFFFF)
    state = np.array(words, dtype=np.uint32)
    blocks = []
    for _ in range(-(-count // 624)):
        state[0:227] = _mt_twist(state[0:227], state[1:228], state[397:624])
        state[227:454] = _mt_twist(state[227:454], state[228:455], state[0:227])
        state[454:623] = _mt_twist(state[454:623], state[455:624], state[227:396])
        state[623:624] = _mt_twist(state[623:624], state[0:1], state[396:397])
        out = state.copy()
        out ^= out >> np.uint32(11)
        out ^= (out << np.uint32(7)) & np.uint32(0x9D2C5680)
        out ^= (out << np.uint32(15)) & np.uint32(0xEFC60000)
        out ^= out >> np.uint32(18)
        blocks.append(out)
    return np.concatenate(blocks)[:count]


def _torch_cpu_draws(num_tokens: int, *, num_experts: int = 512, draws: int = 5):
    """The (order, uniform) draws zipf_topk_ids takes from zipf_routing_generator(num_tokens)."""
    per_draw = (num_experts - 1) + 2 * num_tokens * num_experts
    stream = _mt19937(ZIPF_ROUTING_SEED + num_tokens, per_draw * draws)
    result = []
    for draw in range(draws):
        words = stream[draw * per_draw : (draw + 1) * per_draw]
        order = np.arange(num_experts, dtype=np.int64)
        for i in range(num_experts - 1):
            j = i + int(words[i]) % (num_experts - i)
            order[i], order[j] = order[j], order[i]
        pairs = words[num_experts - 1 :].astype(np.uint64).reshape(-1, 2)
        bits = ((pairs[:, 0] << np.uint64(32)) | pairs[:, 1]) & np.uint64((1 << 53) - 1)
        result.append((order, (bits.astype(np.float64) * 2.0**-53).reshape(num_tokens, num_experts)))
    return result


def _ids_sha256(ids) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def _golden_routing(num_tokens: int, ep: int):
    """The five draws' routing, [5, num_tokens, 10] int64."""
    draws = _torch_cpu_draws(num_tokens)
    return np.stack([_zipf_topk_ids_from_draws(order, uniform, 10, ep, 1.04) for order, uniform in draws])


# (tokens, ep): sha256 of the five draws' [5, tokens, 10] int64 ids (little-endian, C order)
# and each draw's distinct experts per EP rank after the busiest-rank swap.
#
# ZIPF_PUBLISHED: token points of the published rows (the sweep to 64 tokens). At 28 tokens
# and EP4, draw 2 breaks a tie in distinct experts by token slots (rank 3 onto rank 0); at
# 4 tokens and EP4, draws 1 and 3 break ties in both by the lowest rank (ranks 1 and 0).
ZIPF_PUBLISHED = {
    (32, 2): (
        "3fea688f179ee9f59c9cb3ea9b7d8918afb8bd09cc80c663f7691400451cd28d",
        [[80, 61], [73, 71], [77, 65], [70, 68], [74, 61]],
    ),
    (32, 4): (
        "070467c72f66238fa2402a25d021704145c29c77f455bdcb5a439f81c3872cab",
        [[41, 39, 29, 32], [40, 33, 38, 33], [39, 37, 28, 38], [38, 32, 36, 32], [37, 37, 34, 27]],
    ),
    (28, 4): (
        "9203bf7982afc8501fd2e497968993306e9d22613261e04f897f91e5702a0c7f",
        [[39, 25, 30, 24], [42, 31, 34, 30], [35, 24, 31, 35], [43, 37, 20, 23], [37, 32, 25, 34]],
    ),
    (4, 4): (
        "9aef52e817601cd4a52966efb61c4f353a1e0d74e1b2651ccdf8cc2c8d2db2e0",
        [[11, 7, 6, 7], [10, 3, 7, 10], [11, 5, 4, 8], [8, 8, 6, 6], [10, 9, 8, 7]],
    ),
}
# ZIPF_PINNED: 128 tokens (32 verify requests) and 512 tokens (128 requests, the sweep's
# last point), points of the sweep's extension past 64 tokens. No rows are published
# there; these values pin the draw the collector would time. The top-k of the collector
# that produced the published rows gives the same ids. At 128 tokens and EP4, draw 3
# breaks a tie in distinct experts by token slots (rank 3 onto rank 0); at 512 tokens and
# EP4, draws 3 and 4 do (ranks 1 and 2). At EP1 the one rank holds every routed expert.
ZIPF_PINNED = {
    (128, 2): (
        "e27cb39aa832b0b915b6d8974f66c747d7ebed88364504eacb75ed230a72b859",
        [[161, 154], [162, 153], [153, 139], [156, 143], [145, 137]],
    ),
    (128, 4): (
        "97ac2bc807b3826cc9319921e2596a5a4bccb681b96c7b81f875dd5e53edb73d",
        [[82, 79, 80, 74], [86, 78, 76, 75], [80, 73, 70, 69], [78, 71, 78, 72], [79, 66, 66, 71]],
    ),
    (512, 1): (
        "d7d3e05701341590f8b66f693ec9c1835bef2ec03453c1fdb06cdcb9295ba2e8",
        [[471], [478], [491], [481], [468]],
    ),
    (512, 4): (
        "d5010e33e39606b734d37debef3f12ca7da845cd5627fb44bd9e71495dc53d09",
        [[120, 117, 118, 116], [122, 120, 115, 121], [123, 123, 122, 123], [122, 119, 118, 122], [121, 115, 116, 116]],
    ),
}


def test_the_rebuilt_generator_is_mt19937():
    # The C++ standard's check: the 10000th output of a default-seeded mt19937 (seed 5489).
    assert int(_mt19937(5489, 10000)[-1]) == 4123659995


def test_the_rebuilt_draws_are_the_split_runs_torch_draws():
    """At 32 tokens and EP2 the GPU split run recorded, per draw of torch's own generator, the
    distinct experts on rank 0 and rank 1 and the token slots on rank 0 (split.json)."""
    local, other, slots = [], [], []
    for ids in _golden_routing(32, 2):
        flat = ids.ravel()
        local.append(len(set(flat[flat < 256].tolist())))
        other.append(len(set(flat[flat >= 256].tolist())))
        slots.append(int((flat < 256).sum()))
    assert local == [80, 73, 77, 70, 74]
    assert other == [61, 71, 65, 68, 61]
    assert slots == [186, 148, 174, 169, 206]


def _assert_golden(golden, num_tokens, ep):
    digest, distinct = golden[(num_tokens, ep)]
    ids = _golden_routing(num_tokens, ep)
    assert [_distinct_per_rank(draw, 512, ep) for draw in ids] == distinct
    assert _ids_sha256(ids) == digest


@pytest.mark.parametrize(("num_tokens", "ep"), sorted(ZIPF_PUBLISHED))
def test_zipf_routing_reproduces_the_draws_behind_the_published_rows(num_tokens, ep):
    _assert_golden(ZIPF_PUBLISHED, num_tokens, ep)


@pytest.mark.parametrize(("num_tokens", "ep"), sorted(ZIPF_PINNED))
def test_zipf_routing_reproduces_the_pinned_draws_past_64_tokens(num_tokens, ep):
    """128 and 512 tokens have no published rows: this pins the draws the extended sweep would time."""
    _assert_golden(ZIPF_PINNED, num_tokens, ep)


def test_tied_keys_go_to_the_lower_expert_index():
    """The published draws never tie (see above), so the sort kind cannot change their routing;
    tied keys show it. The stable argsort takes the lower expert index first, and a sort that
    is not stable (quicksort, heapsort) orders these ties differently."""
    uniform = np.random.default_rng(1).choice([0.2, 0.4, 0.6, 0.8], size=(64, 512))
    # Exponent 0 gives every expert the same popularity: the keys are the four Gumbel values.
    topk_ids = _zipf_topk_ids_from_draws(np.arange(512), uniform, 10, 1, 0.0)
    assert topk_ids.tolist() == [np.flatnonzero(row == 0.8)[:10].tolist() for row in uniform]


@pytest.mark.parametrize(("num_tokens", "ep"), sorted({**ZIPF_PUBLISHED, **ZIPF_PINNED}))
def test_zipf_topk_ids_reproduces_the_golden_draws(num_tokens, ep):
    """With torch (the collector image), the entry path the collector calls gives the same ids;
    without it this test skips and the rebuilt stream stands in."""
    with real_torch():
        from collector.helper import zipf_routing_generator, zipf_topk_ids

        generator = zipf_routing_generator(num_tokens)
        ids = np.stack([zipf_topk_ids(num_tokens, 512, 10, ep, 1.04, generator).numpy() for _ in range(5)])
    assert _ids_sha256(ids) == {**ZIPF_PUBLISHED, **ZIPF_PINNED}[(num_tokens, ep)][0]
