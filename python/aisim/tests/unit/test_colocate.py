# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``aisim colocate``: its config files, the Python API, the command and the example.

The numbers of a co-location answer are computed and tested in Rust
(``crates/core/src/colocation``). These tests cover what Python adds: reading
the files, resolving curve paths, filling the two defaults, calling the core
and presenting its answer. The command is run through
``aisim.supervision.main``, the function the ``aisim`` console script runs,
and once through ``aisim.main.main``, which has a second copy of the
``colocate`` branch.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

import aisim.capacity
import aisim.main as cli
from aisim import _runtime, colocation, supervision
from aisim.colocation.summary import format_summary

pytestmark = pytest.mark.unit

REPOSITORY = Path(__file__).resolve().parents[4]
EXAMPLE = REPOSITORY / "examples/cli/colocate/fractional.yaml"
WHOLE_GPU_EXAMPLE = REPOSITORY / "examples/cli/colocate/whole-gpu.yaml"
GIB = 1 << 30
# The KV bytes per token of Qwen3-4B (36 layers x 8 KV heads x 128 x K and V x 2 bytes), as the example states.
QWEN3_4B_KV_BYTES_PER_TOKEN = 147456
# The checkpoint geometry of Qwen3-4B: 36 layers, 8 key-value heads of 128, bfloat16.
QWEN3_4B_GEOMETRY = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "num_hidden_layers": 36,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}

# The curve file of the fractional example.
CURVES = {
    "schema": "aisim-share-curves/v1",
    "identity": {"model": "Qwen/Qwen3-4B", "hardware": "example-gpu", "backend": "vllm"},
    "workload": {"isl": 2048, "osl": 256, "chunk_tokens": 2048},
    "kv_bytes_per_token": QWEN3_4B_KV_BYTES_PER_TOKEN,
    "shares": [
        {
            "phi": 0.15,
            "fixed_overhead_bytes": 8 * GIB,
            "prefill_chunk_s": 0.415,
            "batch": [1],
            "mixed_s": [0.415],
            "decode_gpu_s": [0.0198],
            "decode_real_s": [0.0198],
        },
        {
            "phi": 0.20,
            "fixed_overhead_bytes": 8 * GIB,
            "prefill_chunk_s": 0.269,
            "batch": [1],
            "mixed_s": [0.269],
            "decode_gpu_s": [0.0150],
            "decode_real_s": [0.0150],
        },
    ],
}
SLA = {"rate_rps": 0.1, "ttft_max_s": 20, "itl_max_s": 0.1}
POLICY = {"sla": SLA, "arrivals": "poisson", "reliability": {"tau_min_s": 3600}}
GPU = {"hbm_bytes": 96 * GIB, "sm_count": 188}
# One engine of the example at its chosen share: what a resident of the full GPU takes.
ENGINE = {"share": 0.2, "memory_bytes": 9269411840}
# A mean time to violation no measured share reaches: every share is blocked by the reliability target.
UNREACHABLE = {"tau_min_s": 1e12}


def _plan(curves: Any = "curves.yaml", **model_fields: Any) -> dict[str, Any]:
    model = {"name": "qwen3-4b", "deployment": "aggregated", "replicas": 5, "curves": curves, **POLICY}
    return {"gpu": dict(GPU), "models": [{**model, **model_fields}]}


def _admit(residents: int, curves: Any = "curves.yaml", **candidate_fields: Any) -> dict[str, Any]:
    candidate = {"worker": "aggregated", "curves": curves, **POLICY, **candidate_fields}
    return {"gpu": dict(GPU), "residents": [dict(ENGINE) for _ in range(residents)], "candidate": candidate}


def _evaluate(curves: Any = "curves.yaml", **fields: Any) -> dict[str, Any]:
    return {"worker": "aggregated", "curves": curves, **POLICY, **fields}


def _write(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return path


def _files(folder: Path, config: dict[str, Any], curves: dict[str, Any] | None = None) -> Path:
    """Write a config and the curve file it names next to it; return the config's path."""
    _write(folder / "curves.yaml", CURVES if curves is None else curves)
    return _write(folder / "config.yaml", config)


def _without_kv(**identity: Any) -> dict[str, Any]:
    curves = copy.deepcopy(CURVES)
    del curves["kv_bytes_per_token"]
    curves["identity"].update(identity)
    return curves


def _run(*argv: object, main: Any = supervision.main) -> int:
    """Run ``aisim colocate`` as the console script does, or through ``main``, and return its exit code."""
    try:
        return main(["colocate", *(str(item) for item in argv)])
    except SystemExit as stop:
        # argparse reports a usage error, and prints help, by exiting.
        return stop.code


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _no_estimate(*args: Any, **kwargs: Any) -> int:
    raise AssertionError("kv_bytes_per_token is supplied; it must not be derived")


# --- Config validation ------------------------------------------------------------------------


def _refused(command: str, config: Any) -> str:
    """The message of the ``ValueError`` a config is refused with, by the loader or by the core."""
    with pytest.raises(ValueError) as refused:
        colocation.execute(colocation.prepare(command, config))
    return str(refused.value)


@pytest.mark.parametrize(
    ("command", "config", "path"),
    [
        ("plan", {**_plan(curves=CURVES), "pool": "shared"}, "pool"),
        ("plan", _plan(curves=CURVES, replica=2), "models[0].replica"),
        ("plan", _plan(curves=CURVES, sla={**SLA, "ttft_s": 20}), "models[0].sla.ttft_s"),
        ("plan", _plan(curves=CURVES, reliability={"tau_min": 3600}), "models[0].reliability.tau_min"),
        ("plan", {**_plan(curves=CURVES), "gpu": {**GPU, "memory": 1}}, "gpu.memory"),
        ("admit", _admit(1, curves=CURVES, replicas=2), "candidate.replicas"),
        ("admit", {**_admit(1, curves=CURVES), "residents": [{**ENGINE, "name": "a"}]}, "residents[0].name"),
        ("evaluate", _evaluate(curves=CURVES, gpu=GPU), "gpu"),
    ],
)
def test_an_unknown_key_is_refused_by_the_core_and_named(command, config, path):
    assert f"{command} request: {path}: unknown field" in _refused(command, config)


@pytest.mark.parametrize(
    ("config", "path"),
    [
        (_plan(curves=CURVES, sla={**SLA, "rate_rps": "0.1"}), "models[0].sla.rate_rps: "),
        (_plan(curves=CURVES, sla={**SLA, "ttft_max_s": True}), "models[0].sla.ttft_max_s: "),
        (_plan(curves=CURVES, replicas=1.5), "models[0].replicas: "),
        (_plan(curves=CURVES, replicas=True), "models[0].replicas: "),
        (_plan(curves=CURVES, arrivals="bursty"), "models[0].arrivals: "),
        (_plan(curves=CURVES, deployment="both"), "models[0].deployment: "),
        (_plan(curves=CURVES, sizing="generous"), "models[0].sizing: "),
        (_plan(curves=CURVES, itl_policy="p99"), "models[0].itl_policy: "),
        (_plan(curves=CURVES, name=""), "models[0].name "),
        (_plan(curves=7), "models[0].curves: "),
        (_plan(curves=[CURVES]), "models[0].curves[0]: "),
        ({**_plan(curves=CURVES), "pools": "mixed"}, "pools: "),
        ({**_plan(curves=CURVES), "gpu": {"hbm_bytes": "96GiB"}}, "gpu.hbm_bytes: "),
        ({**_plan(curves=CURVES), "gpu": {**GPU, "sm_count": 188.0}}, "gpu.sm_count: "),
        ({**_plan(curves=CURVES), "existing_gpus": [{"pool": "spare"}]}, "existing_gpus[0].pool: "),
    ],
)
def test_a_value_of_the_wrong_type_is_refused_by_the_core_and_named(config, path):
    assert path in _refused("plan", config)


@pytest.mark.parametrize(
    ("command", "config", "missing"),
    [
        ("plan", {"gpu": GPU}, "models"),
        ("plan", {"models": _plan(curves=CURVES)["models"]}, "gpu"),
        ("plan", {**_plan(curves=CURVES), "gpu": None}, "gpu"),
        (
            "plan",
            {
                **_plan(curves=CURVES),
                "models": [{key: value for key, value in _plan(curves=CURVES)["models"][0].items() if key != "sla"}],
            },
            "sla",
        ),
        ("plan", _plan(curves=CURVES, sla={"ttft_max_s": 20, "itl_max_s": 0.1}), "rate_rps"),
        ("plan", _plan(curves=None), "curves"),
        ("admit", {"gpu": GPU}, "candidate"),
        ("evaluate", {key: value for key, value in _evaluate(curves=CURVES).items() if key != "worker"}, "worker"),
        ("evaluate", {key: value for key, value in _evaluate(curves=CURVES).items() if key != "arrivals"}, "arrivals"),
    ],
)
def test_a_missing_required_key_is_refused_by_the_core_and_named(command, config, missing):
    assert f"missing field `{missing}`" in _refused(command, config)


@pytest.mark.parametrize(
    ("command", "config"),
    [
        ("plan", {**_plan(curves=CURVES), "models": "qwen3-4b"}),
        ("plan", {**_plan(curves=CURVES), "models": [None, 3, [], "x"]}),
        ("plan", {**_plan(curves=CURVES), "models": {"name": "qwen3-4b"}}),
        ("plan", {**_plan(curves=CURVES), "gpu": [GPU]}),
        ("plan", {**_plan(curves=CURVES), "gpu": "h200"}),
        ("plan", {**_plan(curves=CURVES), "existing_gpus": {"pool": "shared"}}),
        ("plan", {**_plan(curves=CURVES), "existing_gpus": [{"pool": "shared", "residents": [None]}]}),
        ("admit", {**_admit(0, curves=CURVES), "candidate": [1]}),
        ("admit", {**_admit(0, curves=CURVES), "residents": "none"}),
        ("evaluate", _evaluate(curves=12)),
        ("evaluate", _evaluate(curves=CURVES, sla=[0.1])),
        ("evaluate", _evaluate(curves=CURVES, reliability={"tau_min_s": {"value": None}})),
        ("plan", {}),
        ("admit", {}),
        ("evaluate", {}),
    ],
)
def test_a_config_of_any_shape_is_a_value_error_and_never_a_crash(command, config):
    assert _refused(command, config).startswith("invalid co-location input: ")


@pytest.mark.parametrize(
    ("command", "config", "message"),
    [
        ("plan", _plan(curves=CURVES, sla={**SLA, "itl_max_s": float("nan")}), "models[0].sla.itl_max_s: nan "),
        ("admit", {**_admit(0, curves=CURVES), "gpu": {"hbm_bytes": float("inf")}}, "gpu.hbm_bytes: inf "),
        (
            "evaluate",
            _evaluate(curves={**CURVES, "shares": [{**CURVES["shares"][0], "mixed_s": [-float("inf")]}]}),
            "curves.shares[0].mixed_s[0]: -inf ",
        ),
    ],
)
def test_a_number_json_cannot_carry_is_refused_with_its_path(command, config, message):
    assert _refused(command, config) == f"{message}is not a finite number"


def test_a_value_json_cannot_carry_is_refused_with_its_path(tmp_path):
    assert _refused("plan", {**_plan(curves=CURVES), "gpu": {1: 2}}) == "gpu: key 1 is not a string"
    assert _refused("evaluate", _evaluate(curves=CURVES, sla={"rate_rps": {0.1}})) == (
        "sla.rate_rps: a set is not a JSON value"
    )
    # A YAML date, in the config and in a curve file, is refused with the file and the path.
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(_evaluate(curves="curves.yaml")) + "sm_count: 2026-12-08\n", encoding="utf-8"
    )
    _write(tmp_path / "curves.yaml", {**CURVES, "identity": {**CURVES["identity"], "measured": "x"}})
    with pytest.raises(ValueError, match="^sm_count: a date is not a JSON value$"):
        colocation.load_config("evaluate", tmp_path / "config.yaml")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(_evaluate(curves="curves.yaml")), encoding="utf-8")
    text = (tmp_path / "curves.yaml").read_text(encoding="utf-8").replace("measured: x", "measured: 2026-12-08")
    (tmp_path / "curves.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        colocation.load_config("evaluate", tmp_path / "config.yaml")
    assert str(refused.value) == f"{tmp_path / 'curves.yaml'}: identity.measured: a date is not a JSON value"


def test_the_loader_refuses_a_schema_key_and_an_empty_curve_path():
    with pytest.raises(ValueError, match="^schema: unknown key"):
        colocation.prepare("evaluate", {"schema": "aisim-colocation-evaluate-request/v1", **_evaluate(curves=CURVES)})
    with pytest.raises(ValueError, match="^curves: the curve file's path is empty$"):
        colocation.prepare("evaluate", _evaluate(curves=""))


def test_a_gpu_needs_a_memory_capacity_or_a_system_to_read_it_from():
    with pytest.raises(ValueError, match="gpu: give hbm_bytes, or system"):
        colocation.prepare("plan", {**_plan(), "gpu": {"sm_count": 188}})
    with pytest.raises(ValueError, match="gpu.system 7 must be the name of a packaged system spec"):
        colocation.prepare("plan", {**_plan(), "gpu": {"system": 7, "hbm_bytes": 1e11}})


def test_an_unknown_action_is_refused():
    with pytest.raises(ValueError, match="unknown colocate action 'pack'"):
        colocation.prepare("pack", _plan())


def test_a_key_that_is_absent_or_null_is_not_sent_so_the_core_applies_its_default():
    config = _plan(curves=CURVES, sizing=None, itl_policy=None)
    config["models"][0].pop("replicas")
    config["pools"] = None

    request = colocation.prepare("plan", config).request

    assert set(request) == {"schema", "gpu", "models"}
    assert set(request["models"][0]) == {"name", "deployment", "curves", "sla", "arrivals", "reliability"}
    assert request["models"][0]["reliability"] == {"tau_min_s": 3600.0}
    # The core's defaults: one replica, separate pools.
    result = colocation.plan(config)
    assert result["models"][0]["replicas"] == 1
    assert result["pools"] == "separate"


def test_a_latency_ceiling_is_optional_in_the_file_and_only_what_was_written_is_sent():
    # Which ceiling a worker kind needs is the core's rule, not this package's.
    for sla in ({"rate_rps": 0.1}, {"rate_rps": 0.1, "itl_max_s": 0.1}, {"rate_rps": 0.1, "ttft_max_s": 20}):
        request = colocation.prepare("evaluate", _evaluate(curves=CURVES, sla=sla)).request
        assert request["candidate"]["sla"] == sla


# --- Curve files ------------------------------------------------------------------------------


def test_a_relative_curve_path_starts_at_the_folder_of_the_config_file(tmp_path, monkeypatch):
    config = _files(tmp_path / "configs", _plan(curves="measured/qwen.yaml"))
    measured = _write(tmp_path / "configs/measured/qwen.yaml", CURVES)
    # A file of the same name in the working directory must not be the one read.
    elsewhere = tmp_path / "elsewhere"
    _write(elsewhere / "measured/qwen.yaml", {**CURVES, "kv_bytes_per_token": 1})
    monkeypatch.chdir(elsewhere)

    request = colocation.load_config("plan", config)

    assert request.request["models"][0]["curves"] == CURVES
    assert request.inputs["config"] == str(config)
    assert request.inputs["curves"] == [
        {
            "field": "models[0].curves",
            "model": "qwen3-4b",
            "path": str(measured),
            "kv_bytes_per_token": {"value": QWEN3_4B_KV_BYTES_PER_TOKEN, "source": "curve_file"},
        }
    ]


def test_a_config_opened_through_a_linked_folder_resolves_curves_in_the_real_folder(tmp_path):
    _files(tmp_path / "real/configs", _plan(curves="../curves.yaml"))
    _write(tmp_path / "real/curves.yaml", CURVES)
    (tmp_path / "link").symlink_to(tmp_path / "real/configs", target_is_directory=True)

    request = colocation.load_config("plan", tmp_path / "link/config.yaml")

    # ".." is the parent of the folder that holds the file, not of the link.
    assert request.inputs["curves"][0]["path"] == str(tmp_path / "real/curves.yaml")


def test_an_absolute_curve_path_is_used_as_written(tmp_path):
    curves = _write(tmp_path / "data/curves.yaml", CURVES)
    config = _write(tmp_path / "configs/config.yaml", _evaluate(curves=str(curves)))

    request = colocation.load_config("evaluate", config)

    assert request.request["candidate"]["curves"] == CURVES
    assert request.inputs["curves"][0] == {
        "field": "curves",
        "path": str(curves),
        "kv_bytes_per_token": {"value": QWEN3_4B_KV_BYTES_PER_TOKEN, "source": "curve_file"},
    }


def test_a_config_mapping_resolves_curve_paths_from_base_dir_or_the_working_directory(tmp_path, monkeypatch):
    _write(tmp_path / "given/curves.yaml", CURVES)
    _write(tmp_path / "cwd/curves.yaml", {**CURVES, "kv_bytes_per_token": 2})
    monkeypatch.chdir(tmp_path / "cwd")

    given = colocation.prepare("admit", _admit(0), base_dir=tmp_path / "given")
    default = colocation.prepare("admit", _admit(0))

    assert given.request["candidate"]["curves"]["kv_bytes_per_token"] == QWEN3_4B_KV_BYTES_PER_TOKEN
    assert given.inputs["config"] is None
    assert default.request["candidate"]["curves"]["kv_bytes_per_token"] == 2
    assert default.inputs["curves"][0]["path"] == str(tmp_path / "cwd/curves.yaml")


def test_an_inline_curve_document_is_sent_as_it_is():
    request = colocation.prepare("evaluate", _evaluate(curves=CURVES))

    assert request.request["candidate"]["curves"] == CURVES
    assert request.inputs["curves"] == [
        {
            "field": "curves",
            "inline": True,
            "kv_bytes_per_token": {"value": QWEN3_4B_KV_BYTES_PER_TOKEN, "source": "curve_file"},
        }
    ]


def test_a_json_config_and_a_json_curve_file_are_read(tmp_path):
    (tmp_path / "curves.json").write_text(json.dumps(CURVES), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps(_plan(curves="curves.json")), encoding="utf-8")

    assert colocation.load_config("plan", config).request["models"][0]["curves"] == CURVES


def test_a_curve_file_that_cannot_be_read_is_named(tmp_path):
    config = _write(tmp_path / "config.yaml", _plan(curves="absent.yaml"))

    with pytest.raises(ValueError, match="could not read configuration") as refused:
        colocation.load_config("plan", config)

    assert str(tmp_path / "absent.yaml") in str(refused.value)


def test_a_curve_file_that_is_not_a_mapping_is_named(tmp_path):
    config = _write(tmp_path / "config.yaml", _plan())
    (tmp_path / "curves.yaml").write_text("- phi: 0.2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain one YAML mapping") as refused:
        colocation.load_config("plan", config)

    assert str(tmp_path / "curves.yaml") in str(refused.value)


def test_a_key_written_twice_is_refused_in_the_config_and_in_the_curve_file(tmp_path):
    # Both readers keep the last value of a repeated key: the first measurement would be dropped without a word.
    config = _files(tmp_path, _plan())
    text = yaml.safe_dump(CURVES, sort_keys=False)
    (tmp_path / "curves.yaml").write_text(text + "kv_bytes_per_token: 1\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=r"curves\.yaml: key 'kv_bytes_per_token' is written twice, on lines \d+ and \d+"
    ):
        colocation.load_config("plan", config)

    _write(tmp_path / "curves.yaml", CURVES)
    config.write_text(config.read_text(encoding="utf-8") + "gpu: {hbm_bytes: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"config\.yaml: key 'gpu' is written twice, on lines 1 and \d+"):
        colocation.load_config("plan", config)

    repeated = tmp_path / "repeated.json"
    repeated.write_text('{"worker": "decode", "worker": "prefill"}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"repeated\.json: key 'worker' is written twice in one object"):
        colocation.load_config("evaluate", repeated)


def test_a_curve_file_named_by_several_models_is_read_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(aisim.capacity, "estimate_kv_bytes_per_token", lambda *args, **kwargs: calls.append(args) or 7)
    config = _plan()
    config["models"].append({**config["models"][0], "name": "second"})

    request = colocation.load_config("plan", _files(tmp_path, config, _without_kv()))

    assert len(calls) == 1
    assert [record["model"] for record in request.inputs["curves"]] == ["qwen3-4b", "second"]
    assert [model["curves"]["kv_bytes_per_token"] for model in request.request["models"]] == [7, 7]


# --- Defaults ---------------------------------------------------------------------------------


def test_kv_bytes_per_token_is_derived_when_the_curve_file_omits_it_and_the_output_says_so(tmp_path, monkeypatch):
    calls = []

    def estimate(model, **options):
        calls.append((model, options))
        return 123456

    monkeypatch.setattr(aisim.capacity, "estimate_kv_bytes_per_token", estimate)
    curves = _without_kv(backend="sglang")
    config = _files(tmp_path, _plan(), curves)

    request = colocation.load_config("plan", config)

    # An engine on a share of a GPU runs on one GPU: no tensor or pipeline parallelism.
    assert calls == [("Qwen/Qwen3-4B", {"tp_size": 1, "pp_size": 1, "backend": "sglang"})]
    assert request.request["models"][0]["curves"] == {**curves, "kv_bytes_per_token": 123456}
    record = {
        "value": 123456,
        "source": "analytic",
        "estimator": "aisim.capacity.estimate_kv_bytes_per_token",
        "model": "Qwen/Qwen3-4B",
        "backend": "sglang",
        "tp_size": 1,
        "pp_size": 1,
    }
    assert request.inputs["curves"][0]["kv_bytes_per_token"] == record
    # The file on disk is not rewritten.
    assert "kv_bytes_per_token" not in yaml.safe_load((tmp_path / "curves.yaml").read_text(encoding="utf-8"))
    # The report and the summary carry the provenance.
    document = colocation.report(request, colocation.execute(request))
    assert document["inputs"]["curves"][0]["kv_bytes_per_token"] == record
    assert (
        "kv_bytes_per_token 123456, derived analytically by aisim.capacity.estimate_kv_bytes_per_token "
        "for Qwen/Qwen3-4B on sglang (not supplied by the curve file)"
    ) in format_summary(document)


def test_a_null_kv_bytes_per_token_is_derived_like_an_absent_one(monkeypatch):
    monkeypatch.setattr(aisim.capacity, "estimate_kv_bytes_per_token", lambda *args, **kwargs: 5)

    request = colocation.prepare("evaluate", _evaluate(curves={**CURVES, "kv_bytes_per_token": None}))

    assert request.request["candidate"]["curves"]["kv_bytes_per_token"] == 5
    assert request.inputs["curves"][0]["kv_bytes_per_token"]["source"] == "analytic"


def test_a_supplied_kv_bytes_per_token_is_never_derived(monkeypatch):
    monkeypatch.setattr(aisim.capacity, "estimate_kv_bytes_per_token", _no_estimate)

    request = colocation.prepare("evaluate", _evaluate(curves=CURVES))

    assert request.inputs["curves"][0]["kv_bytes_per_token"] == {
        "value": QWEN3_4B_KV_BYTES_PER_TOKEN,
        "source": "curve_file",
    }
    assert "kv_bytes_per_token 147456, from the curve file" in format_summary(
        colocation.report(request, colocation.execute(request))
    )


def test_the_derived_kv_bytes_per_token_of_the_qwen3_4b_geometry_is_the_hand_count(tmp_path):
    # An independent figure: 36 layers x 8 KV heads x 128 dimensions x 2 (K and V) x 2 bytes = 147456.
    checkpoint = tmp_path / "qwen3-4b"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(QWEN3_4B_GEOMETRY), encoding="utf-8")

    request = colocation.prepare("evaluate", _evaluate(curves=_without_kv(model=str(checkpoint))))

    assert request.request["candidate"]["curves"]["kv_bytes_per_token"] == QWEN3_4B_KV_BYTES_PER_TOKEN


@pytest.mark.parametrize(
    ("identity", "message"),
    [
        ({"backend": None}, "cannot be derived without identity.backend; set kv_bytes_per_token or identity.backend"),
        ({"model": " "}, "cannot be derived without identity.model; set kv_bytes_per_token or identity.model"),
        ({"backend": "my-engine"}, "cannot be derived for identity.backend 'my-engine' (known: sglang, trtllm, vllm)"),
    ],
)
def test_kv_bytes_per_token_is_not_guessed_without_the_model_and_a_known_backend(monkeypatch, identity, message):
    monkeypatch.setattr(aisim.capacity, "estimate_kv_bytes_per_token", _no_estimate)

    with pytest.raises(ValueError) as refused:
        colocation.prepare("evaluate", _evaluate(curves=_without_kv(**identity)))

    assert str(refused.value).startswith("curves (inline): kv_bytes_per_token is not given and ")
    assert message in str(refused.value)


def test_a_curve_file_without_an_identity_cannot_have_kv_bytes_per_token_derived(tmp_path):
    curves = _without_kv()
    del curves["identity"]

    with pytest.raises(ValueError, match="cannot be derived without identity.model") as refused:
        colocation.load_config("plan", _files(tmp_path, _plan(), curves))

    assert str(refused.value).startswith(f"{tmp_path / 'curves.yaml'}: ")


def test_a_failed_derivation_says_to_state_kv_bytes_per_token(monkeypatch):
    def fail(*args: Any, **kwargs: Any) -> int:
        raise OSError("no network")

    monkeypatch.setattr(aisim.capacity, "estimate_kv_bytes_per_token", fail)

    with pytest.raises(ValueError) as refused:
        colocation.prepare("evaluate", _evaluate(curves=_without_kv()))

    assert str(refused.value) == (
        "curves (inline): kv_bytes_per_token is not given and could not be derived for model 'Qwen/Qwen3-4B': "
        "no network; set kv_bytes_per_token in the curve file"
    )


def test_the_memory_capacity_comes_from_the_system_spec_when_hbm_bytes_is_absent():
    spec = REPOSITORY / "python/aisim/src/aisim_core/systems/rtx_pro_6000_server.yaml"
    capacity = yaml.safe_load(spec.read_text(encoding="utf-8"))["gpu"]["mem_capacity"]
    config = {**_plan(curves=CURVES), "gpu": {"system": "rtx_pro_6000_server", "sm_count": 188}}

    request = colocation.prepare("plan", config)

    assert request.request["gpu"] == {"hbm_bytes": capacity, "sm_count": 188}
    record = request.inputs["hbm_bytes"]
    assert (record["value"], record["source"], record["system"]) == (capacity, "system_spec", "rtx_pro_6000_server")
    assert Path(record["spec"]).name == "rtx_pro_6000_server.yaml"
    document = colocation.report(request, colocation.execute(request))
    assert document["result"]["gpu"]["hbm_bytes"] == capacity
    assert "(gpu.mem_capacity of system spec rtx_pro_6000_server), 188 SMs" in format_summary(document)


def test_a_stated_hbm_bytes_is_used_and_the_system_spec_is_not_read():
    config = {**_admit(0, curves=CURVES), "gpu": {"system": "no_such_system", "hbm_bytes": 1e11}}

    request = colocation.prepare("admit", config)

    assert request.request["gpu"] == {"hbm_bytes": 1e11}
    assert request.inputs["hbm_bytes"] == {"value": 1e11, "source": "config"}


@pytest.mark.parametrize(
    ("system", "message"),
    [
        ("no_such_system", "gpu.system 'no_such_system' is not a system spec packaged with AISim (known: "),
        ("../h200_sxm", "gpu.system '../h200_sxm' must be the name of a packaged system spec, not a path"),
        # A YAML file of the systems folder that is not a system spec has no GPU memory.
        ("query_versions", "has no positive integer gpu.mem_capacity; give gpu.hbm_bytes instead"),
    ],
)
def test_a_system_without_a_packaged_memory_capacity_is_refused(system, message):
    with pytest.raises(ValueError) as refused:
        colocation.prepare("plan", {**_plan(curves=CURVES), "gpu": {"system": system}})

    assert message in str(refused.value)


# --- Python API -------------------------------------------------------------------------------


def test_plan_admit_and_evaluate_return_the_parsed_response_of_the_core(tmp_path):
    plan = colocation.plan(_files(tmp_path / "plan", _plan()))
    admitted = colocation.admit(_files(tmp_path / "admit", _admit(4)))
    evaluated = colocation.evaluate(_files(tmp_path / "evaluate", _evaluate(sm_count=188)))

    assert plan["schema"] == "aisim-colocation-plan/v1"
    assert [packing["all_placed"] for packing in plan["packings"]] == [True]
    assert admitted["schema"] == "aisim-colocation-admit/v1"
    assert admitted["admitted"] is True
    assert admitted["placement"] == 0.2
    assert evaluated["schema"] == "aisim-colocation-evaluate/v1"
    assert evaluated["options"][0] == 0.2
    # The same worker, sized once per entry point.
    assert evaluated["shares"] == admitted["evaluation"]["shares"] == plan["models"][0]["aggregated"]["shares"]


def test_the_api_takes_a_mapping_a_path_or_a_prepared_request(tmp_path):
    config = _files(tmp_path, _evaluate())
    from_path = colocation.evaluate(config)

    assert colocation.evaluate(str(config)) == from_path
    assert colocation.evaluate(_evaluate(), base_dir=tmp_path) == from_path
    assert colocation.evaluate(_evaluate(curves=CURVES)) == from_path
    assert colocation.evaluate(colocation.load_config("evaluate", config)) == from_path
    with pytest.raises(ValueError, match="prepared for colocate evaluate, not plan"):
        colocation.plan(colocation.load_config("evaluate", config))
    with pytest.raises(ValueError, match="base_dir applies to a config mapping"):
        colocation.evaluate(config, base_dir=tmp_path)


def test_the_request_sent_to_the_core_reproduces_the_response():
    request = colocation.prepare("plan", _plan(curves=CURVES))

    assert request.request["schema"] == "aisim-colocation-plan-request/v1"
    again = json.loads(_runtime.colocation_plan_json(json.dumps(request.request)))
    assert again == colocation.plan(request)
    assert colocation.report(request, again) == {
        "schema": "aisim-colocation-report/v1",
        "command": "plan",
        "inputs": request.inputs,
        "request": request.request,
        "result": again,
    }


@pytest.mark.parametrize(
    ("command", "config"),
    [
        *(("plan", _plan(curves=CURVES, deployment=mode)) for mode in ("aggregated", "disaggregated", "compare")),
        *(("plan", {**_plan(curves=CURVES), "pools": pools}) for pools in ("separate", "shared")),
        *(("plan", _plan(curves=CURVES, sizing=sizing)) for sizing in ("nominal", "conservative")),
        *(("plan", _plan(curves=CURVES, itl_policy=policy)) for policy in ("mean", "every_gap")),
        ("plan", _plan(curves=CURVES, arrivals="deterministic", reliability=None)),
        ("plan", _plan(curves=CURVES, reliability={"p_tol": 0.9, "window_s": 600})),
        ("plan", _plan(curves=CURVES, reliability={"p_tol": 0.9, "window_ticks": 100})),
        *(
            ("plan", {**_plan(curves=CURVES), "existing_gpus": [{"name": "a", "pool": pool, "residents": [ENGINE]}]})
            for pool in ("aggregated", "prefill", "decode")
        ),
        ("plan", {**_plan(curves=CURVES), "pools": "shared", "existing_gpus": [{"pool": "shared"}]}),
        *(("evaluate", _evaluate(curves=CURVES, worker=worker)) for worker in ("aggregated", "prefill")),
        ("evaluate", _evaluate(curves=CURVES, worker="decode", handoff_rate_rps=0.1, sm_count=188)),
        ("evaluate", _evaluate(curves=CURVES, worker="decode", prefill_share=0.2)),
    ],
)
def test_every_value_the_config_accepts_is_one_the_core_accepts(command, config):
    # The config lists the choices; the core defines them. A choice the core does not know would be refused here.
    result = colocation.execute(colocation.prepare(command, config))

    assert result["schema"] == f"aisim-colocation-{command}/v1"


@pytest.mark.parametrize(
    ("config", "message"),
    [
        # One request the core cannot read and one it reads and refuses; the core's tests own every message.
        (_plan(curves={**CURVES, "schema": "aisim-share-curves/v0"}), "models[0].curves"),
        (_plan(curves=CURVES, replicas=0), "replicas must be at least 1"),
    ],
)
def test_what_a_value_means_is_judged_by_the_core_and_a_rejection_is_a_value_error(config, message):
    with pytest.raises(ValueError) as refused:
        colocation.plan(config)

    assert str(refused.value).startswith("invalid ")
    assert message in str(refused.value)


# --- Command: help ----------------------------------------------------------------------------


def test_help_names_the_three_actions(capsys):
    assert _run("--help") == 0

    text = _one_line(capsys.readouterr().out)
    assert "usage: aisim colocate [-h] {plan,admit,evaluate}" in text
    assert "plan Size every model at every measured share and pack the workers onto GPUs." in text
    assert "admit Test one candidate worker against the residents of one GPU." in text
    assert "evaluate Size one worker at every measured share, with no GPU involved." in text
    assert "AISim does not measure the curves and does not interpolate between measured shares." in text


@pytest.mark.parametrize(
    ("action", "options"),
    [
        ("plan", ["-c FILE", "--output-dir OUTPUT_DIR", "--overwrite", "--format {table,json}"]),
        ("admit", ["-c FILE", "--format {table,json}"]),
        ("evaluate", ["-c FILE", "--format {table,json}"]),
    ],
)
def test_help_of_every_action_lists_its_options_and_its_exit_code(capsys, action, options):
    assert _run(action, "--help") == 0

    text = _one_line(capsys.readouterr().out)
    assert f"usage: aisim colocate {action} [-h]" in text
    for option in options:
        assert option in text
    assert "The exit code is 1 when" in text


@pytest.mark.parametrize(
    "argv", [[], ["plan"], ["pack", "-c", "x.yaml"], ["admit", "-c", "x.yaml", "--output-dir", "o"]]
)
def test_a_wrong_command_line_is_a_usage_error(capsys, argv):
    assert _run(*argv) == 2

    assert "usage: aisim " in capsys.readouterr().err


def test_building_the_parser_does_not_import_the_planner():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, aisim.cli_args\n"
            "aisim.cli_args.build_parser().parse_args(['colocate', 'plan', '-c', 'x.yaml'])\n"
            "loaded = [name for name in sys.modules if name.startswith(('aisim.colocation', 'aisim._runtime'))]\n"
            "assert not loaded, loaded\n",
        ],
        check=True,
        timeout=60,
    )


# --- Command: plan ----------------------------------------------------------------------------


def test_plan_prints_the_summary_and_writes_the_report(tmp_path, capsys):
    config = _files(tmp_path, _plan())
    output = tmp_path / "out"

    assert _run("plan", "-c", config, "--output-dir", output) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert lines[0] == "GPU: 96.00 GiB of memory (gpu.hbm_bytes), 188 SMs; pools separate"
    assert f"  qwen3-4b: {tmp_path / 'curves.yaml'}; kv_bytes_per_token 147456, from the curve file" in lines
    table = [line.split() for line in lines]
    # Per model and measured share: share, SM percent and count, batches, utilization, queue ceiling, memory.
    assert ["qwen3-4b", "aggregated", "0.200", "20.0", "38", "1", "1", "0.411", "4"] in [row[:9] for row in table]
    assert ["qwen3-4b", "aggregated", "0.150", "15.0", "29", "1", "1", "0.548", "3"] in [row[:9] for row in table]
    chosen = next(line for line in lines if line.endswith("chosen"))
    blocked = next(line for line in lines if line.endswith("blocked by mean_time_to_violation_s"))
    assert "mean time to violation 10.8 h (target 1 h)    8.63 GiB" in chosen
    assert "mean time to violation 34.3 min (target 1 h)  8.63 GiB" in blocked
    # Per GPU: what is placed, and the share and the memory left.
    assert "Packing: 1 GPU (1 new), lower bound 1; every model placed" in lines
    assert ["aggregated", "0", "0.000", "52.84", "GiB", "5", "x", "qwen3-4b", "aggregated", "at", "0.200"] in table
    assert lines[-1] == f"Wrote {output / 'colocation.json'}"

    assert [entry.name for entry in output.iterdir()] == ["colocation.json"]
    text = (output / "colocation.json").read_text(encoding="utf-8")
    report = json.loads(text)
    assert text == json.dumps(report, indent=2, allow_nan=False) + "\n"
    request = colocation.load_config("plan", config)
    assert report == colocation.report(request, colocation.execute(request))
    assert list(report) == ["schema", "command", "inputs", "request", "result"]
    assert (report["schema"], report["command"]) == ("aisim-colocation-report/v1", "plan")
    # The reason of a share that is not admitted is the failed check, with the figures the core returned.
    assert lines[lines.index("Shares that are not admitted") + 1] == (
        "  qwen3-4b aggregated at 0.150: mean_time_to_violation_s failed: 34.3 min < required 1 h"
    )
    rejected = report["result"]["models"][0]["aggregated"]["shares"][0]
    (failed,) = (check for check in rejected["verdict"]["checks"] if not check["passed"])
    assert (failed["name"], failed["comparison"], failed["limit"]) == ("mean_time_to_violation_s", "at_least", 3600.0)
    assert failed["value"] / 60 == pytest.approx(34.3, abs=0.05)


def test_plan_prints_the_report_as_json(tmp_path, capsys):
    config = _files(tmp_path, _plan())

    assert _run("plan", "-c", config, "--output-dir", tmp_path / "out", "--format", "json") == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == (tmp_path / "out/colocation.json").read_text(encoding="utf-8")
    assert json.loads(captured.out)["result"]["schema"] == "aisim-colocation-plan/v1"


def test_plan_runs_the_same_through_the_second_entry_point(tmp_path, capsys):
    config = _files(tmp_path, _plan())

    assert _run("plan", "-c", config, "--output-dir", tmp_path / "first", main=cli.main) == 0
    first = capsys.readouterr().out
    assert _run("plan", "-c", config, "--output-dir", tmp_path / "second") == 0
    second = capsys.readouterr().out

    assert first.replace(str(tmp_path / "first"), "OUT") == second.replace(str(tmp_path / "second"), "OUT")
    assert (tmp_path / "first/colocation.json").read_bytes() == (tmp_path / "second/colocation.json").read_bytes()
    # A config error is a usage error there as well.
    assert _run("plan", "-c", tmp_path / "absent.yaml", "--output-dir", tmp_path / "third", main=cli.main) == 2
    assert not (tmp_path / "third").exists()


def test_plan_exits_1_when_a_model_has_no_admissible_share_and_names_the_check_at_every_share(tmp_path, capsys):
    config = _files(tmp_path, _plan(reliability=UNREACHABLE))

    assert _run("plan", "-c", config, "--output-dir", tmp_path / "out") == 1

    lines = capsys.readouterr().out.splitlines()
    assert sum(line.endswith("blocked by mean_time_to_violation_s") for line in lines) == 2
    assert not any(line.endswith("chosen") for line in lines)
    # The answer is still a result, and it is written.
    result = json.loads((tmp_path / "out/colocation.json").read_text(encoding="utf-8"))["result"]
    packing = result["packings"][0]
    assert packing["all_placed"] is False
    assert [entry["model"] for entry in packing["unplaced"]] == ["qwen3-4b"]
    for share in result["models"][0]["aggregated"]["shares"]:
        reason = next(line for line in lines if line.startswith(f"  qwen3-4b aggregated at {share['share']:.3f}: "))
        assert "mean_time_to_violation_s failed: " in reason
        assert " < required " in reason
    assert "Packing: 0 GPUs (0 new), lower bound 0; 1 not placed" in lines
    unplaced = lines[lines.index("Not placed") + 2]
    assert unplaced.split()[:4] == ["qwen3-4b", "aggregated", "aggregated", "mean_time_to_violation_s"]
    assert unplaced.endswith(packing["unplaced"][0]["reason"])


def test_plan_packs_a_compared_model_both_ways_and_exits_0_only_when_both_packings_place_it(tmp_path, capsys):
    # With one measured batch the decode worker's batch is beyond the curve, so only the aggregated packing places it.
    config = _files(tmp_path / "narrow", _plan(deployment="compare", replicas=1))

    assert _run("plan", "-c", config, "--output-dir", tmp_path / "narrow/out") == 1

    lines = capsys.readouterr().out.splitlines()
    result = json.loads((tmp_path / "narrow/out/colocation.json").read_text(encoding="utf-8"))["result"]
    packings = result["packings"]
    assert [packing["compare_models_as"] for packing in packings] == ["aggregated", "disaggregated"]
    assert [packing["all_placed"] for packing in packings] == [True, False]
    assert [(entry["model"], entry["worker"]) for entry in packings[1]["unplaced"]] == [("qwen3-4b", "decode")]
    # A block that is not a failed comparison is named in the table, and its reason is the core's sentence.
    (decode,) = result["models"][0]["decode"]
    assert sum(line.endswith("blocked by batch_beyond_measured") for line in lines) == len(decode["shares"]) == 2
    for share in decode["shares"]:
        assert share["verdict"]["checks"] == []
        assert any(
            line.startswith("  qwen3-4b decode (handoff ")
            and line.endswith(f" at {share['share']:.3f}: {share['verdict']['blocking_reason']}")
            for line in lines
        )
    unplaced = lines[lines.index("Not placed") + 2]
    assert unplaced.split()[:4] == ["qwen3-4b", "disaggregated", "decode", "batch_beyond_measured"]

    # Measured up to a batch of 64, both deployments are placed and their memory is compared.
    wide = copy.deepcopy(CURVES)
    for share in wide["shares"]:
        share["batch"] = [1, 64]
        for series in ("mixed_s", "decode_gpu_s", "decode_real_s"):
            share[series] = share[series] * 2
    config = _files(tmp_path / "wide", _plan(deployment="compare", replicas=1), wide)

    assert _run("plan", "-c", config, "--output-dir", tmp_path / "wide/out") == 0

    lines = capsys.readouterr().out.splitlines()
    assert "Packing with the compared models aggregated: 1 GPU (1 new), lower bound 1; every model placed" in lines
    assert "Packing with the compared models disaggregated: 2 GPUs (2 new), lower bound 2; every model placed" in lines
    comparison = lines[lines.index("Memory of one replica, aggregated against disaggregated") + 1]
    assert comparison.startswith("  qwen3-4b: aggregated 8.63 GiB at share 0.200; disaggregated ")
    assert comparison.endswith("aggregated needs less memory")
    assert any(line.split()[:3] == ["qwen3-4b", "decode", "(handoff"] for line in lines)


def test_plan_reports_the_placement_next_to_existing_residents(tmp_path, capsys):
    config = _plan(replicas=6)
    config["existing_gpus"] = [{"name": "gpu-a", "pool": "aggregated", "residents": [ENGINE, ENGINE, ENGINE]}]

    assert _run("plan", "-c", _files(tmp_path, config), "--output-dir", tmp_path / "out") == 0

    lines = capsys.readouterr().out.splitlines()
    assert "Packing: 2 GPUs (1 new), lower bound 2; every model placed" in lines
    rows = [" ".join(line.split()) for line in lines]
    assert "aggregated gpu-a (existing) 0.000 52.84 GiB 3 residents; 2 x qwen3-4b aggregated at 0.200" in rows
    assert "aggregated 1 0.200 61.47 GiB 4 x qwen3-4b aggregated at 0.200" in rows


def test_plan_keeps_what_the_output_directory_holds_unless_overwrite_is_given(tmp_path, capsys):
    config = _files(tmp_path, _plan())
    output = tmp_path / "out"
    assert _run("plan", "-c", config, "--output-dir", output) == 0
    first = (output / "colocation.json").read_bytes()
    capsys.readouterr()

    assert _run("plan", "-c", _files(tmp_path, _plan(replicas=1)), "--output-dir", output) == 2
    assert "is not empty and holds results from a finished AISim run" in capsys.readouterr().err
    assert (output / "colocation.json").read_bytes() == first

    assert _run("plan", "-c", config, "--output-dir", output, "--overwrite") == 0
    assert len(json.loads((output / "colocation.json").read_text(encoding="utf-8"))["result"]["models"]) == 1
    capsys.readouterr()

    # --overwrite replaces colocation.json and nothing else.
    (output / "notes.txt").write_text("mine", encoding="utf-8")
    assert _run("plan", "-c", config, "--output-dir", output) == 2
    assert "contains files AISim did not write (notes.txt)" in capsys.readouterr().err
    assert _run("plan", "-c", config, "--output-dir", output, "--overwrite") == 0
    assert (output / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert len(json.loads((output / "colocation.json").read_text(encoding="utf-8"))["result"]["models"]) == 1


@pytest.mark.parametrize(
    ("config", "curves", "message"),
    [
        ({**_plan(), "pool": "shared"}, CURVES, "plan request: pool: unknown field `pool`"),
        (_plan(sla={**SLA, "rate_rps": "fast"}), CURVES, 'models[0].sla.rate_rps: invalid type: string "fast"'),
        (_plan(), {**CURVES, "schema": "aisim-share-curves/v0"}, "plan request: models[0].curves: "),
        (_plan(), {**CURVES, "shares": []}, "plan request: models[0].curves: "),
        (_plan(reliability={"p_tol": 0.9}), CURVES, "plan request: models[0].reliability: "),
        (_plan(curves="absent.yaml"), CURVES, "absent.yaml"),
    ],
)
def test_plan_exits_2_for_a_config_or_curve_file_that_is_rejected_and_writes_nothing(
    tmp_path, capsys, config, curves, message
):
    path = _files(tmp_path, config, curves)
    output = tmp_path / "out"
    # --overwrite must not clear an earlier result when the config is rejected.
    output.mkdir()
    (output / "colocation.json").write_text("earlier", encoding="utf-8")

    assert _run("plan", "-c", path, "--output-dir", output, "--overwrite") == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"aisim: error: {path}: " in captured.err
    assert message in _one_line(captured.err)
    assert (output / "colocation.json").read_text(encoding="utf-8") == "earlier"


def test_plan_exits_2_for_a_config_file_that_cannot_be_read(tmp_path, capsys):
    assert _run("plan", "-c", tmp_path / "absent.yaml", "--output-dir", tmp_path / "out") == 2

    assert "could not read configuration" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("action", ["plan", "admit", "evaluate"])
def test_a_quantity_the_core_cannot_compute_exits_1_and_prints_no_result(tmp_path, capsys, monkeypatch, action):
    def fail(request: str) -> str:
        raise RuntimeError("co-location numerical failure: the Perron vector did not converge")

    monkeypatch.setattr(_runtime, f"colocation_{action}_json", fail)
    config = {"plan": _plan(), "admit": _admit(0), "evaluate": _evaluate()}[action]
    argv = [action, "-c", _files(tmp_path, config)]

    assert _run(*argv, *(["--output-dir", tmp_path / "out"] if action == "plan" else [])) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"aisim colocate {action} failed: co-location numerical failure: the Perron vector did not converge\n"
    )
    assert not (tmp_path / "out").exists()


# --- Command: admit and evaluate --------------------------------------------------------------


def test_admit_exits_0_and_reports_the_share_that_fits_next_to_the_residents(tmp_path, capsys):
    assert _run("admit", "-c", _files(tmp_path, _admit(4))) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Admitted at share 0.200 (20.0% of the SMs), memory 8.63 GiB"
    assert lines[2] == "Residents: share 0.800 used, 0.200 free; memory 34.53 GiB used, 61.47 GiB free"
    rows = [" ".join(line.split()) for line in lines]
    assert "0.200 8.63 GiB 1.000 of 1.000 43.16 GiB of 96.00 GiB yes" in rows
    assert any(
        row.startswith("aggregated 0.150 15.0 29 ") and row.endswith("blocked by mean_time_to_violation_s")
        for row in rows
    )
    assert not list(tmp_path.glob("**/colocation.json"))


def test_admit_exits_1_and_names_the_test_that_turns_the_candidate_away(tmp_path, capsys):
    # A sixth engine of the fractional example: five engines at 0.20 leave no share.
    config = _files(tmp_path, _admit(5))

    assert _run("admit", "-c", config) == 1

    lines = capsys.readouterr().out.splitlines()
    rejection = colocation.admit(config)["rejection"]
    assert rejection["test"] == "compute"
    assert lines[0] == f"Not admitted, blocked by the compute test: {rejection['reason']}"
    assert "0.200 8.63 GiB 1.200 of 1.000 51.80 GiB of 96.00 GiB no" in [" ".join(line.split()) for line in lines]


def test_admit_prints_the_report_as_json(tmp_path, capsys):
    config = _files(tmp_path, _admit(5))

    assert _run("admit", "-c", config, "--format", "json") == 1

    out = capsys.readouterr().out
    report = json.loads(out)
    assert out == json.dumps(report, indent=2, allow_nan=False) + "\n"
    assert (report["schema"], report["command"]) == ("aisim-colocation-report/v1", "admit")
    assert report["result"]["admitted"] is False
    assert report["result"]["rejection"]["test"] == "compute"
    assert report["inputs"]["config"] == str(config)


def test_evaluate_exits_0_and_reports_every_measured_share(tmp_path, capsys):
    assert _run("evaluate", "-c", _files(tmp_path, _evaluate(sm_count=188))) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Smallest admissible share: 0.200"
    rows = [" ".join(line.split()) for line in lines]
    assert any(row.startswith("aggregated 0.200 20.0 38 1 1 0.411 4 ") and row.endswith("chosen") for row in rows)
    assert any(row.startswith("aggregated 0.150 15.0 29 1 1 0.548 3 ") for row in rows)


def test_evaluate_without_an_sm_count_has_no_sm_count_column(tmp_path, capsys):
    assert _run("evaluate", "-c", _files(tmp_path, _evaluate())) == 0

    lines = capsys.readouterr().out.splitlines()
    header = next(line for line in lines if line.startswith("worker"))
    assert header.split()[:6] == ["worker", "share", "SM", "%", "b_p", "b_d"]


def test_evaluate_exits_1_when_no_measured_share_is_admissible(tmp_path, capsys):
    config = _files(tmp_path, _evaluate(reliability=UNREACHABLE))

    assert _run("evaluate", "-c", config) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"No admissible share: {colocation.evaluate(config)['blocking_reason']}"
    assert sum(line.endswith("blocked by mean_time_to_violation_s") for line in lines) == 2

    assert _run("evaluate", "-c", config, "--format", "json") == 1
    result = json.loads(capsys.readouterr().out)["result"]
    assert result["options"] == []


def test_a_share_without_a_measurement_the_worker_reads_is_named_in_the_table(tmp_path, capsys):
    curves = copy.deepcopy(CURVES)
    del curves["shares"][0]["prefill_chunk_s"]
    config = _files(tmp_path, _evaluate(worker="prefill"), curves)

    assert _run("evaluate", "-c", config) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Smallest admissible share: 0.200"
    rows = [line.split() for line in lines]
    assert ["prefill", "0.150", "15.0", "-", "-", "-", "-", "-", "-", "blocked", "by", "missing_measurement"] in rows
    blocked = colocation.evaluate(config)["shares"][0]
    blocked = blocked["verdict"]
    assert (blocked["admissible"], blocked["blocking_check"]) == (False, "missing_measurement")
    assert lines[lines.index("Shares that are not admitted") + 1] == f"  prefill at 0.150: {blocked['blocking_reason']}"


def test_a_batch_beyond_the_measured_range_is_named_in_the_table_at_every_share(tmp_path, capsys):
    # 50 requests a second for 256 tokens each is far more than the one request the curves were measured at.
    config = _files(tmp_path, _evaluate(worker="decode", handoff_rate_rps=50))

    assert _run("evaluate", "-c", config) == 1

    lines = capsys.readouterr().out.splitlines()
    result = colocation.evaluate(config)
    assert lines[0] == f"No admissible share: {result['blocking_reason']}"
    assert result["blocking_check"] == "batch_beyond_measured"
    assert sum(line.endswith("blocked by batch_beyond_measured") for line in lines) == 2
    for share in result["shares"]:
        assert f"  decode (handoff 50 rps) at {share['share']:.3f}: {share['verdict']['blocking_reason']}" in lines


def test_a_failed_comparison_is_restated_from_the_figures_of_its_check(tmp_path, capsys):
    # A figure that is not known to be a time is printed as the number the core returned.
    config = _files(tmp_path, _evaluate(sla={**SLA, "ttft_max_s": 0.3, "itl_max_s": 0.001}))

    assert _run("evaluate", "-c", config) == 1

    lines = capsys.readouterr().out.splitlines()
    reasons = lines[lines.index("Shares that are not admitted") + 1 :][:2]
    for share, reason in zip(colocation.evaluate(config)["shares"], reasons, strict=True):
        name = share["verdict"]["blocking_check"]
        (check,) = (check for check in share["verdict"]["checks"] if check["name"] == name)
        assert (check["passed"], check["comparison"]) == (False, "at_most")
        assert reason == (
            f"  aggregated at {share['share']:.3f}: {name} failed: {check['value']:.4g} > allowed {check['limit']:.4g}"
        )


def test_a_block_whose_check_cannot_be_restated_keeps_the_sentence_of_the_core():
    request = colocation.prepared("evaluate", _evaluate(curves=CURVES))
    report = colocation.report(request, colocation.execute(request))
    blocked = report["result"]["shares"][0]["verdict"]
    (failed,) = (check for check in blocked["checks"] if not check["passed"])
    restated = "  aggregated at 0.150: mean_time_to_violation_s failed: 34.3 min < required 1 h"
    assert restated in format_summary(report).splitlines()

    # A sentence that says more than the figures of the check is not shortened: the core adds one to a refusal
    # that it reached with a capped queue ceiling.
    sentence = blocked["blocking_reason"]
    blocked["blocking_reason"] = f"{sentence}; this is a conservative refusal"
    lines = format_summary(report).splitlines()
    assert restated not in lines
    assert f"  aggregated at 0.150: {sentence}; this is a conservative refusal" in lines

    # A comparison this package does not know is not guessed at.
    blocked["blocking_reason"] = sentence
    failed["comparison"] = "another_comparison"
    assert f"  aggregated at 0.150: {sentence}" in format_summary(report).splitlines()


@pytest.mark.parametrize(
    ("action", "config", "message"),
    [
        ("admit", {**_admit(1), "resident": []}, "admit request: resident: unknown field `resident`"),
        ("admit", {**_admit(1), "residents": [{**ENGINE, "share": 0.1234}]}, "admit request: residents[0].share"),
        ("evaluate", _evaluate(worker="engine"), "evaluate request: worker: unknown variant `engine`"),
        ("evaluate", _evaluate(handoff_rate_rps=1.0), "handoff_rate_rps applies only to a decode worker"),
        # Which latency ceiling a worker reads is the core's rule; its message is passed on.
        (
            "evaluate",
            _evaluate(worker="prefill", sla={"rate_rps": 0.1, "itl_max_s": 0.1}),
            "invalid co-location input: sla.ttft_max_s is required",
        ),
        (
            "plan",
            _plan(sla={"rate_rps": 0.1, "ttft_max_s": 20}),
            'invalid co-location input: model "qwen3-4b": sla.itl_max_s is required',
        ),
        # A config of an unexpected shape reaches the core, which names the path.
        ("plan", {**_plan(), "models": "qwen3-4b"}, "plan request: models: invalid type: string"),
        ("admit", {**_admit(0), "candidate": None}, "admit request: .: missing field `candidate`"),
        # JSON cannot carry a NaN to the core: the loader names it.
        ("evaluate", _evaluate(sm_count=float("nan")), "sm_count: nan is not a finite number"),
    ],
)
def test_a_config_the_core_or_the_loader_rejects_exits_2_and_prints_nothing(tmp_path, capsys, action, config, message):
    path = _files(tmp_path, config)
    output = ["--output-dir", tmp_path / "out"] if action == "plan" else []

    assert _run(action, "-c", path, *output) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"aisim: error: {path}: " in captured.err
    assert "Traceback" not in captured.err
    assert message in _one_line(captured.err)
    assert not (tmp_path / "out").exists()


# --- Example ----------------------------------------------------------------------------------


def test_the_fractional_example_chooses_share_0_20_and_fills_one_gpu(tmp_path, capsys):
    """The fractional example: five Qwen3-4B engines share one GPU.

    The decisions its header states: share 0.20 is the smallest admitted
    share, share 0.15 fails the one-hour reliability target, and five
    engines fill the GPU. The figures are worked by hand below.
    """
    assert _run("plan", "-c", EXAMPLE, "--output-dir", tmp_path / "out") == 0

    out = capsys.readouterr().out
    assert any(line.endswith("chosen") and " 0.200 " in line for line in out.splitlines())
    assert "5 x qwen3-4b aggregated at 0.200" in out
    report = json.loads((tmp_path / "out/colocation.json").read_text(encoding="utf-8"))
    curves = report["inputs"]["curves"][0]
    assert curves["path"] == str(EXAMPLE.parent / "qwen3-4b.curves.yaml")
    assert curves["kv_bytes_per_token"] == {"value": QWEN3_4B_KV_BYTES_PER_TOKEN, "source": "curve_file"}
    assert report["request"]["gpu"] == {"hbm_bytes": 96 * GIB, "sm_count": 188}

    result = report["result"]
    sizing = result["models"][0]["aggregated"]
    rejected, admitted = sizing["shares"]
    assert sizing["options"] == [0.2]
    assert (rejected["share"], rejected["verdict"]["admissible"]) == (0.15, False)
    assert rejected["verdict"]["blocking_check"] == "mean_time_to_violation_s"
    assert (admitted["share"], admitted["verdict"]["admissible"]) == (0.2, True)
    # One request at a time: T_eff = T_p + OSL x F_d, so 0.1 x (0.269 + 256 x 0.0150) = 0.4109 at share 0.20 and
    # 0.1 x (0.415 + 256 x 0.0198) = 0.548 at 0.15.
    assert admitted["utilization"] == pytest.approx(0.4109)
    assert rejected["utilization"] == pytest.approx(0.54838)
    # A request that does not wait has TTFT = T_p: the predicted TTFT of the chosen share.
    ttft = next(check for check in admitted["verdict"]["checks"] if check["name"] == "ttft_ceiling")
    assert (ttft["value"], ttft["limit"], ttft["passed"]) == (0.269, 20.0, True)
    hour = 3600
    assert 10 * hour < admitted["queue"]["reliability"]["measure"]["mean_time_to_violation_s"] < 11 * hour
    assert hour / 2 < rejected["queue"]["reliability"]["measure"]["mean_time_to_violation_s"] < hour
    # Memory does not limit the packing: 8 GiB of overhead plus the KV cache of two requests.
    assert admitted["memory"]["total_bytes"] == 8 * GIB + 2 * QWEN3_4B_KV_BYTES_PER_TOKEN * (2048 + 256)

    (packing,) = result["packings"]
    assert (packing["all_placed"], packing["gpu_count"], packing["gpu_count_lower_bound"]) == (True, 1, 1)
    (pool,) = packing["pools"]
    (gpu,) = pool["gpus"]
    assert [(worker["model"], worker["share"]) for worker in gpu["workers"]] == [("qwen3-4b", 0.2)] * 5
    assert gpu["occupancy"]["share_per_mille_free"] == 0
    assert gpu["occupancy"]["memory_free_bytes"] == 96 * GIB - 5 * admitted["memory"]["total_bytes"]


def test_the_fractional_example_admits_no_sixth_engine(tmp_path):
    # A sixth engine would need a share of at most 1/6, and the largest such measured share is rejected.
    example = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    model = example["models"][0]
    candidate = {key: model[key] for key in ("sla", "arrivals", "reliability")}
    candidate |= {"worker": "aggregated", "curves": str(EXAMPLE.parent / model["curves"])}
    five = colocation.plan(EXAMPLE)["packings"][0]["pools"][0]["gpus"][0]["workers"]
    residents = [{"share": worker["share"], "memory_bytes": worker["memory_bytes"]} for worker in five]

    result = colocation.admit({"gpu": example["gpu"], "residents": residents, "candidate": candidate})

    assert result["admitted"] is False
    assert result["rejection"]["test"] == "compute"
    assert [candidate["share"] for candidate in result["candidates"]] == [0.2]


def test_the_whole_gpu_example_gives_the_engine_the_whole_gpu(tmp_path, capsys):
    """The whole-GPU example: no fraction of the GPU meets the SLA, so the engine takes share 1.00.

    One request at a time, T_eff = T_p + OSL x F_d: 0.110 + 256 x 0.0070 = 1.902 s at share 0.50 and
    0.060 + 256 x 0.0045 = 1.212 s at 1.00, so at R = 0.3 the utilization is 0.5706 and 0.3636, and the queue
    ceiling floor((10 - T_p) / T_eff) is 5 and 8. A one-hour window is ceil(3600 / T_eff) = 1893 and 2971 ticks.
    """
    assert _run("plan", "-c", WHOLE_GPU_EXAMPLE, "--output-dir", tmp_path / "out") == 0

    out = capsys.readouterr().out
    assert any(line.endswith("chosen") and " 1.000 " in line for line in out.splitlines())
    assert "1 x qwen3-4b aggregated at 1.000" in out
    assert "Packing: 1 GPU (1 new), lower bound 1; every model placed" in out.splitlines()
    result = json.loads((tmp_path / "out/colocation.json").read_text(encoding="utf-8"))["result"]
    sizing = result["models"][0]["aggregated"]
    half, whole = sizing["shares"]
    assert sizing["options"] == [1.0]
    assert (half["share"], half["verdict"]["admissible"]) == (0.5, False)
    assert half["verdict"]["blocking_check"] == "sla_violation_probability"
    assert (whole["share"], whole["verdict"]["admissible"]) == (1.0, True)
    assert (half["utilization"], whole["utilization"]) == (pytest.approx(0.5706), pytest.approx(0.3636))
    assert (half["queue"]["ceiling"], whole["queue"]["ceiling"]) == (5, 8)
    half_window, whole_window = (share["queue"]["reliability"]["measure"] for share in (half, whole))
    assert (half_window["window_ticks"], whole_window["window_ticks"]) == (1893, 2971)
    assert half_window["p_sla"] == pytest.approx(0.47, abs=0.01)
    assert whole_window["p_sla"] == pytest.approx(0.9999, abs=1e-4)
    ttft = next(check for check in whole["verdict"]["checks"] if check["name"] == "ttft_ceiling")
    assert (ttft["value"], ttft["limit"], ttft["passed"]) == (0.06, 10.0, True)
    (packing,) = result["packings"]
    (gpu,) = packing["pools"][0]["gpus"]
    assert [(worker["model"], worker["share"]) for worker in gpu["workers"]] == [("qwen3-4b", 1.0)]
    assert gpu["occupancy"]["share_per_mille_free"] == 0


def test_the_example_files_say_their_values_are_illustrative():
    for name in ("fractional.yaml", "qwen3-4b.curves.yaml", "whole-gpu.yaml", "qwen3-4b-whole-gpu.curves.yaml"):
        text = _one_line((EXAMPLE.parent / name).read_text(encoding="utf-8").replace("#", ""))
        assert "illustrative and are not an AISim measurement" in text
