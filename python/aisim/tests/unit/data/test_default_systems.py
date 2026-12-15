# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The default systems root is composed from the pinned dataset, never from packaged tables."""

import hashlib
import importlib.util
import json
import re
import shutil
import tomllib
from contextlib import closing
from pathlib import Path

import pytest
import yaml

from aisim_core.data import default_systems as ds
from aisim_core.data.ensure import MissingDataError
from tests.unit.data.test_ensure_op_latency import native_dataset  # noqa: F401 (fixture reuse)

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location("op_publish_fixtures", Path(__file__).with_name("test_op_publish.py"))
_fixtures = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixtures)
tree, _build = _fixtures.tree, _fixtures._build

SHA = "b" * 40


class DirTransport:
    """Serves a local publish tree as if it were the Hub repository at ``SHA``."""

    def __init__(self, root: Path):
        self.root, self.opened = root, []

    def resolve_revision(self, repo, revision):
        return SHA

    def open_file(self, repo, sha, path):
        self.opened.append(path)
        yield (self.root / path).read_bytes()


@pytest.fixture
def published(tree, tmp_path):
    out = tmp_path / "published"
    _build(tree, out)
    return out


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    for name in (ds.DATASET_ENV, ds.LOCAL_ENV, "AISIM_DATA_OFFLINE", "AISIM_DATA_MAX_BYTES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(ds, "op_latency_pin", lambda: ("o/n", SHA))
    ds.clear_default_systems_cache()
    yield
    ds.clear_default_systems_cache()


def test_pin_file_names_a_full_commit_sha():
    import json

    pin = json.loads(ds.PIN_FILE.read_text())
    assert pin["repo_id"] == "ai-dynamo/aisim-data"
    assert re.fullmatch(r"[0-9a-f]{40}", pin["revision"])


def test_composes_root_from_the_pinned_revision_and_reuses_it(published, monkeypatch):
    transport = DirTransport(published)
    first = Path(ds.default_systems_path(transport=transport))
    assert (first / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert (first / "query_versions.yaml").is_file() and (first / "perf_data_reuse_manifest.yaml").is_file()
    assert (first / "h200_sxm.yaml").is_file()  # packaged specs travel with the data
    assert transport.opened

    shutil.rmtree(first)  # only the root is gone: the downloaded dataset rebuilds it
    ds.clear_default_systems_cache()
    again = DirTransport(published)
    assert Path(ds.default_systems_path(transport=again)) == first
    assert again.opened == []  # warm cache: no network

    ds.clear_default_systems_cache()  # as in a new process
    monkeypatch.setattr(ds, "_ensure_tree", lambda *args: pytest.fail("planned and re-hashed the cached dataset"))
    assert ds.default_systems_path() == str(first)


def test_data_clear_removes_the_composed_root(published, monkeypatch, capsys):
    """After ``aisim data clear`` nothing in the cache can serve a prediction, offline or in this process."""
    import json

    from aisim.main import main

    first = Path(ds.default_systems_path(transport=DirTransport(published)))
    capsys.readouterr()

    assert main(["data", "clear", "--yes"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["removed_revisions"] == 1 and not first.exists() and not first.parent.exists()

    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(MissingDataError, match="not fully cached"):
        ds.default_systems_path()  # no ``clear_default_systems_cache()``: the command forgot the root itself

    monkeypatch.delenv("AISIM_DATA_OFFLINE")
    again = DirTransport(published)
    assert Path(ds.default_systems_path(transport=again)) == first and again.opened  # downloaded and built again


def test_a_branch_revision_is_resolved_through_the_dataset(published, monkeypatch):
    monkeypatch.setenv(ds.DATASET_ENV, "o/n@main")
    root = Path(ds.default_systems_path(transport=DirTransport(published)))
    assert root.name.startswith(f"o__n-{SHA}-")  # named by the commit, not by the branch


def test_offline_with_cold_cache_fails_instead_of_falling_back(monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    with pytest.raises(MissingDataError, match="no fallback"):
        ds.default_systems_path()


def test_local_override_needs_no_network(published, monkeypatch):
    monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    root = Path(ds.default_systems_path())
    assert (root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()


def test_local_override_that_is_not_a_dataset_fails(tmp_path, monkeypatch):
    monkeypatch.setenv(ds.LOCAL_ENV, str(tmp_path))
    with pytest.raises(MissingDataError, match="dataset-layout"):
        ds.default_systems_path()


def test_available_default_does_not_download_on_a_cold_cache(monkeypatch):
    from aisim_core.data.fetch import HfTransport

    monkeypatch.setattr(HfTransport, "__init__", lambda *_a, **_k: pytest.fail("attempted a download"))
    assert ds.available_default_systems_path() is None


@pytest.mark.parametrize("source", ["local", "cached"])
def test_available_default_preserves_operation_data(published, monkeypatch, source):
    if source == "local":
        monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    else:
        ds.default_systems_path(transport=DirTransport(published))
        ds.clear_default_systems_cache()  # cached on disk, as in a new process
    root = Path(ds.available_default_systems_path())
    assert (root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert (root / "query_versions.yaml").is_file()
    monkeypatch.setattr(ds, "_compose", lambda *_a, **_k: pytest.fail("recomposed an unchanged root"))
    assert ds.available_default_systems_path() == str(root)


def test_available_default_rejects_an_invalid_local_override(tmp_path, monkeypatch):
    monkeypatch.setenv(ds.LOCAL_ENV, str(tmp_path))
    with pytest.raises(MissingDataError, match="dataset-layout"):
        ds.available_default_systems_path()


def test_available_default_rejects_corrupt_cached_operations(published):
    from aisim_core.data.fetch import Cache

    composed = Path(ds.default_systems_path(transport=DirTransport(published)))
    shutil.rmtree(composed)
    ds.clear_default_systems_cache()
    cached = Cache().commit_root("o/n", SHA)
    (cached / "data/op-latency/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").write_bytes(b"corrupt")
    with pytest.raises(MissingDataError):
        ds.available_default_systems_path()


@pytest.mark.parametrize(
    "relative",
    ["catalog/dataset.json", "data/op-latency/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet", ds._LOOKUP_FILES[-1]],
)
@pytest.mark.parametrize("partial", [False, True])
def test_hardware_lookup_revalidates_concurrently_installed_files(published, monkeypatch, relative, partial):
    from aisim_core.data.fetch import Cache, HfTransport
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    composed = Path(ds.default_systems_path(transport=DirTransport(published)))
    shutil.rmtree(composed)
    ds.clear_default_systems_cache()
    cached = Cache().commit_root("o/n", SHA)
    (cached / relative).unlink()
    if partial:
        (cached / ds._LOOKUP_FILES[0]).unlink()
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(HfTransport, "__init__", lambda *_a, **_k: pytest.fail("attempted a download"))
    compose = ds._compose

    def install_after_miss(*args, **kwargs):
        try:
            return compose(*args, **kwargs)
        except MissingDataError:
            # Simulate the atomic install by another process between verification and lexists.
            shutil.copyfile(published / relative, cached / relative)
            raise

    monkeypatch.setattr(ds, "_compose", install_after_miss)
    paths = perf_database.hardware_systems_paths()
    assert paths[-1] == str(PACKAGED_SYSTEMS_DIR)
    if partial:
        assert paths == [str(PACKAGED_SYSTEMS_DIR)]
    else:
        assert len(paths) == 2
        assert (Path(paths[0]) / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()


@pytest.mark.parametrize("backend", ["vllm", "sglang", "trtllm"])
@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("corrupt", [False, True])
def test_naive_generator_does_not_guess_capacity_after_cache_failure(published, monkeypatch, backend, mode, corrupt):
    from aisim.generator.naive import build_naive_generator_params
    from aisim_core.data.fetch import Cache, HfTransport
    from aisim_core.sdk import perf_database, utils

    if corrupt:
        composed = Path(ds.default_systems_path(transport=DirTransport(published)))
        shutil.rmtree(composed)
        ds.clear_default_systems_cache()
        cached = Cache().commit_root("o/n", SHA)
        (cached / "data/op-latency/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").write_bytes(b"corrupt")
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(HfTransport, "__init__", lambda *_a, **_k: pytest.fail("attempted a download"))
    # Synthetic dense BF16 weights: 2 * (32000 * 5120 + 48 *
    # (4 * 5120**2 + 3 * 5120 * 13824 + 4 * 5120)) = 30,780,293,120 bytes.
    # The weights alone exceed one 24 GiB L4; the 1.5x sizing budget fits two.
    config = {
        "architecture": "SyntheticDense",
        "layers": 48,
        "hidden_size": 5120,
        "inter_size": 13824,
        "vocab": 32000,
        "num_experts": 0,
        "moe_inter_size": 0,
    }
    # TRT-LLM's sparse-attention helpers inspect architecture independently of frozen-plan sizing.
    monkeypatch.setattr(utils, "get_model_config_from_model_path", lambda *_a, **_k: config)
    options = dict(
        model_name="synthetic/dense",
        total_gpus=8,
        system_name="l4",
        backend_name=backend,
        mode=mode,
        model_config=config,
    )
    if corrupt:
        with pytest.raises(MissingDataError, match="not fully cached"):
            build_naive_generator_params(**options)
    else:
        params = build_naive_generator_params(**options)
        for role in ["agg"] if mode == "agg" else ["prefill", "decode"]:
            assert params["params"][role]["tensor_parallel_size"] == 2
        assert params["ModelConfig"]["fits_in_memory"]


@pytest.mark.parametrize(
    "relative",
    ["catalog/dataset.json", "data/op-latency/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet", ds._LOOKUP_FILES[-1]],
)
def test_available_default_rejects_dangling_cached_symlinks(published, tmp_path, relative):
    from aisim_core.data.fetch import Cache

    composed = Path(ds.default_systems_path(transport=DirTransport(published)))
    shutil.rmtree(composed)
    ds.clear_default_systems_cache()
    cached_file = Cache().commit_root("o/n", SHA) / relative
    cached_file.unlink()
    cached_file.symlink_to(tmp_path / "absent-target")
    assert cached_file.is_symlink() and not cached_file.exists()
    with pytest.raises(MissingDataError):
        ds.available_default_systems_path()


@pytest.mark.parametrize("invalid", ["later-hardware", "lookup", None])
def test_available_default_checks_every_selection_before_omitting_partial_data(tree, tmp_path, invalid):
    from aisim_core.data.fetch import Cache

    shutil.copytree(tree / "data/h200_sxm", tree / "data/b200_sxm")
    published = tmp_path / "two-hardware"
    _build(tree, published)
    composed = Path(ds.default_systems_path(transport=DirTransport(published)))
    shutil.rmtree(composed)
    ds.clear_default_systems_cache()
    cached = Cache().commit_root("o/n", SHA)
    first = cached / "data/op-latency/b200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
    first.unlink()
    if invalid is not None:
        later = (
            "data/op-latency/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
            if invalid == "later-hardware"
            else ds._LOOKUP_FILES[-1]
        )
        (cached / later).write_bytes(b"corrupt")
        with pytest.raises(MissingDataError) as error:
            ds.available_default_systems_path()
        assert first.relative_to(cached).as_posix() in error.value.__cause__.missing
        assert later in error.value.__cause__.missing
    else:
        assert ds.available_default_systems_path() is None


@pytest.fixture
def synthetic_fpm_pin(tmp_path, monkeypatch):
    from aisim_core.data.ensure import DataPin
    from aisim_core.sdk import perf_database, utils
    from tests.unit.data.test_fpm_library import RESOURCES, _write_entry_catalog, make_entry, user_config

    # Original synthetic profile and rows exercise native construction without private checkpoint metadata.
    profile = {
        "schema_version": 1,
        "model": "MiniMaxAI/MiniMax-M2.7",
        "model_revision": "a" * 40,
        "architecture": "SyntheticDecoderForCausalLM",
        "context_length": 8192,
        "num_experts": 64,
        "provenance": "Synthetic routing fixture; not silicon measurements.",
        "deployments": [
            {
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": "0.25.1",
                "tp": 4,
                "dp": 1,
                "moe_tp": 4,
                "moe_ep": 1,
                "gemm_quant_mode": "fp8_block",
                "moe_quant_mode": "fp8_block",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "fp8",
            }
        ],
    }
    root = tmp_path / "fpm"
    make_entry(root, profile, resources=RESOURCES)
    _write_entry_catalog(root)
    monkeypatch.setattr(
        utils,
        "_download_hf_json",
        lambda _model, name, **_kwargs: {"architectures": [profile["architecture"]]} if name == "config.json" else None,
    )
    pin = DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "fpm-cache")
    config = user_config(profile)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    return config, pin


def _assert_synthetic_prefill(config):
    from aisim_core.sdk import RustForwardPassPerfModel

    model = RustForwardPassPerfModel.best_available(config)
    try:
        # The independently declared synthetic prefill row is 2 ms.
        assert model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_prefill_requests": 1, "sum_prefill_tokens": 1}}]
        ) == pytest.approx(2.0)
    finally:
        model.close()


@pytest.mark.parametrize("speculation", [None, {"kind": "none"}])
@pytest.mark.parametrize("explicit_moe_defaults", [False, True])
def test_auto_without_operation_only_features_stays_offline(
    monkeypatch, synthetic_fpm_pin, speculation, explicit_moe_defaults
):
    from aisim_core.data.ensure import ensure_data

    config, pin = synthetic_fpm_pin
    config["estimation_mode"] = "auto"
    config["speculation"] = speculation
    if explicit_moe_defaults:
        config.update(moe_kernel_source=None, enable_eplb=False, wideep_num_slots=None, moe_backend="default")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: pytest.fail("attempted a download"))
    _assert_synthetic_prefill(ensure_data(config, pin).config)


@pytest.mark.parametrize("explicit_default", [False, True])
def test_online_auto_with_an_fpm_only_pin_preserves_operation_priority(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    monkeypatch,
    explicit_default,
):
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, systems, config = native_dataset
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "auto",
        "systems_paths": ["default"] if explicit_default else [],
    }
    with (
        closing(RustForwardPassPerfModel.best_available(config)) as reference,
        closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as cold,
    ):
        assert reference.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        assert cold.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        # One token is collected in the synthetic FPM library; four tokens require operation timing.
        predictions = {tokens: reference.predict_prefill_latency(1, tokens) for tokens in (1, 4)}
        assert {tokens: cold.predict_prefill_latency(1, tokens) for tokens in predictions} == predictions
        assert Path(cold.diagnostics()["provenance"]["selected_systems_root"]) != systems
    assert transport.opened
    opened = list(transport.opened)
    with closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as warm:
        assert warm.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        assert {tokens: warm.predict_prefill_latency(1, tokens) for tokens in predictions} == predictions
    assert transport.opened == opened


@pytest.mark.parametrize("explicit_default", [False, True])
def test_online_fpm_miss_with_allow_preserves_operation_fallback(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    explicit_default,
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    _, systems, config = native_dataset
    attention = systems / "data/h200_sxm/attention/vllm/1.0/context_attention_perf.parquet"
    rows = pq.read_table(attention).to_pylist()
    pq.write_table(pa.Table.from_pylist([*rows, {**rows[0], "attn_dtype": "fp8"}]), attention)
    published = tmp_path / "fp8-operations"
    _build(systems, published)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "fpm_interpolation",
        "fallback_policy": "allow",
        # The FPM library is BF16-only; operation data explicitly includes the FP8 request.
        "fmha_quant_mode": "fp8",
        "systems_paths": ["default"] if explicit_default else [],
    }
    with (
        closing(
            RustForwardPassPerfModel.best_available(
                {**payload, "estimation_mode": "op_level", "fallback_policy": "deny", "systems_paths": [str(systems)]}
            )
        ) as reference,
        closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as cold,
    ):
        assert cold.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        # The synthetic attention row contributes 7 ms; remaining operations add positive time.
        prediction = reference.predict_prefill_latency(1, 4)
        assert prediction >= 7.0
        assert cold.predict_prefill_latency(1, 4) == prediction
    assert transport.opened
    opened = list(transport.opened)
    with closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as warm:
        assert warm.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        assert warm.predict_prefill_latency(1, 4) == prediction
    assert transport.opened == opened


@pytest.mark.parametrize("source", ["local", "cached", "cold"])
def test_fpm_only_staging_keeps_available_operations_and_query_policy(
    published, monkeypatch, source, synthetic_fpm_pin
):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import perf_database

    config, pin = synthetic_fpm_pin
    if source == "local":
        monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    elif source == "cached":
        ds.default_systems_path(transport=DirTransport(published))
        ds.clear_default_systems_cache()
    if source != "cold":
        policy = Path(ds.available_default_systems_path()) / "query_versions.yaml"
        policy.write_text("schema_version: 1\ndefaults: {vllm: {current: '0.25.1'}}\n")
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    result = ensure_data(config, pin)
    staged = Path(result.config["systems_paths"][0])
    table = staged / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
    assert table.is_file() == (source != "cold")
    if source != "cold":
        assert (staged / "query_versions.yaml").read_bytes() == policy.read_bytes()
        # This FPM version is admitted by the local policy, independently of the packaged slots.
        assert perf_database.get_version_slots("h200_sxm", "vllm", [str(staged)])["current"] == "0.25.1"
    else:
        assert not (staged / "query_versions.yaml").exists()
    _assert_synthetic_prefill(result.config)


@pytest.fixture
def native_fpm_pin(native_dataset, tmp_path):  # noqa: F811
    """An FPM-only publication matching the small local Llama and its synthetic operation tables."""
    return _native_fpm_pin(native_dataset[2], tmp_path)


def _native_fpm_pin(config, tmp_path):
    """Publish an FPM-only fixture for a synthetic local model and deployment."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data import Identity, configuration_id
    from aisim_core.data.ensure import DataPin
    from tests.unit.data.test_fpm_library import MANIFEST, RESOURCES, _write_entry_catalog, make_entry

    model_config = json.loads((Path(config.model) / "config.json").read_text())
    profile = {
        "schema_version": 1,
        "model": config.model,
        "model_revision": "a" * 40,
        "architecture": model_config["architectures"][0],
        "context_length": 128,
        "num_experts": model_config.get("num_experts", 0),
        "provenance": "Synthetic routing fixture; not silicon measurements.",
        "deployments": [
            {
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": "1.0",
                "tp": config.tp,
                "dp": config.attention_dp,
                "moe_tp": config.moe_tp_size or 1,
                "moe_ep": config.moe_ep_size or 1,
                "gemm_quant_mode": "bfloat16",
                "moe_quant_mode": "bfloat16",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "bfloat16",
            }
        ],
    }
    root = tmp_path / "native-fpm"
    make_entry(
        root,
        profile,
        resources=RESOURCES,
        sidecar_extra={
            "configuration_selector": {
                "tp": config.tp,
                "pp": config.pp,
                "dp": config.attention_dp,
                "moe_tp": config.moe_tp_size or 1,
                "moe_ep": config.moe_ep_size or 1,
                "cp": config.cp_size or 1,
            }
        },
    )
    manifest = json.loads((root / MANIFEST).read_text())
    if config.backend != "vllm" or config.dcp is not None:
        # The profile helper emits vLLM without recorded DCP; v6 libraries also accept SGLang and DCP.
        # Declare the synthetic library's actual identity in both rows and sidecar, and rehash its artifacts.
        parquet = next(root.rglob("fpm_forward_perf.parquet"))
        table = pq.read_table(parquet)
        table = table.set_column(
            table.schema.get_field_index("backend"), "backend", pa.array([config.backend] * len(table))
        )
        if config.dcp is not None:
            table = table.append_column("dcp", pa.array([config.dcp] * len(table)))
        pq.write_table(table, parquet)
        metadata = parquet.with_suffix(".metadata.json")
        document = json.loads(metadata.read_text())
        document.update(backend=config.backend, parquet_sha256=hashlib.sha256(parquet.read_bytes()).hexdigest())
        if config.dcp is not None:
            document["configuration_selector"]["dcp"] = config.dcp
        metadata.write_text(json.dumps(document))
        for artifact in manifest["artifacts"]:
            if artifact["role"] in {"fpm-library", "fpm-library-metadata"}:
                data = (root / artifact["path"]).read_bytes()
                artifact.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    identity = Identity(
        hardware="h200_sxm",
        framework=config.backend,
        framework_version="1.0",
        operation_family=None,
        model=config.model,
        effective_settings={},
        unresolved_identity=None,
        parallelism={
            "aggregated": {
                "tp": config.tp,
                "moe_tp": config.moe_tp_size or 1,
                **({"dcp": config.dcp} if config.dcp is not None else {}),
            }
        },
        parallelism_complete=True,
        precision={"kv_cache": "bfloat16", "weights": "bfloat16"},
    )
    manifest.update(
        identity=identity.model_dump(), configuration_id=configuration_id("fpm", "execution-profile", identity)
    )
    (root / MANIFEST).write_text(json.dumps(manifest))
    _write_entry_catalog(root)
    return DataPin(local_root=root, categories=("fpm",), cache_dir=tmp_path / "fpm-cache")


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize(
    "request_settings",
    [
        {"estimation_mode": "op_level"},
        {"forward_model": "op_level"},
        {"estimation_mode": "auto", "speculation": {"kind": "ngram", "params": {"num_speculative_tokens": 2}}},
        {
            "estimation_mode": "fpm_interpolation",
            "fallback_policy": "allow",
            "speculation": {"kind": "ngram", "params": {"num_speculative_tokens": 2}},
        },
        {"estimation_mode": "auto", "nextn": 2},
    ],
)
@pytest.mark.parametrize("root_source", ["implicit", "request", "sdk"])
def test_operation_timing_fetches_operations_with_an_fpm_only_pin(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    monkeypatch,
    offline,
    request_settings,
    root_source,
):
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, systems, config = native_dataset
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    payload = config.to_dict(resolve_systems_paths=False)
    payload.pop("systems_paths")
    payload.pop("estimation_mode")
    payload["fallback_policy"] = "deny"
    payload.update(request_settings)
    if root_source == "request":
        payload["systems_paths"] = [str(systems)]
    elif root_source == "sdk":
        perf_database.set_systems_paths([str(systems)])
    if offline:
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    # A request root overlays the implicit default; only a configured SDK root replaces that fallback.
    if offline and root_source != "sdk":
        with pytest.raises(MissingDataError, match="not fully cached"):
            RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)
        assert transport.opened == []
        return
    reference_payload = {k: v for k, v in payload.items() if k != "forward_model"}
    with (
        closing(
            RustForwardPassPerfModel.best_available(
                {**reference_payload, "estimation_mode": "op_level", "systems_paths": [str(systems)]}
            )
        ) as reference,
        closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as model,
    ):
        provenance = model.diagnostics()["provenance"]
        staged = Path(provenance["selected_systems_root"])
        assert provenance["selected_estimation_mode"] == "op_level"
        assert (staged / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
        # The synthetic layer has a declared 7 ms attention row, plus positive GEMM and other costs.
        cold_prediction = model.predict_prefill_latency(1, 4)
        assert cold_prediction >= 7.0
        assert cold_prediction == reference.predict_prefill_latency(1, 4)
    assert bool(transport.opened) == (root_source != "sdk")
    opened = list(transport.opened)
    with closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as warm:
        assert warm.predict_prefill_latency(1, 4) == cold_prediction
    assert transport.opened == opened


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("mode", ["auto", "fpm_interpolation"])
def test_sglang_dcp_fetches_operations_with_an_fpm_only_pin(
    native_dataset,  # noqa: F811
    tmp_path,
    monkeypatch,
    offline,
    mode,
):
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    _, systems, config = native_dataset
    model_config = Path(config.model) / "config.json"
    model_config.write_text(
        json.dumps(
            {
                **json.loads(model_config.read_text()),
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_experts": 4,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 16,
                "first_k_dense_replace": 0,
                "kv_lora_rank": 512,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
            }
        )
    )
    shutil.rmtree(systems / "data")
    gemm = systems / "data/h200_sxm/gemm/sglang/1.0"
    mla = systems / "data/h200_sxm/mla/sglang/1.0"
    moe = systems / "data/h200_sxm/moe/sglang/1.0"
    for directory in (gemm, mla, moe):
        directory.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"gemm_dtype": "bfloat16", "m": 4, "n": n, "k": k, "latency": 1.0}
                for n in (4, 8, 16, 192, 256, 2112)
                for k in (8, 16, 128, 512, 1536)
            ]
        ),
        gemm / "gemm_perf.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "mla_dtype": "bfloat16",
                    "kv_cache_dtype": "bfloat16",
                    "num_heads": 64,
                    "batch_size": 1,
                    "isl": 4,
                    "step": 1,
                    "tp_size": 2,
                    "latency": 7.0,
                }
            ]
        ),
        mla / "context_mla_perf.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "moe_dtype": "bfloat16",
                    "num_tokens": 4,
                    "hidden_size": 8,
                    "inter_size": 16,
                    "topk": 2,
                    "num_experts": 4,
                    "moe_tp_size": 2,
                    "moe_ep_size": 1,
                    "distribution": "uniform",
                    "latency": 5.0,
                }
            ]
        ),
        moe / "moe_perf.parquet",
    )
    nccl_version = yaml.safe_load((systems / "h200_sxm.yaml").read_text())["misc"]["nccl_version"]
    comm = systems / f"data/h200_sxm/comm/nccl/{nccl_version}"
    comm.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "nccl_dtype": "half",
                    "op_name": operation,
                    "num_gpus": 2,
                    "message_size": size,
                    "latency": 0.01,
                }
                for operation in ("all_reduce", "all_gather", "reduce_scatter")
                for size in (1, 1000000)
            ]
        ),
        comm / "nccl_perf.parquet",
    )
    custom = systems / "data/h200_sxm/comm/sglang/1.0"
    custom.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist([{"num_gpus": 2, "message_size": size, "latency": 0.01} for size in (1, 1000000)]),
        custom / "custom_allreduce_perf.parquet",
    )
    (systems / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {sglang: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    published = tmp_path / "dcp-published"
    _build(systems, published)
    config = replace(config, backend="sglang", tp=2, dcp=2, moe_tp_size=2, moe_ep_size=1, moe_quant_mode="bfloat16")
    pin = _native_fpm_pin(config, tmp_path)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1" if offline else "0")
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": mode,
        "fallback_policy": "deny" if mode == "auto" else "allow",
        "systems_paths": [],
    }
    if offline:
        with pytest.raises(MissingDataError, match="not fully cached"):
            RustForwardPassPerfModel.best_available(payload, dataset=pin)
        assert transport.opened == []
        return
    with (
        closing(RustForwardPassPerfModel.best_available(config)) as reference,
        closing(RustForwardPassPerfModel.best_available(payload, dataset=pin)) as model,
    ):
        provenance = model.diagnostics()["provenance"]
        assert provenance["selected_estimation_mode"] == "op_level"
        staged = Path(provenance["selected_systems_root"])
        assert (staged / "data/h200_sxm/gemm/sglang/1.0/gemm_perf.parquet").is_file()
        prediction = model.predict_prefill_latency(1, 4)
        # The declared synthetic attention and MoE rows alone contribute 7 + 5 ms.
        assert prediction >= 12.0
        assert prediction == reference.predict_prefill_latency(1, 4)
    assert transport.opened
    opened = list(transport.opened)
    with closing(RustForwardPassPerfModel.best_available(payload, dataset=pin)) as warm:
        assert warm.predict_prefill_latency(1, 4) == prediction
    assert transport.opened == opened


@pytest.fixture
def native_moe_dataset(native_dataset, tmp_path):  # noqa: F811
    """Small SGLang MoE operation dataset with one declared 5 ms MoE row."""
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.parquet as pq

    _, systems, config = native_dataset
    model_config = Path(config.model) / "config.json"
    model_config.write_text(
        json.dumps(
            {
                **json.loads(model_config.read_text()),
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 16,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [],
            }
        )
    )
    for family in ("gemm", "attention"):
        directory = systems / f"data/h200_sxm/{family}"
        (directory / "vllm").rename(directory / "sglang")
    moe = systems / "data/h200_sxm/moe/sglang/1.0"
    moe.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "moe_dtype": "bfloat16",
                    "num_tokens": 4,
                    "hidden_size": 8,
                    "inter_size": 16,
                    "topk": 2,
                    "num_experts": 4,
                    "moe_tp_size": 1,
                    "moe_ep_size": 1,
                    "distribution": "uniform",
                    "latency": 5.0,
                }
            ]
        ),
        moe / "moe_perf.parquet",
    )
    (systems / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {sglang: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    published = tmp_path / "moe-published"
    _build(systems, published)
    config = replace(config, backend="sglang", moe_quant_mode="bfloat16")
    return published, systems, config


@pytest.mark.parametrize(
    "control",
    [
        {"moe_kernel_source": "sglang_flashinfer_trtllm_moe"},
        {"enable_eplb": True},
        {"wideep_num_slots": 4},
        {"moe_backend": "megamoe"},
    ],
)
def test_auto_moe_controls_fetch_operations_with_an_fpm_only_pin(native_moe_dataset, tmp_path, monkeypatch, control):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    _, systems, config = native_moe_dataset
    moe = systems / "data/h200_sxm/moe/sglang/1.0/moe_perf.parquet"
    rows = pq.read_table(moe).to_pylist()
    rows[0]["kernel_source"] = "sglang_flashinfer_trtllm_moe"
    pq.write_table(pa.Table.from_pylist(rows), moe)
    published = tmp_path / "moe-controls-published"
    _build(systems, published)
    pin = _native_fpm_pin(config, tmp_path)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "auto",
        "systems_paths": [],
        **control,
    }
    # All cases pass the native configuration validator; no invalid control is used to force a fetch.
    RustForwardPassPerfModel.normalize_config({**payload, "systems_paths": [str(systems)]})
    if "moe_kernel_source" in control:
        with (
            closing(
                RustForwardPassPerfModel.best_available(
                    {**payload, "estimation_mode": "op_level", "systems_paths": [str(systems)]}
                )
            ) as reference,
            closing(RustForwardPassPerfModel.best_available(payload, dataset=pin)) as model,
        ):
            assert model.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
            prediction = model.predict_prefill_latency(1, 4)
            # The synthetic attention and MoE rows contribute 7 + 5 ms before other positive costs.
            assert prediction >= 12.0
            assert prediction == reference.predict_prefill_latency(1, 4)
        opened = list(transport.opened)
        with closing(RustForwardPassPerfModel.best_available(payload, dataset=pin)) as warm:
            assert warm.predict_prefill_latency(1, 4) == prediction
        assert transport.opened == opened

    result = ensure_data(payload, pin)
    assert transport.opened
    staged = Path(result.config["systems_paths"][0])
    assert (staged / moe.relative_to(systems)).is_file()
    assert (staged / "query_versions.yaml").read_bytes() == (systems / "query_versions.yaml").read_bytes()
    assert all(result.config[name] == value for name, value in control.items())


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("mode", ["auto", "op_level"])
@pytest.mark.parametrize("role", ["a", "f"])
def test_afd_operation_timing_with_an_fpm_only_pin(
    native_moe_dataset,
    tmp_path,
    monkeypatch,
    offline,
    mode,
    role,
):
    from dataclasses import replace

    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, _, config = native_moe_dataset
    config = replace(config, afd_pool_role=role)
    pin = _native_fpm_pin(config, tmp_path)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1" if offline else "0")
    payload = {**config.to_dict(resolve_systems_paths=False), "estimation_mode": mode, "systems_paths": []}
    if offline:
        with pytest.raises(MissingDataError, match="not fully cached"):
            RustForwardPassPerfModel.best_available(payload, dataset=pin)
        assert transport.opened == []
        return
    with (
        closing(RustForwardPassPerfModel.best_available(config)) as reference,
        closing(RustForwardPassPerfModel.best_available(payload, dataset=pin)) as model,
    ):
        assert model.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        prediction = model.predict_prefill_latency(1, 4)
        assert prediction == reference.predict_prefill_latency(1, 4)
        if role == "f":
            # The F-pool is exactly one routed MoE layer at the declared 5 ms row; no communication at EP1.
            assert prediction == pytest.approx(5.0)
        else:
            assert prediction >= 7.0  # The synthetic attention row alone is 7 ms.
    assert transport.opened
    opened = list(transport.opened)
    with closing(RustForwardPassPerfModel.best_available(payload, dataset=pin)) as warm:
        assert warm.predict_prefill_latency(1, 4) == prediction
    assert transport.opened == opened


@pytest.mark.parametrize("environment_default", [False, True])
@pytest.mark.parametrize("pin_source", ["programmatic", "environment"])
@pytest.mark.parametrize("transfer_policy", [None, "xshape"])
def test_fpm_resource_selector_preflight_is_offline(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    monkeypatch,
    capsys,
    environment_default,
    pin_source,
    transfer_policy,
):
    from aisim.main import main
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    _, _, config = native_dataset
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    if environment_default:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default")
    else:
        monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    payload = config.to_dict(resolve_systems_paths=False)
    payload.pop("systems_paths")
    payload["estimation_mode"] = "fpm_interpolation"
    payload["estimator_config"] = {"fpm_interpolation": {"method": "auto"}}
    if transfer_policy is not None:
        payload["transfer_policy"] = transfer_policy
    assert not payload.get("fpm_profile")  # The sidecar must resolve resources by selector, without an inline profile.
    if pin_source == "programmatic":
        result = ensure_data(payload, native_fpm_pin)
        assert (Path(result.config["systems_paths"][0]) / "h200_sxm.yaml").is_file()
        with closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as model:
            assert model.readiness_report()["ready"]
    else:
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(native_fpm_pin.local_root))
        monkeypatch.setenv("AISIM_DATA_CATEGORIES", "fpm")
        assert main(["perf-model", "check", json.dumps(payload), "--format", "json"]) == 0
        assert json.loads(capsys.readouterr().out)["ok"]


@pytest.mark.parametrize("transfer_policy", [None, "xshape"])
def test_fpm_loader_selector_accepts_sdk_wire_inputs(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    transfer_policy,
):
    from aisim_core.data.loaders import FpmLoader
    from aisim_core.sdk import perf_database
    from tests.unit.data.test_fpm_library import MANIFEST

    published, _, config = native_dataset
    ds.default_systems_path(transport=DirTransport(published))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: pytest.fail("attempted a download"))
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "fpm_interpolation",
        "systems_paths": ["default"],
        "transfer_policy": transfer_policy,
    }
    with closing(
        FpmLoader().load(
            native_fpm_pin.local_root, MANIFEST, output_dir=tmp_path / "loaded", config=payload, require_resources=True
        )
    ) as loaded:
        assert loaded.resources.source == "metadata"
        assert (loaded.systems_root / "h200_sxm.yaml").is_file()


@pytest.mark.parametrize("source", ["cold", "cached"])
@pytest.mark.parametrize("root_order", ["default", "default-custom", "custom-default"])
def test_fpm_staging_explicit_default_stays_offline(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    source,
    root_order,
):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, systems, config = native_dataset
    if source == "cached":
        ds.default_systems_path(transport=DirTransport(published))
        ds.clear_default_systems_cache()
    custom = tmp_path / "custom-hardware"
    custom.mkdir()
    definition = yaml.safe_load((systems / "h200_sxm.yaml").read_text())
    definition["gpu"]["mem_capacity"] -= 1024**3
    (custom / "h200_sxm.yaml").write_text(yaml.safe_dump(definition))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: pytest.fail("attempted a download"))
    roots = {
        "default": ["default"],
        "default-custom": ["default", str(custom)],
        "custom-default": [str(custom), "default"],
    }[root_order]
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "fpm_interpolation",
        "estimator_config": {"fpm_interpolation": {"method": "auto"}},
        "systems_paths": roots,
    }
    result = ensure_data(payload, native_fpm_pin)
    staged = Path(result.config["systems_paths"][0])
    custom_wins = root_order == "custom-default" or (root_order == "default-custom" and source == "cold")
    expected = custom if custom_wins else systems
    assert yaml.safe_load((staged / "h200_sxm.yaml").read_text()) == yaml.safe_load(
        (expected / "h200_sxm.yaml").read_text()
    )
    assert (staged / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file() == (source == "cached")
    with closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as model:
        assert model.readiness_report()["ready"]
        # make_entry declares a synthetic prefill row of 2 ms at one request and one token.
        assert model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_prefill_requests": 1, "sum_prefill_tokens": 1}}]
        ) == pytest.approx(2.0)


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("default_first", [False, True])
def test_fpm_staging_resolves_selected_dataset_in_request_order(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    offline,
    default_first,
):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import perf_database

    published, systems, config = native_dataset
    custom = tmp_path / "custom-hardware"
    custom.mkdir()
    definition = yaml.safe_load((systems / "h200_sxm.yaml").read_text())
    definition["gpu"]["mem_capacity"] -= 1024**3
    (custom / "h200_sxm.yaml").write_text(yaml.safe_dump(definition))
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv(ds.DATASET_ENV, f"selected/operations@{SHA}")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1" if offline else "0")
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "fpm_interpolation",
        "estimator_config": {"fpm_interpolation": {"method": "auto"}},
        "systems_paths": ["default", str(custom)] if default_first else [str(custom), "default"],
    }
    if offline:
        with pytest.raises(MissingDataError, match="not fully cached"):
            ensure_data(payload, native_fpm_pin)
        assert transport.opened == []
        return
    expected = systems if default_first else custom
    staged = Path(ensure_data(payload, native_fpm_pin).config["systems_paths"][0])
    assert yaml.safe_load((staged / "h200_sxm.yaml").read_text()) == yaml.safe_load(
        (expected / "h200_sxm.yaml").read_text()
    )
    assert transport.opened
    opened = list(transport.opened)
    assert ensure_data(payload, native_fpm_pin).config["systems_paths"][0] == str(staged)
    assert transport.opened == opened


@pytest.mark.parametrize("normalize", [False, True])
def test_cold_fpm_config_can_later_request_operation_timing(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    monkeypatch,
    normalize,
):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, _, config = native_dataset
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    staged = ensure_data(
        {
            **config.to_dict(resolve_systems_paths=False),
            "estimation_mode": "fpm_interpolation",
            "systems_paths": ["default"],
        },
        native_fpm_pin,
    )
    saved = RustForwardPassPerfModel.normalize_config(staged.config) if normalize else staged.config
    saved = json.loads(json.dumps(saved))
    assert saved["systems_paths"][-1] == "default"
    with closing(RustForwardPassPerfModel.best_available(saved)) as model:
        assert model.readiness_report()["ready"]
    assert transport.opened == []
    # A new operation request must still resolve the retained token, even without another FPM pin.
    with closing(RustForwardPassPerfModel.best_available({**saved, "estimation_mode": "op_level"})) as model:
        assert model.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        assert model.predict_prefill_latency(1, 4) >= 7.0  # The declared attention row alone is 7 ms.
    assert transport.opened


@pytest.mark.parametrize("typed", [False, True])
def test_packed_fpm_snapshot_keeps_owned_roots_for_capacity(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    typed,
):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, perf_database
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    _, _, config = native_dataset
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: pytest.fail("attempted a download"))
    staged = ensure_data(
        {
            **config.to_dict(resolve_systems_paths=False),
            "estimation_mode": "fpm_interpolation",
            "systems_paths": ["default"],
        },
        native_fpm_pin,
    )
    with closing(RustForwardPassPerfModel.best_available(staged.config)) as model:
        model.save_state_snapshot(tmp_path / "packed", include_perf_db=True)
    shutil.move(tmp_path / "packed", tmp_path / "relocated")
    saved = _snapshot_config(tmp_path / "relocated")

    def capacity(request):
        return materialize_aic_num_gpu_blocks(
            {"timing_model": {"type": "external", "provider": "aic", "config": request}}
        )

    expected = capacity(saved)["num_gpu_blocks"]
    assert expected > 0
    request = {**saved, "systems_paths": staged.config["systems_paths"]}
    assert request["systems_paths"][-1] == "default"
    shutil.rmtree(request["systems_paths"][0])
    normalized = RustForwardPassPerfModel.normalize_config(ForwardPassPerfModelConfig(**request) if typed else request)
    packed_root = str(tmp_path / "relocated" / "perf_db" / "systems")
    assert normalized["systems_paths"] == [packed_root]
    with closing(RustForwardPassPerfModel.best_available(request)) as restored:
        assert restored.diagnostics()["provenance"]["config"]["systems_paths"] == [packed_root]
        # The packed synthetic library still provides its declared 2 ms prefill row.
        assert restored.predict_prefill_latency(1, 1) == pytest.approx(2.0)
    lowered = capacity(request)
    assert lowered["timing_model"]["config"]["systems_paths"] == [packed_root]
    assert lowered["num_gpu_blocks"] == expected


@pytest.mark.parametrize("invalid_root", ["missing", "file", "empty", "default-missing"])
def test_direct_fpm_loader_validates_local_roots_before_replacement(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    invalid_root,
):
    from aisim_core.data.loaders import FpmLoader
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database
    from tests.unit.data.test_fpm_library import MANIFEST

    _, systems, config = native_dataset
    monkeypatch.setattr(perf_database, "get_systems_paths", lambda: [])
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: pytest.fail("attempted a download"))
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "fpm_interpolation",
        "systems_paths": [str(systems)],
    }
    loader = FpmLoader()
    destination = tmp_path / "staged"
    first = loader.load(native_fpm_pin.local_root, MANIFEST, output_dir=destination, config=payload)
    definition = first.systems_root / "h200_sxm.yaml"
    before = definition.read_bytes()
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / definition.name).write_bytes(before + b"\n# replacement hardware\n")
    invalid = tmp_path / invalid_root
    if invalid_root == "file":
        invalid.touch()
    with pytest.raises(ValueError, match="systems.*(directory|nonempty)"):
        loader.load(
            native_fpm_pin.local_root,
            MANIFEST,
            output_dir=destination,
            config={
                **payload,
                "systems_paths": [
                    str(overlay),
                    *(["default"] if invalid_root == "default-missing" else []),
                    "" if invalid_root == "empty" else str(invalid),
                ],
            },
        )
    assert definition.read_bytes() == before
    with closing(RustForwardPassPerfModel.best_available(first.config)) as model:
        assert model.readiness_report()["ready"]


@pytest.mark.parametrize("default_first", [False, True])
@pytest.mark.parametrize("initial_cache", ["cold", "warm"])
def test_fpm_restaging_resolves_default_again_after_revision_switch(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    default_first,
    initial_cache,
):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, systems, config = native_dataset
    custom = tmp_path / "custom-hardware"
    custom.mkdir()
    shutil.copyfile(systems / "h200_sxm.yaml", custom / "h200_sxm.yaml")
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: pytest.fail("attempted a download"))
    if initial_cache == "warm":
        monkeypatch.setenv(ds.DATASET_ENV, f"selected/operations@{SHA}")
        ds.default_systems_path(transport=DirTransport(published))
    payload = {
        **config.to_dict(resolve_systems_paths=False),
        "estimation_mode": "fpm_interpolation",
        "systems_paths": ["default", str(custom)] if default_first else [str(custom), "default"],
    }
    first = ensure_data(payload, native_fpm_pin)
    # The returned Python configuration is reusable after JSON serialization, including an omitted cold default.
    reusable = json.loads(json.dumps(first.config))
    with closing(RustForwardPassPerfModel.best_available(reusable)) as model:
        assert model.readiness_report()["ready"]
    # Revision B has a distinguishable, still-valid policy; both new and reused requests must select it.
    (systems / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: "0.9"}}\noverrides: {}\n'
    )
    revised = tmp_path / "revised-operations"
    _build(systems, revised)
    monkeypatch.setenv(ds.DATASET_ENV, f"selected/operations@{'c' * 40}")
    ds.clear_default_systems_cache()
    ds.default_systems_path(transport=DirTransport(revised))
    restaged = ensure_data(reusable, native_fpm_pin)
    fresh = ensure_data(payload, native_fpm_pin)
    assert restaged.config["systems_paths"] == fresh.config["systems_paths"]
    second = Path(restaged.config["systems_paths"][0])
    assert second != Path(first.config["systems_paths"][0])
    assert (second / "query_versions.yaml").read_bytes() == (systems / "query_versions.yaml").read_bytes()
    assert reusable["systems_paths"][1:] == payload["systems_paths"]
    with closing(RustForwardPassPerfModel.best_available(restaged.config)) as model:
        # make_entry declares the FPM prefill row as 2 ms for one request and one token.
        assert model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_prefill_requests": 1, "sum_prefill_tokens": 1}}]
        ) == pytest.approx(2.0)


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("fallback_source", ["sdk", "environment-default", "implicit-default"])
@pytest.mark.parametrize("request_tables", [False, True])
def test_fpm_staging_keeps_sdk_fallback_after_request_roots(
    native_dataset,  # noqa: F811
    native_fpm_pin,
    tmp_path,
    monkeypatch,
    request_tables,
    fallback_source,
    offline,
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, systems, config = native_dataset
    request_root = tmp_path / "request-hardware"
    request_root.mkdir()
    definition = yaml.safe_load((systems / "h200_sxm.yaml").read_text())
    definition["gpu"]["mem_capacity"] -= 1024**3
    (request_root / "h200_sxm.yaml").write_text(yaml.safe_dump(definition))
    gemm = Path("data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet")
    attention = Path("data/h200_sxm/attention/vllm/1.0/context_attention_perf.parquet")
    if request_tables:
        (request_root / gemm).parent.mkdir(parents=True)
        rows = pq.read_table(systems / gemm).to_pylist()
        for row in rows:
            row["latency"] = 2.0  # Deliberately distinguish the request's table from the SDK's 1 ms rows.
        pq.write_table(pa.Table.from_pylist(rows), request_root / gemm)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    if fallback_source == "sdk":
        perf_database.set_systems_paths([str(systems)])
    elif fallback_source == "environment-default":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1" if offline else "0")
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    payload = {**config.to_dict(resolve_systems_paths=False), "systems_paths": [str(request_root)]}
    if fallback_source != "sdk" and offline:
        with pytest.raises(MissingDataError, match="not fully cached"):
            ensure_data(payload, native_fpm_pin)
        assert transport.opened == []
        return
    staged = Path(ensure_data(payload, native_fpm_pin).config["systems_paths"][0])
    assert bool(transport.opened) == (fallback_source != "sdk")
    assert yaml.safe_load((staged / "h200_sxm.yaml").read_text()) == definition
    # Publishing changes Parquet encoding; compare links against the actual selected source bytes.
    fallback_root = systems if fallback_source == "sdk" else Path(ds.default_systems_path())
    assert (staged / gemm).read_bytes() == ((request_root if request_tables else fallback_root) / gemm).read_bytes()
    assert (staged / attention).read_bytes() == (fallback_root / attention).read_bytes()
    assert (staged / "query_versions.yaml").read_bytes() == (systems / "query_versions.yaml").read_bytes()
    # Native construction tries complete roots in order; staging instead overlays individual tables. Build the
    # expected first-root-wins input independently so the reference cannot discard the request's GEMM override.
    reference_root = tmp_path / "reference-systems"
    shutil.copytree(systems, reference_root)
    if request_tables:
        shutil.copyfile(request_root / gemm, reference_root / gemm)
    with (
        closing(
            RustForwardPassPerfModel.best_available({**payload, "systems_paths": [str(reference_root)]})
        ) as reference,
        closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as model,
    ):
        assert model.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        prediction = model.predict_prefill_latency(1, 4)
        assert prediction >= 7.0  # The independent synthetic attention row is 7 ms.
        assert prediction == reference.predict_prefill_latency(1, 4)
    opened = list(transport.opened)
    with closing(RustForwardPassPerfModel.best_available(payload, dataset=native_fpm_pin)) as warm:
        assert warm.predict_prefill_latency(1, 4) == prediction
        assert Path(warm.diagnostics()["provenance"]["selected_systems_root"]) == staged
    assert transport.opened == opened


@pytest.mark.parametrize("default_first", [False, True])
def test_normalization_with_a_saved_pin_preserves_explicit_root_order(
    native_dataset,  # noqa: F811
    tmp_path,
    monkeypatch,
    default_first,
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.main import main
    from aisim_core.sdk import RustForwardPassPerfModel, perf_database

    published, systems, config = native_dataset
    custom = tmp_path / "custom"
    shutil.copytree(systems, custom)
    # Make the competing root observably different: only its declared latency cells change, by 10x.
    for path in (custom / "data").rglob("*.parquet"):
        table = pq.read_table(path)
        table = table.set_column(
            table.schema.get_field_index("latency"), "latency", pa.array([v * 10 for v in table["latency"].to_pylist()])
        )
        pq.write_table(table, path)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: DirTransport(published))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    # A saved source makes normalize_config defer unset defaults, while named roots must retain their priority.
    assert main(["init", "--on-demand", "--repo", "other/source", "--revision", "c" * 40]) == 0
    payload = config.to_dict(resolve_systems_paths=False)
    payload["systems_paths"] = ["default", str(custom)] if default_first else [str(custom), "default"]
    normalized = RustForwardPassPerfModel.normalize_config(payload)
    default = ds.default_systems_path()
    assert normalized["systems_paths"] == ([default, str(custom)] if default_first else [str(custom), default])
    # Check serialized normalization through the real native consumer, not just the helper's path list.
    with (
        closing(RustForwardPassPerfModel.best_available(payload)) as raw,
        closing(RustForwardPassPerfModel.best_available(json.loads(json.dumps(normalized)))) as rebuilt,
    ):
        assert rebuilt.predict_prefill_latency(1, 4) == raw.predict_prefill_latency(1, 4)
        assert Path(rebuilt.diagnostics()["provenance"]["selected_systems_root"]) == (
            Path(default) if default_first else custom
        )


def test_explicit_systems_paths_skip_the_dataset(tmp_path):
    from aisim_core.sdk import perf_database as pdb

    explicit = tmp_path / "mine"
    explicit.mkdir()
    assert pdb._normalize_systems_paths([str(explicit)]) == [str(explicit)]  # nothing fetched, no pin read


@pytest.mark.parametrize("source", ["sdk", "environment", "config"])
@pytest.mark.parametrize("has_target", [False, True])
def test_fpm_staging_does_not_invent_missing_operation_policies(
    tmp_path, monkeypatch, synthetic_fpm_pin, source, has_target
):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.data.fpm_library import ROOT_POLICY_FILES
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    config, pin = synthetic_fpm_pin
    active = tmp_path / "explicit-systems"
    active.mkdir()
    system = "h200_sxm" if has_target else "b200_sxm"
    shutil.copyfile(PACKAGED_SYSTEMS_DIR / f"{system}.yaml", active / f"{system}.yaml")
    if source == "sdk":
        perf_database.set_systems_paths([str(active)])
    elif source == "environment":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(active))
    else:
        config["systems_paths"] = [str(active)]
    result = ensure_data(config, pin)
    staged = Path(result.config["systems_paths"][0])
    assert (staged / "h200_sxm.yaml").is_file()
    assert not any((staged / name).exists() for name in ROOT_POLICY_FILES)
    # Deliberately absent query policy admits this explicit 0.25.1 library, as on the release base.
    _assert_synthetic_prefill(result.config)


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("default_token", [False, True])
def test_fpm_staging_honors_an_explicit_operation_revision(
    tree, tmp_path, monkeypatch, synthetic_fpm_pin, offline, default_token
):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.sdk import perf_database

    config, pin = synthetic_fpm_pin
    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '0.25.1', previous: null}}\noverrides: {}\n"
    )
    published = tmp_path / "explicit-revision"
    _build(tree, published)
    transport = DirTransport(published)
    monkeypatch.setenv(ds.DATASET_ENV, f"selected/operations@{SHA}")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    if default_token:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default")
    if offline:
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
        with pytest.raises(MissingDataError, match="not fully cached"):
            ensure_data(config, pin)
        assert transport.opened == []
        return
    result = ensure_data(config, pin)
    staged = Path(result.config["systems_paths"][0])
    assert transport.opened
    assert (staged / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert perf_database.get_version_slots("h200_sxm", "vllm", [str(staged)])["current"] == "0.25.1"
    _assert_synthetic_prefill(result.config)
    # Repeated resolution must reuse the prepared root without another transfer.
    opened = list(transport.opened)
    assert ensure_data(config, pin).config["systems_paths"] == result.config["systems_paths"]
    assert transport.opened == opened


@pytest.mark.parametrize("source", ["cold", "cached", "local", "invalid-local", "corrupt"])
def test_default_environment_hardware_lookup_is_offline(published, tmp_path, monkeypatch, synthetic_fpm_pin, source):
    from aisim_core.data.ensure import ensure_data
    from aisim_core.data.fetch import Cache, HfTransport
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    config, pin = synthetic_fpm_pin
    if source in {"cached", "corrupt"}:
        composed = Path(ds.default_systems_path(transport=DirTransport(published)))
        if source == "corrupt":
            shutil.rmtree(composed)
            cached = Cache().commit_root("o/n", SHA)
            (cached / "data/op-latency/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").write_bytes(b"corrupt")
        ds.clear_default_systems_cache()
    elif source in {"local", "invalid-local"}:
        monkeypatch.setenv(ds.LOCAL_ENV, str(published if source == "local" else tmp_path / "missing"))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default")
    monkeypatch.setattr(HfTransport, "__init__", lambda *_a, **_k: pytest.fail("attempted a download"))
    if source in {"invalid-local", "corrupt"}:
        with pytest.raises(MissingDataError):
            perf_database.hardware_systems_paths()
        with pytest.raises(MissingDataError):
            ensure_data(config, pin)
    else:
        paths = perf_database.hardware_systems_paths()
        assert paths[-1] == str(PACKAGED_SYSTEMS_DIR)
        if source == "cold":
            assert paths == [str(PACKAGED_SYSTEMS_DIR)]
        else:
            assert (Path(paths[0]) / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
        result = ensure_data(config, pin)
        staged = Path(result.config["systems_paths"][0])
        assert (staged / "h200_sxm.yaml").is_file()
        assert (staged / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file() == (source != "cold")


@pytest.mark.parametrize("source", ["local", "remote", "cached"])
@pytest.mark.parametrize("environment_default", [False, True])
def test_selected_dataset_hardware_reaches_collector_and_generator(published, monkeypatch, source, environment_default):
    from types import SimpleNamespace

    from collector.fpm_forward.memory_admission import _estimate_dtype
    from collector.fpm_forward.types import ParallelTopology

    from aisim.generator import naive
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.fpm_profile import load_fpm_profile
    from aisim_core.sdk import perf_database
    from tests.unit.collector.test_fpm_profile_collection import _pure_tp_collection_profile

    # Add a manifest-declared hardware override to the synthetic dataset and rehash its catalog chain.
    def write_document(reference, document):
        content = json.dumps(document).encode()
        (published / reference["path"]).write_bytes(content)
        reference.update(sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))

    dataset_path = published / "catalog/dataset.json"
    dataset = json.loads(dataset_path.read_bytes())
    index_ref = dataset["categories"]["op-latency"]["index"]
    index = json.loads((published / index_ref["path"]).read_bytes())
    manifest_ref = index["entries"][0]["manifest"]
    manifest = json.loads((published / manifest_ref["path"]).read_bytes())
    spec = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml").read_bytes())
    spec["gpu"]["mem_capacity"] = 120_000_000_000
    content = yaml.safe_dump(spec).encode()
    relative = str(Path(manifest_ref["path"]).parent / "h200_sxm.yaml")
    (published / relative).write_bytes(content)
    manifest["artifacts"].append(
        {
            "artifact_id": "synthetic-hardware",
            "path": relative,
            "role": "system-definition",
            "format": "yaml",
            "schema": "unversioned",
            "runtime_path": "h200_sxm.yaml",
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    )
    write_document(manifest_ref, manifest)
    write_document(index_ref, index)
    dataset_path.write_text(json.dumps(dataset))

    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    if environment_default:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default")
    else:
        monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    transport = DirTransport(published)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    if source == "local":
        monkeypatch.setenv(ds.LOCAL_ENV, str(published))
    else:
        monkeypatch.setenv(ds.DATASET_ENV, f"o/n@{SHA}")
        if source == "cached":
            ds.default_systems_path()
            ds.clear_default_systems_cache()
            transport.opened.clear()
    profile, _, _ = _pure_tp_collection_profile()
    profile["deployments"][0]["resources"]["weights_bytes"] = 127_000_000_000  # + three 1 GB bounds = 130 GB
    capability = SimpleNamespace(dtype=SimpleNamespace(fmha_by_kv_dtype={"fp8": "fp8"}), aic_database_version="0.25.1")
    decision = _estimate_dtype(
        backend="vllm",
        model_path=profile["model"],
        system="h200_sxm",
        capability=capability,
        topology=ParallelTopology(tp=4, pp=1, dp=1, moe_tp=4, moe_ep=1, cp=1),
        kv_cache_dtype="fp8",
        max_new_tokens=8192,
        fpm_profile=load_fpm_profile(profile),
    )
    assert decision.estimated_non_kv_bytes == 130_000_000_000
    assert decision.gpu_capacity_bytes == 120_000_000_000
    assert decision.disposition == "rejected"  # 130 GB exceeds this dataset's 120 GB capacity.

    monkeypatch.setattr(naive, "_estimate_model_weight_bytes", lambda *_a, **_k: 90_000_000_000)
    monkeypatch.setattr(naive, "get_model_config_from_model_path", lambda *_a: {"architecture": "SyntheticDense"})
    params = naive.build_naive_generator_params(
        model_name="synthetic/dense", total_gpus=8, system_name="h200_sxm", backend_name="vllm"
    )
    # The documented 1.5x weight budget is 135 GB: two 120 GB GPUs are required.
    assert params["params"]["agg"]["tensor_parallel_size"] == 2
    assert perf_database.explicit_systems_paths() is None  # hardware lookup leaves SDK state unresolved.
    assert bool(transport.opened) == (source == "remote")


@pytest.mark.parametrize("environment_default", [False, True])
def test_explicit_operation_dataset_hardware_fails_when_offline_uncached(
    cold_offline, monkeypatch, environment_default
):
    monkeypatch.setenv(ds.DATASET_ENV, f"o/n@{SHA}")
    if environment_default:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default")
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: pytest.fail("offline download"))
    with pytest.raises(MissingDataError, match="not fully cached"):
        cold_offline.hardware_systems_paths()


def test_default_download_transport_is_a_base_dependency():
    """The first default prediction downloads through HfTransport, so a plain `pip install aisim` must ship it."""
    project = tomllib.loads(Path(__file__).parents[3].joinpath("pyproject.toml").read_text())["project"]
    base = {
        re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower().replace("-", "_")
        for requirement in project["dependencies"]
    }
    assert "huggingface_hub" in base


def test_a_first_use_download_is_announced_and_marked_for_the_supervisor(published, tmp_path, monkeypatch, capsys):
    marker = tmp_path / "downloading"
    monkeypatch.setenv(ds.DOWNLOAD_MARKER_ENV, str(marker))
    marked = []

    class Watched(DirTransport):
        def open_file(self, repo, sha, path):
            marked.append(marker.exists())
            return super().open_file(repo, sha, path)

    with pytest.raises(MissingDataError):
        ds.default_systems_path(transport=Watched(tmp_path / "absent"))
    assert marked and not marker.exists()  # released when the fetch fails
    ds.default_systems_path(transport=Watched(published))
    assert all(marked) and not marker.exists()  # in place for the whole transfer
    assert f"fetching op-latency data o/n@{SHA}" in capsys.readouterr().err

    ds.clear_default_systems_cache()
    ds.default_systems_path(transport=Watched(published))
    assert capsys.readouterr().err == ""  # warm cache: nothing to announce


@pytest.fixture
def cold_offline(monkeypatch):
    """No default data anywhere: composing the default root would raise, so success proves it was not touched."""
    from aisim_core.sdk import perf_database as pdb

    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr(pdb, "_SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    with pytest.raises(MissingDataError):
        ds.default_systems_path()
    return pdb


def test_environment_root_is_used_before_the_default_is_composed(cold_offline, tmp_path, monkeypatch):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    custom = tmp_path / "custom"
    custom.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(custom))
    assert _resolve_forward_pass_systems_paths(()) == [str(custom)]


def test_a_process_override_is_used_without_composing_the_default(cold_offline, tmp_path, monkeypatch):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    custom, other = tmp_path / "custom", tmp_path / "other"
    custom.mkdir()
    other.mkdir()
    cold_offline.set_systems_paths(str(custom))
    assert _resolve_forward_pass_systems_paths(()) == [str(custom)]
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(other))  # an explicit override still outranks the variable
    assert _resolve_forward_pass_systems_paths(()) == [str(custom)]


def test_without_an_override_the_default_is_still_composed(cold_offline):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    with pytest.raises(MissingDataError, match="no fallback"):
        _resolve_forward_pass_systems_paths(())


def test_a_dataset_pin_selects_its_root_before_the_default_dataset_resolves(cold_offline, tmp_path, monkeypatch):
    import aisim_core.data.ensure as ensure_module
    from aisim_core.data.ensure import DataPin
    from aisim_core.sdk import ForwardPassPerfModelConfig
    from aisim_core.sdk.rust_engine_step import _ensure_dataset

    seen = []
    monkeypatch.setattr(ensure_module, "ensure_data", lambda payload, pin: seen.append(payload) or "selected")
    identity = {"model": "m", "system": "s", "backend": "vllm", "worker_type": "decode"}
    pin = DataPin(local_root=tmp_path, categories=("op-latency",))
    typed = ForwardPassPerfModelConfig(**identity)
    assert _ensure_dataset(typed, pin) == _ensure_dataset(identity, pin) == "selected"
    assert len(seen) == 2 and not any(payload.get("systems_paths") for payload in seen)  # left for the pin to fill
    with pytest.raises(MissingDataError):  # the remaining default still resolves when no pin wired a root
        typed.to_dict()


def test_custom_roots_never_compose_the_default_even_when_the_environment_names_one(
    cold_offline, tmp_path, monkeypatch
):
    from aisim_core.sdk.rust_engine_step import _resolve_forward_pass_systems_paths

    custom, environment = tmp_path / "custom", tmp_path / "environment"
    custom.mkdir()
    environment.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment))
    # Only the default root alone is an expansion of unset roots, and it is not composed in this process.
    assert _resolve_forward_pass_systems_paths((str(custom),)) == [str(custom)]


def test_naming_roots_is_decided_without_composing_the_default(cold_offline, tmp_path, monkeypatch):
    from aisim_core.sdk.rust_engine_step import _names_systems_paths

    custom = tmp_path / "custom"
    custom.mkdir()
    assert _names_systems_paths({"systems_paths": [str(custom)]}) is True
    assert _names_systems_paths({"systems_paths": ["Default"]}) is True  # the literal token is an explicit request
    assert _names_systems_paths({}) is False  # unset: the default root, which a saved source may answer instead
    cold_offline.set_systems_paths(str(custom))
    assert _names_systems_paths({}) is True
    monkeypatch.setattr(cold_offline, "_SYSTEMS_PATHS", None)  # drop the override; only the variable names roots
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(custom))
    assert _names_systems_paths({}) is True


def test_restoring_an_unresolved_state_never_composes_the_default(cold_offline, tmp_path):
    custom, other = tmp_path / "custom", tmp_path / "other"
    custom.mkdir()
    other.mkdir()
    previous = cold_offline.explicit_systems_paths()
    assert previous is None  # nothing resolved yet, and reading that state did not compose the default
    cold_offline.set_systems_paths(str(custom))
    cold_offline.restore_systems_paths(previous)
    assert cold_offline.explicit_systems_paths() is None
    cold_offline.set_systems_paths(str(custom))
    cold_offline.restore_systems_paths([str(other)])
    assert cold_offline.explicit_systems_paths() == [str(other)]


def test_an_estimate_with_explicit_roots_never_composes_the_default(cold_offline, tmp_path, monkeypatch):
    import aisim.legacy_cli.api as api

    custom = tmp_path / "custom"
    custom.mkdir()
    seen = []
    monkeypatch.setattr(cold_offline, "get_latest_database_version", lambda system, backend, systems_paths=None: "v1")
    monkeypatch.setattr(api, "_run_agg_estimate", lambda **kwargs: seen.append(kwargs["resolved_version"]) or "done")
    result = api.cli_estimate(
        model_path="Qwen/Qwen3-32B",
        system_name="h200_sxm",
        mode="agg",
        database_mode="SOL",
        batch_size=1,
        systems_paths=str(custom),
    )
    assert result == "done" and seen == ["v1"]
    assert cold_offline.explicit_systems_paths() is None  # the call left the process as it found it
