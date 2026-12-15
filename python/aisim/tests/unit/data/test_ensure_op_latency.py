# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The op-latency pin composes every operation family with the system specs into one verified root."""

import hashlib
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data.ensure import DataConflictError, DataPin, DataTooLargeError, MissingDataError, ensure_data
from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk import ForwardPassPerfModelConfig
from aisim_core.sdk import rust_engine_step as res
from aisim_core.sdk.errors import PerfDataNotAvailableError

from .test_op_publish import _build, _table, tree  # noqa: F401  (fixture reuse)

pytestmark = pytest.mark.unit

CONFIG = {"system": "h200_sxm", "backend": "vllm", "backend_version": "1.0", "model": "any/model"}


@pytest.fixture
def two_families(tree, tmp_path):  # noqa: F811
    """gemm and attention at one hardware/backend/version, as the publisher emits them."""
    v1 = tree / "data/h200_sxm/gemm/vllm/1.0"
    attention = tree / "data/h200_sxm/attention/vllm/1.0"
    attention.mkdir(parents=True)
    pq.write_table(_table(3), attention / "attention_perf.parquet")
    shutil.copyfile(v1 / "collection_meta.yaml", attention / "collection_meta.yaml")
    out = tmp_path / "published"
    _build(tree, out)
    return out


def _pin(root, tmp_path, **kw):
    return DataPin(local_root=root, categories=("op-latency",), cache_dir=tmp_path / "cache", **kw)


def test_all_families_and_the_system_spec_arrive_in_one_root(two_families, tmp_path):
    out = ensure_data(dict(CONFIG), _pin(two_families, tmp_path))
    root = out.config["systems_paths"][0]
    families = {p.parent.parent.parent.name for p in (tmp_path / "cache").rglob("*_perf.parquet")}
    assert {"gemm", "attention"} <= families
    assert (Path(root) / "h200_sxm.yaml").is_file(), "the native database needs the system spec beside its tables"
    assert (Path(root) / "data/h200_sxm/attention/vllm/1.0").is_dir()
    assert len(out.datasets["op-latency"]["configuration_ids"]) == 2


@pytest.fixture
def native_dataset(tmp_path, monkeypatch):
    """Small synthetic tables, published through the real producer; no model downloads."""
    from aisim_core.sdk import utils

    def no_download(*args, **kwargs):
        pytest.fail("the synthetic local model must not download metadata")

    monkeypatch.setattr(utils, "_download_hf_json", no_download)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 128,
                "vocab_size": 16,
                "torch_dtype": "bfloat16",
            }
        )
    )
    systems = tmp_path / "producer-systems"
    gemm = systems / "data/h200_sxm/gemm/vllm/1.0"
    attention = systems / "data/h200_sxm/attention/vllm/1.0"
    gemm.mkdir(parents=True)
    attention.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"gemm_dtype": "bfloat16", "m": 4, "n": n, "k": k, "latency": 1.0}
                for n in (8, 16, 24, 32)
                for k in (8, 16)
            ]
        ),
        gemm / "gemm_perf.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "batch_size": 1,
                    "isl": 4,
                    "num_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "attn_dtype": "bfloat16",
                    "kv_cache_dtype": "bfloat16",
                    "latency": 7.0,
                }
            ]
        ),
        attention / "context_attention_perf.parquet",
    )
    shutil.copyfile(PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml", systems / "h200_sxm.yaml")
    (systems / "perf_data_reuse_manifest.yaml").write_text("groups: []\n")
    (systems / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    published = tmp_path / "native-published"
    _build(systems, published)
    config = ForwardPassPerfModelConfig(
        model=str(model),
        system="h200_sxm",
        backend="vllm",
        backend_version="1.0",
        worker_type="prefill",
        estimation_mode="op_level",
        enable_shared_layer=False,
        systems_paths=(str(systems),),
        estimator_config={"correction": {"enabled": False}},
    )
    return published, systems, config


@pytest.mark.parametrize("as_mapping", [False, True])
def test_the_best_available_consumer_receives_the_complete_root(native_dataset, tmp_path, as_mapping):
    published, systems, config = native_dataset
    # Remove the producer tables: prediction must consume both published families.
    shutil.rmtree(systems / "data")
    payload = config.to_dict() if as_mapping else config
    if as_mapping:
        payload.pop("systems_paths")
    model = res.RustForwardPassPerfModel.best_available(payload, dataset=_pin(published, tmp_path))
    provenance = model.diagnostics()["provenance"]
    selected = Path(provenance["selected_systems_root"])
    assert selected != systems
    assert (selected / "h200_sxm.yaml").is_file()
    assert (selected / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert (selected / "data/h200_sxm/attention/vllm/1.0/context_attention_perf.parquet").is_file()
    assert model.dataset_revisions == {"op-latency": f"local:{published}"}
    # The single synthetic layer alone has a 7 ms attention measurement;
    # GEMMs and other operations add positive time. This is no accuracy claim.
    assert model.predict_prefill_latency(1, 4) >= 7.0


@pytest.mark.parametrize("packed", [False, True])
def test_snapshot_without_roots_uses_packed_data_or_the_external_default(native_dataset, tmp_path, monkeypatch, packed):
    from aisim_core.sdk import RustForwardPassPerfModel

    _, systems, config = native_dataset
    model = RustForwardPassPerfModel.best_available(config)
    try:
        expected = model.predict_prefill_latency(1, 4)
        pinned = model.save_state_snapshot(tmp_path / "snapshot", include_perf_db=packed)
    finally:
        model.close()
    pinned["systems_paths"] = []
    if packed:
        shutil.rmtree(systems)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)

    default_lookups = []

    def default_root():
        if packed:
            pytest.fail("a packed snapshot must restore its own data without composing the default dataset")
        default_lookups.append(True)
        return str(systems)

    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", default_root)
    typed = ForwardPassPerfModelConfig(**pinned)
    for request in (pinned, typed, typed.to_dict()):
        restored = RustForwardPassPerfModel.best_available(request)
        try:
            assert restored.predict_prefill_latency(1, 4) == expected
            expected_root = tmp_path / "snapshot" / "perf_db" / "systems" if packed else systems
            assert restored.diagnostics()["provenance"]["config"]["systems_paths"] == [str(expected_root)]
        finally:
            restored.close()
    assert bool(default_lookups) is not packed


def test_auto_selected_op_level_model_with_a_library_path_saves_and_restores(native_dataset, tmp_path):
    _, systems, config = native_dataset
    library = tmp_path / "library.parquet"
    shutil.copyfile(next((systems / "data").rglob("gemm_perf.parquet")), library)
    payload = config.to_dict()
    payload["estimation_mode"] = "auto"
    payload["estimator_config"] = {
        "correction": {"enabled": False},
        "fpm_interpolation": {"fpm_parquet_path": str(library)},
    }
    model = res.RustForwardPassPerfModel.best_available(payload)
    provenance = model.diagnostics()["provenance"]
    assert provenance["selected_estimation_mode"] == "op_level"
    # The search keeps the library pin in the canonical configuration; the op-level engine never reads it.
    assert provenance["config"]["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"] == str(library)
    # The saved canonical configuration rebuilds the same model without losing the library pin.
    rebuilt = res.RustForwardPassPerfModel.best_available(provenance["config"])
    assert rebuilt.predict_prefill_latency(1, 4) == model.predict_prefill_latency(1, 4)
    assert rebuilt.diagnostics()["provenance"]["config"]["estimator_config"]["fpm_interpolation"][
        "fpm_parquet_path"
    ] == str(library)
    pinned = model.save_state_snapshot(tmp_path / "snap")
    assert "fpm_parquet_path" not in pinned["estimator_config"].get("fpm_interpolation", {})
    restored = res.RustForwardPassPerfModel.best_available(state_snapshot=tmp_path / "snap")
    assert restored.predict_prefill_latency(1, 4) == model.predict_prefill_latency(1, 4)


@pytest.mark.parametrize("as_mapping", [False, True])
@pytest.mark.parametrize("family", ["gemm", "attention"])
def test_incomplete_pin_cannot_fall_back_to_other_operation_tables(native_dataset, tmp_path, as_mapping, family):
    from aisim_core.data.ensure import _matching_entries
    from aisim_core.data.loaders import OpLatencyLoader

    published, systems, config = native_dataset
    payload = config.to_dict() if as_mapping else config
    # The supplied fallback root is valid and complete, so it would mask a
    # missing pinned family if best_available tried it after the ensured root.
    assert res.RustForwardPassPerfModel.best_available(payload).predict_prefill_latency(1, 4) >= 7.0
    entry = next(
        e
        for e in _matching_entries(published, OpLatencyLoader().select(config.to_dict()))
        if e.identity.operation_family == family
    )
    # Omit the complementary family from the published index. A configuration ID disambiguates its own
    # family; it must no longer drop a complementary family that the dataset actually publishes.
    index_path = published / "catalog/op-latency.json"
    index = json.loads(index_path.read_bytes())
    index["entries"] = [e for e in index["entries"] if e["configuration_id"] == entry.configuration_id]
    _write_op_index(published, index)
    missing_table = "context_attention_perf" if family == "gemm" else "gemm_perf"
    with pytest.raises(PerfDataNotAvailableError, match=missing_table):
        res.RustForwardPassPerfModel.best_available(
            payload, dataset=_pin(published, tmp_path, configuration_id=entry.configuration_id)
        )


def _write_op_index(root, index):
    path = root / "catalog/op-latency.json"
    path.write_text(json.dumps(index))
    dataset = root / "catalog/dataset.json"
    doc = json.loads(dataset.read_bytes())
    doc["categories"]["op-latency"]["index"].update(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size
    )
    dataset.write_text(json.dumps(doc))


def _duplicate_family(root, family):
    from aisim_core.data import Identity, configuration_id

    index = json.loads((root / "catalog/op-latency.json").read_bytes())
    original = next(e for e in index["entries"] if e["identity"]["operation_family"] == family)
    manifest = json.loads((root / original["manifest"]["path"]).read_bytes())
    identity = Identity.model_validate({**manifest["identity"], "effective_settings": {"kernel": "alternative"}})
    cid = configuration_id("op-latency", "operation-tables", identity)
    manifest.update(identity=identity.model_dump(), configuration_id=cid)
    path = root / original["manifest"]["path"]
    path = path.with_name("alternative-manifest.json")
    path.write_text(json.dumps(manifest))
    index["entries"].append(
        {
            **original,
            "identity": identity.model_dump(),
            "configuration_id": cid,
            "manifest": {
                **original["manifest"],
                "path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            },
        }
    )
    _write_op_index(root, index)
    return original["configuration_id"], cid


@pytest.mark.parametrize("remote", [False, True])
def test_disambiguating_gemm_fetches_and_materializes_attention_too(two_families, tmp_path, remote):
    from tests.unit.data.test_fetch import FakeTransport

    chosen, rejected = _duplicate_family(two_families, "gemm")
    transport = FakeTransport(
        {p.relative_to(two_families).as_posix(): p.read_bytes() for p in two_families.rglob("*") if p.is_file()}
    )
    pin = (
        DataPin(
            repo="org/dataset",
            revision="a" * 40,
            categories=("op-latency",),
            configuration_id=chosen,
            cache_dir=tmp_path / "cache",
        )
        if remote
        else _pin(two_families, tmp_path, configuration_id=chosen)
    )
    out = ensure_data(dict(CONFIG), pin, transport=transport)
    ids = out.datasets["op-latency"]["configuration_ids"]
    assert chosen in ids and rejected not in ids and len(ids) == 2
    root = Path(out.config["systems_paths"][0])
    assert (root / "data/h200_sxm/attention/vllm/1.0/attention_perf.parquet").is_file()
    assert (root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert not any("alternative-manifest" in p for p in transport.opened)


def test_a_gemm_choice_does_not_hide_an_unresolved_attention_conflict(two_families, tmp_path):
    chosen, _ = _duplicate_family(two_families, "gemm")
    _duplicate_family(two_families, "attention")
    with pytest.raises(DataConflictError, match="attention"):
        ensure_data(dict(CONFIG), _pin(two_families, tmp_path, configuration_id=chosen))


def test_second_call_reuses_the_materialized_root(two_families, tmp_path):
    first = ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0]
    again = ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0]
    assert first == again


def test_two_entries_for_one_family_are_a_real_conflict(two_families, tmp_path, monkeypatch):
    from aisim_core.data import ensure as mod

    real = mod._matching_entries
    monkeypatch.setattr(mod, "_matching_entries", lambda root, sel: [*real(root, sel), real(root, sel)[0]])
    with pytest.raises(DataConflictError, match="one operation family"):
        ensure_data(dict(CONFIG), _pin(two_families, tmp_path))


def test_configuration_id_keeps_complementary_families(two_families, tmp_path):
    from aisim_core.data.ensure import _matching_entries
    from aisim_core.data.loaders import OpLatencyLoader

    entries = _matching_entries(two_families, OpLatencyLoader().select(CONFIG))
    out = ensure_data(dict(CONFIG), _pin(two_families, tmp_path, configuration_id=entries[0].configuration_id))
    assert set(out.datasets["op-latency"]["configuration_ids"]) == {e.configuration_id for e in entries}


def test_unpublished_version_has_no_fallback(two_families, tmp_path):
    with pytest.raises(MissingDataError):
        ensure_data({**CONFIG, "backend_version": "9.9"}, _pin(two_families, tmp_path))


def test_a_dataset_republished_in_place_does_not_serve_the_old_root(tree, tmp_path):  # noqa: F811
    published = tmp_path / "published"
    _build(tree, published)
    first = ensure_data(dict(CONFIG), _pin(published, tmp_path)).config["systems_paths"][0]
    gemm = Path(first) / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
    assert pq.read_table(gemm).num_rows == 3
    # Corrected measurements: same identity (same configuration IDs), different table content, same directory.
    pq.write_table(_table(5), tree / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet")
    shutil.rmtree(published)
    _build(tree, published)
    second = ensure_data(dict(CONFIG), _pin(published, tmp_path)).config["systems_paths"][0]
    assert second != first
    assert pq.read_table(Path(second) / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").num_rows == 5
    again = ensure_data(dict(CONFIG), _pin(published, tmp_path)).config["systems_paths"][0]
    assert again == second  # unchanged content still reuses its root


def test_a_changed_packaged_system_spec_does_not_serve_the_old_root(two_families, tmp_path, monkeypatch):
    from aisim_core.data import ensure as mod

    specs = tmp_path / "packaged"
    specs.mkdir()
    (specs / "h200_sxm.yaml").write_text("name: h200_sxm\n")
    monkeypatch.setattr(mod, "PACKAGED_SYSTEMS_DIR", specs)
    first = ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0]
    assert (Path(first) / "h200_sxm.yaml").read_text() == "name: h200_sxm\n"
    (specs / "h200_sxm.yaml").write_text("name: h200_sxm_v2\n")
    second = ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0]
    assert second != first and (Path(second) / "h200_sxm.yaml").read_text() == "name: h200_sxm_v2\n"


def test_declared_donor_versions_arrive_in_the_root(tree, tmp_path):  # noqa: F811
    # gemm 2.0 declares reuse of its gemm_perf from 1.0 (published) and of ghost_perf from 0.9 (not published).
    published = tmp_path / "published"
    _build(tree, published)
    out = ensure_data({**CONFIG, "backend_version": "2.0"}, _pin(published, tmp_path))
    root = Path(out.config["systems_paths"][0])
    assert (root / "data/h200_sxm/gemm/vllm/2.0/reuse.yaml").is_file()
    assert (root / "data/h200_sxm/gemm/vllm/2.0/other_perf.parquet").is_file()
    assert (root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file(), "the declared donor must be present"
    assert not (root / "data/h200_sxm/gemm/vllm/0.9").exists()  # an unpublished donor is skipped, as natively
    assert len(out.datasets["op-latency"]["configuration_ids"]) == 2


def test_a_version_without_reuse_declares_no_donors(tree, tmp_path):  # noqa: F811
    published = tmp_path / "published"
    _build(tree, published)
    out = ensure_data(dict(CONFIG), _pin(published, tmp_path))
    assert len(out.datasets["op-latency"]["configuration_ids"]) == 1


def test_the_hf_pin_fetches_the_declared_donor_selection(tree, tmp_path, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from aisim_core.data import ensure as mod

    published = tmp_path / "published"
    _build(tree, published)
    requested = []

    def fake_fetch(selection, pin, transport, out=None):
        requested.append((selection.framework_version, selection.operation_family, selection.configuration_ids))
        return SimpleNamespace(root=published, downloaded_bytes=0, plan=SimpleNamespace(revision="a" * 40))

    monkeypatch.setattr(mod, "_fetch_pinned", fake_fetch)
    pin = DataPin(repo="org/data", revision="a" * 40, categories=("op-latency",), cache_dir=tmp_path / "cache")
    out = ensure_data({**CONFIG, "backend_version": "2.0"}, pin)
    assert requested == [("2.0", None, ()), ("1.0", "gemm", ())]  # the declared 1.0 donor, then nothing for 0.9
    assert (Path(out.config["systems_paths"][0]) / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()


@pytest.mark.parametrize(
    "document", [None, {}, {"reuse": {}}, {"reuse": [{"table": "t"}]}, {"reuse": [{"from_version": 1.0}]}]
)
def test_malformed_reuse_declaration_is_refused(document):
    from aisim_core.data.ensure import _donor_versions
    from aisim_core.data.loaders import LoaderError

    with pytest.raises(LoaderError, match="from_version"):
        _donor_versions(document)
    assert _donor_versions({"reuse": [{"from_version": "1.0"}, {"from_version": "0.9"}, {"from_version": "1.0"}]}) == [
        "0.9",
        "1.0",
    ]


# ---------------------------------------------------------------- pinned lookups and manifests


def _tree_files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("requested", ["1.0", "current"])
def test_retired_symbolic_operation_pin_keeps_category_paths(two_families, tmp_path, requested):
    from aisim_core.data.repos import PUBLIC_REPO, RETIRED_FPM_REPO

    from .test_fetch import SHA, FakeTransport

    files = _tree_files(two_families)
    transport = FakeTransport(files)
    remote = DataPin(repo=RETIRED_FPM_REPO, revision="main", cache_dir=tmp_path / "cache")
    result = ensure_data({**CONFIG, "backend_version": requested}, remote, transport=transport)
    assert result.revisions == {"op-latency": SHA}
    assert result.datasets["op-latency"]["repo"] == PUBLIC_REPO
    # The fixture overrides current=2.0 for h200_sxm and retains 1.0 as previous.
    assert result.config["backend_version"] == ("2.0" if requested == "current" else requested)
    assert result.downloaded_bytes == sum(len(files[path]) for path in transport.opened)
    assert any(path.startswith("data/op-latency/") for path in transport.opened)
    assert not any(path.startswith("data/fpm/") for path in transport.opened)


def test_policy_preselection_obeys_the_whole_pin_budget_and_accounts_for_downloads(two_families, tmp_path):
    from .test_fetch import FakeTransport

    files = _tree_files(two_families)
    config = {**CONFIG, "backend_version": None}
    kwargs = dict(repo="org/dataset", revision="a" * 40, categories=("op-latency",))
    transport = FakeTransport(files)
    with pytest.raises(DataTooLargeError):
        ensure_data(config, DataPin(**kwargs, max_bytes=0, cache_dir=tmp_path / "zero"), transport=transport)
    assert transport.opened == []
    out = ensure_data(config, DataPin(**kwargs, cache_dir=tmp_path / "full"), transport=transport)
    assert out.downloaded_bytes == sum(len(files[p]) for p in transport.opened)
    assert any(p.endswith("query_versions.parquet") for p in transport.opened)
    spent = out.downloaded_bytes
    exact = FakeTransport(files)
    assert (
        ensure_data(
            config, DataPin(**kwargs, max_bytes=spent, cache_dir=tmp_path / "exact"), transport=exact
        ).downloaded_bytes
        == spent
    )
    warm = FakeTransport(files)
    assert (
        ensure_data(
            config, DataPin(**kwargs, max_bytes=0, cache_dir=tmp_path / "exact"), transport=warm
        ).downloaded_bytes
        == 0
    )
    assert warm.opened == []
    with pytest.raises(DataTooLargeError):
        ensure_data(
            config, DataPin(**kwargs, max_bytes=spent - 1, cache_dir=tmp_path / "tight"), transport=FakeTransport(files)
        )


def test_a_cold_fetch_brings_the_pinned_lookup_tables(tree, tmp_path):  # noqa: F811
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    from .test_fetch import FakeTransport

    published = tmp_path / "published"
    _build(tree, published)
    pin = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=tmp_path / "cache")
    out = ensure_data(dict(CONFIG), pin, transport=FakeTransport(_tree_files(published)))
    root = Path(out.config["systems_paths"][0])
    pinned = (tree / "query_versions.yaml").read_text()
    assert (root / "query_versions.yaml").read_text() == pinned
    assert pinned != (PACKAGED_SYSTEMS_DIR / "query_versions.yaml").read_text()
    assert (root / "perf_data_reuse_manifest.yaml").read_text() == (tree / "perf_data_reuse_manifest.yaml").read_text()


def test_a_missing_pinned_lookup_fails_instead_of_using_the_packaged_one(tree, tmp_path):  # noqa: F811
    published = tmp_path / "published"
    _build(tree, published)
    next(published.rglob("query_versions.parquet")).unlink()
    with pytest.raises(MissingDataError, match="query_versions"):
        ensure_data(dict(CONFIG), _pin(published, tmp_path))


def test_a_lookup_rewritten_with_matching_embedded_fields_is_refused(tree, tmp_path):  # noqa: F811
    import hashlib

    published = tmp_path / "published"
    _build(tree, published)
    path = next(published.rglob("query_versions.parquet"))
    table = pq.read_table(path)
    forged = b"schema_version: 1\ndefaults: {vllm: {current: '9.9', previous: null}}\noverrides: {}\n"
    metadata = {
        **(table.schema.metadata or {}),
        b"aisim.source_yaml": forged,
        b"aisim.source_sha256": hashlib.sha256(forged).hexdigest().encode(),
    }
    pq.write_table(table.replace_schema_metadata(metadata), path)  # both embedded fields changed together
    with pytest.raises(MissingDataError, match="integrity mismatch"):
        ensure_data(dict(CONFIG), _pin(published, tmp_path))


def test_a_replacement_manifest_is_refused_and_leaves_no_destination(tree, tmp_path):  # noqa: F811
    import json

    from aisim_core.data.op_tree import load_op_latency_tree

    published = tmp_path / "published"
    _build(tree, published)
    manifest = next(published.rglob("gemm/vllm/1.0/manifest.json"))
    manifest.write_text(json.dumps(json.loads(manifest.read_text()), indent=4))  # same content, not the pinned bytes
    destination = tmp_path / "dest"
    with pytest.raises(ValueError, match="integrity mismatch"):
        load_op_latency_tree(published, destination)
    assert not destination.exists()


def test_manifests_declaring_different_bytes_for_one_runtime_path_conflict(tree, tmp_path, monkeypatch):  # noqa: F811
    from aisim_core.data import op_tree
    from aisim_core.data.loaders import LoaderError

    published = tmp_path / "published"
    _build(tree, published)
    real = op_tree.read_entry_manifest
    seen = []

    def colliding(tree_root, entry, config=None):
        manifest = real(tree_root, entry, config)
        runtime = [a for a in manifest.artifacts if a.runtime_path is not None]
        if not seen:
            seen.append(runtime[0].runtime_path)
            return manifest
        moved = [
            a.model_copy(update={"runtime_path": seen[0], "sha256": "0" * 64}) if a is runtime[0] else a
            for a in manifest.artifacts
        ]
        return manifest.model_copy(update={"artifacts": moved})

    monkeypatch.setattr(op_tree, "read_entry_manifest", colliding)
    with pytest.raises(LoaderError, match="different content"):
        op_tree.load_op_latency_tree(published, tmp_path / "dest")
    assert not (tmp_path / "dest").exists()


def test_concurrent_materializations_of_one_pin_agree_and_leave_no_staging(two_families, tmp_path):
    import threading

    results = []

    def ensure():
        results.append(ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0])

    threads = [threading.Thread(target=ensure) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(results) == 4 and len(set(results)) == 1 and (Path(results[0]) / "h200_sxm.yaml").is_file()
    assert not list((tmp_path / "cache").rglob("*.tmp"))


# ---------------------------------------------------------------- backend version defaults and aliases


@pytest.mark.parametrize(
    "requested,literal",
    [(None, "2.0"), ("current", "2.0"), ("previous", "1.0"), ("1.0", "1.0"), ("2.0", "2.0")],
)
def test_omitted_versions_and_slot_aliases_follow_the_pinned_policy(tree, tmp_path, requested, literal):  # noqa: F811
    published = tmp_path / "published"
    _build(tree, published)  # QUERY_VERSIONS: h200_sxm vllm current 2.0, previous 1.0
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    if requested is not None:
        config["backend_version"] = requested
    out = ensure_data(config, _pin(published, tmp_path))
    assert out.config["backend_version"] == literal
    root = Path(out.config["systems_paths"][0])
    assert (root / f"data/h200_sxm/gemm/vllm/{literal}").is_dir()


def test_an_alias_the_pinned_policy_does_not_define_is_an_error(tree, tmp_path):  # noqa: F811
    published = tmp_path / "published"
    _build(tree, published)
    with pytest.raises(MissingDataError, match="no 'next' version"):  # a frozen-baseline system has no next slot
        ensure_data({**CONFIG, "backend_version": "next"}, _pin(published, tmp_path))


def test_the_hf_pin_resolves_an_omitted_version_from_the_fetched_policy(tree, tmp_path):  # noqa: F811
    from .test_fetch import FakeTransport

    published = tmp_path / "published"
    _build(tree, published)
    pin = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=tmp_path / "cache")
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    out = ensure_data(config, pin, transport=FakeTransport(_tree_files(published)))
    assert out.config["backend_version"] == "2.0"
    assert (Path(out.config["systems_paths"][0]) / "data/h200_sxm/gemm/vllm/2.0").is_dir()


# ---------------------------------------------------------------- collective dependencies


@pytest.fixture
def with_nccl(tree):  # noqa: F811
    """The serving tables plus the NCCL table the h200_sxm spec declares (misc.nccl_version 2.26.2)."""
    nccl = tree / "data/h200_sxm/comm/nccl/2.26.2"
    other = tree / "data/h200_sxm/comm/nccl/2.99"
    for directory in (nccl, other):
        directory.mkdir(parents=True)
        pq.write_table(_table(2), directory / "nccl_perf.parquet")
        shutil.copyfile(tree / "data/h200_sxm/gemm/vllm/1.0/collection_meta.yaml", directory / "collection_meta.yaml")
    return tree


def test_the_spec_declared_collective_tables_arrive_beside_the_serving_tables(with_nccl, tmp_path):
    published = tmp_path / "published"
    _build(with_nccl, published)
    out = ensure_data(dict(CONFIG), _pin(published, tmp_path))
    root = Path(out.config["systems_paths"][0])
    assert (root / "data/h200_sxm/comm/nccl/2.26.2/nccl_perf.parquet").is_file()
    assert not (root / "data/h200_sxm/comm/nccl/2.99").exists()  # only the version the system spec declares
    assert len(out.datasets["op-latency"]["configuration_ids"]) == 2


def test_the_hf_pin_fetches_the_collective_entries(with_nccl, tmp_path):
    from .test_fetch import FakeTransport

    published = tmp_path / "published"
    _build(with_nccl, published)
    transport = FakeTransport(_tree_files(published))
    pin = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=tmp_path / "cache")
    out = ensure_data(dict(CONFIG), pin, transport=transport)
    assert any(p.endswith("comm/nccl/2.26.2/nccl_perf.parquet") for p in transport.opened)
    assert (Path(out.config["systems_paths"][0]) / "data/h200_sxm/comm/nccl/2.26.2/nccl_perf.parquet").is_file()
    assert not any("nccl/2.99" in p and p.endswith(".parquet") for p in transport.opened)


def test_a_dataset_without_the_declared_collective_library_is_not_an_error_here(two_families, tmp_path):
    out = ensure_data(dict(CONFIG), _pin(two_families, tmp_path))
    assert len(out.datasets["op-latency"]["configuration_ids"]) == 2


def test_an_entry_whose_manifest_belongs_to_other_hardware_is_refused(tree, tmp_path):  # noqa: F811
    import json

    from aisim_core.data.loaders import LoaderError
    from aisim_core.data.op_tree import load_op_latency_tree, op_latency_entries, read_entry_manifest

    published = tmp_path / "published"
    _build(tree, published)
    (entry,) = [e for e in op_latency_entries(published) if e.identity.framework_version == "1.0"]
    liar = entry.model_copy(update={"identity": entry.identity.model_copy(update={"hardware": "b200_sxm"})})
    with pytest.raises(LoaderError, match="does not match its catalog entry"):
        read_entry_manifest(published, liar)
    with pytest.raises(LoaderError, match="does not match its catalog entry"):
        load_op_latency_tree(published, tmp_path / "dest", entries=[liar])
    assert not (tmp_path / "dest").exists() and json.loads((published / entry.manifest.path).read_text())


def test_a_reused_root_still_verifies_the_indexed_lookup_digests(tree, tmp_path):  # noqa: F811
    import json

    published = tmp_path / "published"
    _build(tree, published)
    ensure_data(dict(CONFIG), _pin(published, tmp_path))  # warm: the composed root now exists in the cache
    index_path = next(published.rglob("op-latency.json"))
    index = json.loads(index_path.read_text())
    index["support"][0]["sha256"] = "0" * 64  # the pinned digest changes; the lookup file itself does not
    index_path.write_text(json.dumps(index))
    dataset_path = published / "catalog/dataset.json"
    dataset = json.loads(dataset_path.read_text())
    reference = dataset["categories"]["op-latency"]["index"]
    reference["sha256"] = __import__("hashlib").sha256(index_path.read_bytes()).hexdigest()
    reference["bytes"] = index_path.stat().st_size
    dataset_path.write_text(json.dumps(dataset))
    with pytest.raises(MissingDataError, match="integrity mismatch"):
        ensure_data(dict(CONFIG), _pin(published, tmp_path))


# ---------------------------------------------------------------- native shared-layer sources


@pytest.fixture
def shared_layer_tree(tree):  # noqa: F811
    """vllm 1.0 plus what the native resolver may borrow: vllm 0.9 (earlier), trtllm 1.0 (the manifest allows it)."""
    meta = tree / "data/h200_sxm/gemm/vllm/1.0/collection_meta.yaml"
    for relative in (
        "data/h200_sxm/gemm/vllm/0.9",
        "data/h200_sxm/attention/vllm/0.9",
        "data/h200_sxm/gemm/trtllm/1.0",
        "data/h200_sxm/gemm/sglang/1.0",  # sglang is not in the reuse manifest group: never a source for vllm
    ):
        directory = tree / relative
        directory.mkdir(parents=True)
        pq.write_table(_table(2), directory / "gemm_perf.parquet")
        shutil.copyfile(meta, directory / "collection_meta.yaml")
    return tree


def _systems_files(root):
    return {p.relative_to(root).as_posix() for p in (root / "data").rglob("*.parquet")}


def test_earlier_versions_and_allowed_cross_backend_sources_join_the_root(shared_layer_tree, tmp_path):
    published = tmp_path / "published"
    _build(shared_layer_tree, published)
    out = ensure_data(dict(CONFIG), _pin(published, tmp_path))
    files = _systems_files(Path(out.config["systems_paths"][0]))
    assert "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet" in files  # requested
    assert "data/h200_sxm/gemm/vllm/0.9/gemm_perf.parquet" in files  # earlier version of the same backend
    assert "data/h200_sxm/attention/vllm/0.9/gemm_perf.parquet" in files  # a family the requested version lacks
    assert "data/h200_sxm/gemm/trtllm/1.0/gemm_perf.parquet" in files  # allowed by perf_data_reuse_manifest
    assert not any("/sglang/" in f for f in files)  # not allowed by the manifest
    assert not any("/vllm/2.0/" in f for f in files)  # newer versions are only reachable through reuse.yaml


def test_explicitly_disabling_shared_layer_keeps_the_root_to_the_requested_version(shared_layer_tree, tmp_path):
    published = tmp_path / "published"
    _build(shared_layer_tree, published)
    out = ensure_data({**CONFIG, "enable_shared_layer": False}, _pin(published, tmp_path))
    files = _systems_files(Path(out.config["systems_paths"][0]))
    assert not any("/0.9/" in f or "/trtllm/" in f for f in files)


def test_the_hf_pin_fetches_the_shared_layer_sources(shared_layer_tree, tmp_path):
    from .test_fetch import FakeTransport

    published = tmp_path / "published"
    _build(shared_layer_tree, published)
    transport = FakeTransport(_tree_files(published))
    pin = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=tmp_path / "cache")
    out = ensure_data(dict(CONFIG), pin, transport=transport)
    assert any(p.endswith("gemm/vllm/0.9/gemm_perf.parquet") for p in transport.opened)
    assert any(p.endswith("gemm/trtllm/1.0/gemm_perf.parquet") for p in transport.opened)
    assert not any(p.endswith("gemm/sglang/1.0/gemm_perf.parquet") for p in transport.opened)
    assert "data/h200_sxm/gemm/vllm/0.9/gemm_perf.parquet" in _systems_files(Path(out.config["systems_paths"][0]))


def test_partial_shape_coverage_predicts_like_the_complete_source_through_best_available(tmp_path, monkeypatch):
    """vllm 1.0 holds one GEMM shape, 0.9 the rest: the pinned root must predict like the producer's complete tree."""
    from aisim_core.sdk import utils

    monkeypatch.setattr(utils, "_download_hf_json", lambda *a, **k: pytest.fail("no model download"))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 128,
                "vocab_size": 16,
                "torch_dtype": "bfloat16",
            }
        )
    )

    def producer(name, shapes_by_version):
        systems = tmp_path / name
        for version, ns in shapes_by_version.items():
            directory = systems / f"data/h200_sxm/gemm/vllm/{version}"
            directory.mkdir(parents=True)
            rows = [
                {"gemm_dtype": "bfloat16", "m": 4, "n": n, "k": k, "latency": float(n)} for n in ns for k in (8, 16)
            ]
            pq.write_table(pa.Table.from_pylist(rows), directory / "gemm_perf.parquet")
        attention = systems / "data/h200_sxm/attention/vllm/1.0"
        attention.mkdir(parents=True)
        row = dict(
            batch_size=1, isl=4, num_heads=2, num_key_value_heads=2, head_dim=4,
            attn_dtype="bfloat16", kv_cache_dtype="bfloat16", latency=7.0,
        )  # fmt: skip
        pq.write_table(pa.Table.from_pylist([row]), attention / "context_attention_perf.parquet")
        shutil.copyfile(PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml", systems / "h200_sxm.yaml")
        (systems / "perf_data_reuse_manifest.yaml").write_text("groups: []\n")
        (systems / "query_versions.yaml").write_text(
            'schema_version: 1\ndefaults: {vllm: {current: "1.0", previous: null}}\noverrides: {}\n'
        )
        return systems

    complete = producer("complete", {"1.0": (8,), "0.9": (16, 24, 32)})
    only_current = producer("only-current", {"1.0": (8,)})
    published = tmp_path / "published"
    _build(complete, published)

    def config(**extra):
        return ForwardPassPerfModelConfig(
            model=str(model), system="h200_sxm", backend="vllm", backend_version="1.0", worker_type="prefill",
            estimation_mode="op_level", estimator_config={"correction": {"enabled": False}}, **extra,
        )  # fmt: skip

    reference = res.RustForwardPassPerfModel.best_available(config(systems_paths=(str(complete),)))
    degraded = res.RustForwardPassPerfModel.best_available(config(systems_paths=(str(only_current),)))
    pinned = res.RustForwardPassPerfModel.best_available(config(), dataset=_pin(published, tmp_path))
    expected = reference.predict_prefill_latency(1, 4)
    assert pinned.predict_prefill_latency(1, 4) == expected
    assert degraded.predict_prefill_latency(1, 4) != expected, "the fixture must make the older rows matter"


def test_a_composed_root_edited_in_place_is_rebuilt_from_the_dataset(two_families, tmp_path):
    first = Path(ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0])
    table = first / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
    original = table.read_bytes()
    table.chmod(0o644)
    table.write_bytes(b"edited in place")
    second = Path(ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0])
    assert (second / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").read_bytes() == original


@pytest.mark.parametrize(
    "extra", ["data/h200_sxm/gemm/vllm/1.0/undeclared_perf.parquet", "unexpected.yaml", "profiles/extra.json"]
)
def test_unexpected_cached_files_are_removed_before_reuse_and_export(two_families, tmp_path, extra):
    from aisim_core.data.materialize import materialize_systems_root

    pin = _pin(two_families, tmp_path)
    first = Path(ensure_data(dict(CONFIG), pin).config["systems_paths"][0])
    unexpected = first / extra
    unexpected.parent.mkdir(parents=True, exist_ok=True)
    unexpected.write_bytes(b"unpublished data")
    exported = materialize_systems_root(dict(CONFIG), pin, tmp_path / "export")
    assert not unexpected.exists() and not (exported.root / extra).exists()
    assert (exported.root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()


def test_version_discovery_obeys_the_download_allowance_on_a_cold_and_warm_cache(two_families, tmp_path):
    from aisim_core.data.ensure import DataTooLargeError

    from .test_fetch import FakeTransport

    transport = FakeTransport(_tree_files(two_families))
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    pin = DataPin(
        repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=tmp_path / "cache", max_bytes=1
    )
    with pytest.raises(DataTooLargeError):
        ensure_data(config, pin, transport=transport)
    assert transport.opened == ["catalog/dataset.json"]
    from dataclasses import replace

    roomy = replace(pin, max_bytes=10_000_000)
    out = ensure_data(config, roomy, transport=transport)
    assert out.downloaded_bytes == sum(len(transport.files[p]) for p in transport.opened[1:])
    warm = FakeTransport(transport.files)
    assert ensure_data(config, pin, transport=warm).downloaded_bytes == 0
    assert warm.opened == []


def test_configuration_owner_discovery_and_fetch_share_one_allowance(two_families, tmp_path):
    from aisim_core.data import ensure as mod
    from aisim_core.data.fetch import Selection

    from .test_fetch import FakeTransport

    entries = json.loads((two_families / "catalog/op-latency.json").read_bytes())["entries"]
    chosen = entries[0]["configuration_id"]
    pin = DataPin(
        repo="org/dataset",
        revision="a" * 40,
        categories=("op-latency", "fpm"),
        configuration_id=chosen,
        cache_dir=tmp_path / "cache",
        max_bytes=1,
    )
    transport = FakeTransport(_tree_files(two_families))
    out = mod.EnsuredData(config=dict(CONFIG))
    with pytest.raises(mod.DataTooLargeError):
        mod._configuration_owner(pin, transport, out)
    assert transport.opened == ["catalog/dataset.json"]
    from dataclasses import replace

    roomy = replace(pin, max_bytes=10_000_000)
    out = mod.EnsuredData(config=dict(CONFIG))
    assert mod._configuration_owner(roomy, transport, out) == "op-latency"
    spent = out.downloaded_bytes
    assert spent == sum(len(transport.files[p]) for p in transport.opened[1:]) and spent > 0
    with pytest.raises(mod.DataTooLargeError):
        mod._fetch_pinned(
            Selection(category="op-latency", configuration_ids=(chosen,)),
            replace(pin, max_bytes=spent + 1),
            transport,
            out,
        )
    warm = FakeTransport(transport.files)
    assert mod._configuration_owner(pin, warm, mod.EnsuredData(config=dict(CONFIG))) == "op-latency"
    assert warm.opened == []


@pytest.mark.parametrize("policy", ["[]\n", "- malformed\n", "null\n", "42\n"])
def test_non_mapping_version_policy_is_rejected(tree, tmp_path, policy):  # noqa: F811
    import hashlib

    published = tmp_path / "published"
    _build(tree, published)
    # A hash-consistent external dataset can embed malformed YAML even though our publisher rejects it.
    # Exercise the consumer's untrusted-input boundary with the original Parquet schema and rows intact.
    path = published / "data/op-latency/query_versions.parquet"
    table = pq.read_table(path)
    metadata = dict(table.schema.metadata)
    metadata[b"aisim.source_yaml"] = policy.encode()
    metadata[b"aisim.source_sha256"] = hashlib.sha256(policy.encode()).hexdigest().encode()
    pq.write_table(table.replace_schema_metadata(metadata), path)
    dataset_path = published / "catalog/dataset.json"
    dataset = json.loads(dataset_path.read_text())
    reference = dataset["categories"]["op-latency"]["index"]
    index_path = published / reference["path"]
    index = json.loads(index_path.read_text())
    artifact = next(a for a in index["support"] if a["path"] == "data/op-latency/query_versions.parquet")
    artifact.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
    index_path.write_text(json.dumps(index))
    reference.update(sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(), bytes=index_path.stat().st_size)
    dataset_path.write_text(json.dumps(dataset))
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    with pytest.raises(MissingDataError, match="version policy must be a mapping"):
        ensure_data(config, _pin(published, tmp_path))


def test_valid_empty_policy_still_selects_the_latest_held_version(tree, tmp_path):  # noqa: F811
    (tree / "query_versions.yaml").write_text("schema_version: 1\ndefaults: {}\noverrides: {}\n")
    published = tmp_path / "published"
    _build(tree, published)
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    assert ensure_data(config, _pin(published, tmp_path)).config["backend_version"] == "2.0"


def test_an_exported_root_never_aliases_the_cached_tables(native_dataset, tmp_path):
    from aisim_core.data.materialize import materialize_systems_root

    published, systems, config = native_dataset
    shutil.rmtree(systems / "data")
    payload = config.to_dict()
    payload.pop("systems_paths")
    pin = _pin(published, tmp_path)
    before = res.RustForwardPassPerfModel.best_available(payload, dataset=pin).predict_prefill_latency(1, 4)
    exported = materialize_systems_root(payload, pin, tmp_path / "export").root
    table = exported / "data/h200_sxm/attention/vllm/1.0/context_attention_perf.parquet"
    assert table.stat().st_nlink == 1  # a copy, not a hard link into the cache
    pq.write_table(pa.Table.from_pylist([{**pq.read_table(table).to_pylist()[0], "latency": 700.0}]), table)
    after = res.RustForwardPassPerfModel.best_available(dict(payload), dataset=pin).predict_prefill_latency(1, 4)
    assert after == before  # the pinned prediction still uses the dataset's 7 ms, not the edited export


def test_ensuring_the_real_configuration_connected_makes_the_offline_run_complete(tree, tmp_path):  # noqa: F811
    """The documented air-gapped recipe: one connected ensure_data prepares donors too, so the offline run works."""
    from .test_fetch import FakeTransport

    published = tmp_path / "published"
    _build(tree, published)
    cache = tmp_path / "cache"
    connected = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=cache)
    config = {**CONFIG, "backend_version": "2.0"}  # 2.0 declares 1.0 as a donor
    ensure_data(config, connected, transport=FakeTransport(_tree_files(published)))
    offline = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=cache, offline=True)
    out = ensure_data(config, offline)  # no transport: everything must come from the cache
    assert (Path(out.config["systems_paths"][0]) / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()


@pytest.mark.parametrize("source", ["remote-cache", "local-copy"])
def test_offline_next_prepares_selectively_cached_reuse_without_fleet_manifests(tree, tmp_path, source):  # noqa: F811
    from dataclasses import replace

    from aisim_core.data.fetch import Cache

    from .test_fetch import FakeTransport

    (tree / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: '1.0', previous: null}}\noverrides: {}\n"
    )
    other = tree / "data/b200_sxm/gemm/vllm/2.0"
    other.mkdir(parents=True)
    shutil.move(tree / "data/h200_sxm/gemm/vllm/2.0/other_perf.parquet", other / "other_perf.parquet")
    published = tmp_path / "selective-published"
    _build(tree, published)
    cache = tmp_path / "selective-cache"
    pin = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=cache)
    transport = FakeTransport(_tree_files(published))
    ensure_data({**CONFIG, "backend_version": "2.0"}, pin, transport=transport)
    assert not any("b200_sxm" in path for path in transport.opened)
    cached = Cache(cache).commit_root(pin.repo, pin.revision)
    if source == "local-copy":
        local = tmp_path / "air-gapped-copy"
        shutil.copytree(cached, local)
        pin = replace(pin, local_root=local, cache_dir=tmp_path / "fresh-cache")
    out = ensure_data({**CONFIG, "backend_version": "next"}, replace(pin, offline=True))
    assert out.config["backend_version"] == "2.0"
    root = Path(out.config["systems_paths"][0])
    assert (root / "data/h200_sxm/gemm/vllm/2.0/reuse.yaml").is_file()
    assert (root / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert not (root / "data/b200_sxm").exists()


@pytest.mark.parametrize("victim", ["query_versions.yaml", "perf_data_reuse_manifest.yaml", "h200_sxm.yaml"])
def test_copied_specs_and_generated_lookups_are_verified_before_a_root_is_reused(two_families, tmp_path, victim):
    first = Path(ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0])
    original = (first / victim).read_bytes()
    (first / victim).write_bytes(original + b"\n# edited in the cache\n")
    second = Path(ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0])
    assert (second / victim).read_bytes() == original  # rebuilt, not served damaged


def test_an_edited_cached_system_spec_does_not_reach_the_native_predictor(native_dataset, tmp_path):
    published, systems, config = native_dataset
    shutil.rmtree(systems / "data")
    payload = config.to_dict()
    payload.pop("systems_paths")
    pin = _pin(published, tmp_path)
    baseline = res.RustForwardPassPerfModel.best_available(dict(payload), dataset=pin).predict_prefill_latency(1, 4)
    cached = Path(ensure_data(dict(payload), pin).config["systems_paths"][0]) / "h200_sxm.yaml"
    text = cached.read_text()
    assert "mem_empirical_constant_latency" in text
    cached.write_text(
        text.replace("mem_empirical_constant_latency: 0.000003", "mem_empirical_constant_latency: 1.000003")
    )
    assert cached.read_text() != text
    again = res.RustForwardPassPerfModel.best_available(dict(payload), dataset=pin).predict_prefill_latency(1, 4)
    assert again == baseline  # the damaged copy was rebuilt from the packaged spec


def test_a_local_policy_file_that_the_index_does_not_list_cannot_choose_the_version(tree, tmp_path):  # noqa: F811
    import hashlib
    import json

    published = tmp_path / "published"
    _build(tree, published)
    index_path = next(published.rglob("op-latency.json"))
    index = json.loads(index_path.read_text())
    index.pop("support")  # an index that does not pin the lookups: the parquet beside it is a stray file
    index_path.write_text(json.dumps(index))
    dataset_path = published / "catalog/dataset.json"
    dataset = json.loads(dataset_path.read_text())
    reference = dataset["categories"]["op-latency"]["index"]
    reference.update(sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(), bytes=index_path.stat().st_size)
    dataset_path.write_text(json.dumps(dataset))
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    with pytest.raises(MissingDataError, match="does not index"):
        ensure_data(config, _pin(published, tmp_path))
    # An explicit version never consults the policy.
    assert ensure_data(dict(CONFIG), _pin(published, tmp_path)).config["backend_version"] == "1.0"


def test_a_stale_repair_cannot_delete_a_root_another_caller_just_rebuilt(two_families, tmp_path, monkeypatch):
    import threading

    from aisim_core.data import ensure as mod

    first = Path(ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0])
    table = first / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet"
    original = table.read_bytes()
    table.write_bytes(b"damaged")
    paused, resume, calls = threading.Event(), threading.Event(), []
    real = mod.composed_root_matches

    def pausing(*args, **kwargs):
        matches = real(*args, **kwargs)
        if not matches and not calls:  # the first caller has just decided the root is damaged
            calls.append(True)
            paused.set()
            assert resume.wait(20)
        return matches

    monkeypatch.setattr(mod, "composed_root_matches", pausing)
    results: dict[str, Path] = {}

    def ensure(name):
        results[name] = Path(ensure_data(dict(CONFIG), _pin(two_families, tmp_path)).config["systems_paths"][0])

    a = threading.Thread(target=ensure, args=("a",))
    a.start()
    assert paused.wait(20)
    b = threading.Thread(target=ensure, args=("b",))
    b.start()
    b.join(1.0)
    assert b.is_alive(), "the second caller must wait for the first repair instead of racing it"
    resume.set()
    a.join(20)
    b.join(20)
    assert results["a"] == results["b"]
    assert (results["a"] / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").read_bytes() == original


def test_version_discovery_downloads_are_budgeted_and_warm_cache_is_free(tree, tmp_path):  # noqa: F811
    from dataclasses import replace

    from aisim_core.data.ensure import DataTooLargeError

    from .test_fetch import FakeTransport, NoNetwork

    published = tmp_path / "published"
    _build(tree, published)
    pin = DataPin(repo="org/dataset", revision="a" * 40, categories=("op-latency",), cache_dir=tmp_path / "cache")
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    transport = FakeTransport(_tree_files(published))
    with pytest.raises(DataTooLargeError):
        ensure_data(config, replace(pin, max_bytes=0), transport=transport)
    assert transport.opened == []
    out = ensure_data(config, pin, transport=transport)
    assert out.downloaded_bytes == sum(len(transport.files[p]) for p in transport.opened)
    warm = ensure_data(config, replace(pin, max_bytes=0), transport=NoNetwork())
    assert warm.downloaded_bytes == 0 and warm.config["backend_version"] == out.config["backend_version"]


@pytest.mark.parametrize(
    "document",
    [
        [],
        None,
        {"defaults": []},
        {"overrides": []},
        {"defaults": {"vllm": []}},
        {"defaults": {"vllm": {"current": ["1.0"]}}},
        {"defaults": {"vllm": {"current": ""}}},
        {"default": {"vllm": {"current": "1.0"}}},
        {"schema_version": True},
        *[
            {"overrides": {"h200_sxm": {"vllm": {"current": "1.0", slot: reserved}}}}
            if override
            else {"defaults": {"vllm": {"current": "1.0", slot: reserved}}}
            for override in (False, True)
            for slot in ("current", "previous")
            for reserved in ("unknown", "current", "previous", "next")
        ],
    ],
)
@pytest.mark.parametrize("snapshot_backed", [False, True])
def test_digest_correct_malformed_version_policy_cannot_select_latest(
    tree,  # noqa: F811
    tmp_path,
    document,
    snapshot_backed,
):
    import hashlib

    import yaml

    published = tmp_path / "published"
    _build(tree, published)
    path = published / "data/op-latency/query_versions.parquet"
    table = pq.read_table(path)
    text = yaml.safe_dump(document).encode()
    metadata = {
        **table.schema.metadata,
        b"aisim.source_yaml": text,
        b"aisim.source_sha256": hashlib.sha256(text).hexdigest().encode(),
    }
    pq.write_table(table.replace_schema_metadata(metadata), path)
    files = _tree_files(published)
    index = json.loads(files["catalog/op-latency.json"])
    artifact = next(a for a in index["support"] if a["path"] == path.relative_to(published).as_posix())
    artifact.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
    files["catalog/op-latency.json"] = json.dumps(index).encode()
    dataset = json.loads(files["catalog/dataset.json"])
    index_bytes = files["catalog/op-latency.json"]
    dataset["categories"]["op-latency"]["index"].update(
        sha256=hashlib.sha256(index_bytes).hexdigest(), bytes=len(index_bytes)
    )
    files["catalog/dataset.json"] = json.dumps(dataset).encode()
    for relative, raw in files.items():
        (published / relative).write_bytes(raw)
    config = {k: v for k, v in CONFIG.items() if k != "backend_version"}
    if snapshot_backed:
        # Fitted snapshots resolve known saved aliases through this same
        # policy, without requiring operation tables for their hardware.
        config.update(backend_version="current", estimation_mode="fpm_learned")
    with pytest.raises(MissingDataError, match="version policy"):
        ensure_data(config, _pin(published, tmp_path))


def test_a_valid_policy_without_an_applicable_entry_keeps_the_latest_held_version():
    from aisim_core.data.ensure import _slot_version, _validate_version_policy

    document = {"schema_version": 1, "defaults": {}, "overrides": {}}
    _validate_version_policy(document)
    assert (
        _slot_version("h200_sxm", "vllm", None, {("h200_sxm", "vllm", "1.0"), ("h200_sxm", "vllm", "2.0")}, document)
        == "2.0"
    )


@pytest.mark.parametrize("current", [None, "1.0"])
def test_omitted_learned_version_without_operation_rows_needs_a_policy_candidate(native_dataset, tmp_path, current):
    _, systems, native_config = native_dataset
    (systems / "query_versions.yaml").write_text(
        "schema_version: 1\noverrides: {}\n"
        + ("defaults: {}\n" if current is None else f"defaults: {{vllm: {{current: '{current}', previous: null}}}}\n")
    )
    published = tmp_path / "policy-published"
    _build(systems, published)
    config = {
        "model": native_config.model,
        "system": "b200_sxm",
        "backend": "vllm",
        "estimation_mode": "fpm_learned",
        "fallback_policy": "deny",
    }
    if current is None:
        with pytest.raises(MissingDataError, match="no queryable versions.*vllm.*b200_sxm") as caught:
            ensure_data(config, _pin(published, tmp_path))
        assert caught.value.code == "missing-data"
    else:
        resolved = ensure_data(config, _pin(published, tmp_path))
        assert resolved.config["backend_version"] == current
        assert resolved.datasets["op-latency"]["usage"] == "version-policy"
        assert "op-latency" not in resolved.roots


@pytest.mark.parametrize(
    "command,categories",
    [
        ("recommend", "op-latency"),
        ("predict", "op-latency"),
        ("recommend", "op-latency,fpm"),
        ("recommend", "fpm,op-latency"),
    ],
)
@pytest.mark.parametrize("current", ["1.0", "2.0"])
@pytest.mark.parametrize("companion", ["op_level", "fpm_learned", "bound_learned"])
def test_snapshot_companion_resolves_alias_using_the_pinned_dataset_policy(
    native_dataset, tmp_path, monkeypatch, command, current, categories, companion
):
    from ..test_recommend_state_snapshot import (
        _compile_alias_request,
        _frozen_forest,
        _planner,
        _policy_root,
        _request,
        _space,
        _synthetic_alias_snapshot,
    )

    _, systems, config = native_dataset
    snapshot = tmp_path / "prefill-snapshot"
    if companion == "bound_learned":
        # Exercise bound identities locally without the planner fixture's
        # private-model prerequisite; Core produces this synthetic snapshot.
        snapshot = _synthetic_alias_snapshot(tmp_path, config.model, "prefill", "1.0", backend="vllm")
    else:
        _planner(
            "prefill",
            kinds=("prefill",),
            model=config.model,
            system="h200_sxm",
            backend_version="1.0",
            tp=1,
            pp=1,
            attention_dp=1,
        ).save_state_snapshot(snapshot)
    # Extend the prefill fixture with one synthetic decode cell so Predict
    # constructs the ordinary decode estimator through the real data loader.
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "batch_size": 1,
                    "isl": 4,
                    "step": 1,
                    "num_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "kv_cache_dtype": "bfloat16",
                    "latency": 3.0,
                }
            ]
        ),
        systems / "data/h200_sxm/attention/vllm/1.0/generation_attention_perf.parquet",
    )
    # Both versions exist. Passing a prematurely pinned literal would succeed
    # while silently replacing the ordinary decode role's requested current.
    for family in ("gemm", "attention"):
        shutil.copytree(systems / f"data/h200_sxm/{family}/vllm/1.0", systems / f"data/h200_sxm/{family}/vllm/2.0")
    (systems / "query_versions.yaml").write_text(
        f"schema_version: 1\ndefaults: {{vllm: {{current: '{current}', previous: '1.0'}}}}\noverrides: {{}}\n"
    )
    published = tmp_path / "two-versions"
    _build(systems, published)
    policy = _policy_root(tmp_path / "snapshot-policy", current="1.0")
    (policy / "data").symlink_to(systems / "data", target_is_directory=True)
    raw = _request(snapshot, mode="disaggregated", role="prefill")
    raw["engine"].update(
        model=config.model,
        backend="vllm",
        backend_version="current",
        systems_paths=[str(policy)],
    )
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {
            "preset": False,
            "replicas": 1,
            "tensor": 1,
            "pipeline": 1,
            "attention_data": 1,
            "moe_tensor": 1,
            "moe_expert": 1,
        }
        worker["kv_cache"] = {"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}}
    if companion != "op_level":
        artifact = _frozen_forest(tmp_path / "forest.json", "decode")
        raw["engine"]["workers"]["decode"]["timing"] = {
            "estimation_mode": "fpm_learned",
            "estimator_config": {
                "fpm_learned": {
                    "artifact_path": str(artifact),
                    "adaptation": "frozen",
                }
            },
        }
        if companion == "bound_learned":
            compiled = _compile_alias_request(raw, "predict")
            identity = res.RustForwardPassPerfModel.learned_identity(
                {**compiled.decode_engine_args["timing_model"]["config"], "backend_version": "current"}
            )
            document = json.loads(artifact.read_text())
            document["metadata"] = {"identity": identity}
            artifact.write_text(json.dumps(document))
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CATEGORIES", categories)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "dataset-cache"))
    if "fpm" in categories:
        # This fixture publishes operations only. Preflight can still derive
        # the shared version and preserve the companion's original alias;
        # actual candidate construction must reject the missing FPM category.
        space = _space(raw)
        assert space.backend_version == "1.0"
        assert space.snapshot_version_alias == "current"
        prepared = res._ensure_dataset({**config.to_dict(), "backend_version": "current"}, None, op_latency_only=True)
        assert prepared.config["backend_version"] == current
        with pytest.raises(ValueError, match="no fpm data"):
            _compile_alias_request(raw, command)
        return
    if current == "2.0":
        with pytest.raises(
            ValueError, match="(decode role.*snapshot records|(different|inconsistent) backend versions)"
        ):
            _compile_alias_request(raw, command)
    else:
        assert _compile_alias_request(raw, command).backend_version == "1.0"
        if companion == "bound_learned":
            from ..test_recommend_state_snapshot import _alias_prediction, _planner_run, _replay

            if command == "recommend":
                result = _planner_run(raw)
                assert result.counts.feasible == 1, [record.reason for record in result.candidates]
                [candidate] = result.selected_candidates
                assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == "current"
                payload = candidate.prediction_config
            else:
                payload = _alias_prediction(raw).model_dump(mode="json")
            assert _replay(payload).metrics["completed_requests"] == 8


@pytest.mark.parametrize("categories", ["op-latency,fpm", "fpm,op-latency"])
def test_multi_category_preflight_loads_only_operations(two_families, tmp_path, monkeypatch, categories):
    from aisim.sweeper.forward_pass_estimator import resolve_systems_paths

    monkeypatch.setenv("AISIM_DATA_LOCAL", str(two_families))
    monkeypatch.setenv("AISIM_DATA_CATEGORIES", categories)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "preflight-cache"))
    roots = resolve_systems_paths(None, dataset_config=CONFIG)
    assert len(roots) == 1
    assert (Path(roots[0]) / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    # Preflight has no candidate topology and defers FPM selection. The normal
    # construction path must still require every category explicitly pinned.
    with pytest.raises(MissingDataError, match="fpm"):
        res._ensure_dataset(CONFIG, None)


def test_snapshot_companion_keeps_explicit_default_from_the_real_composition_cache(
    native_dataset, tmp_path, monkeypatch
):
    from aisim.sweeper.forward_pass_estimator import prepare_snapshot_companion
    from aisim_core.data.default_systems import default_systems_path, resolved_default_systems_path
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import (
        _alias_prediction,
        _compile_alias_request,
        _frozen_forest,
        _planner_request,
        _planner_run,
        _replay,
        _synthetic_alias_snapshot,
    )

    published, _, config = native_dataset
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "default-cache"))
    default = default_systems_path()
    assert resolved_default_systems_path() == default
    other = tmp_path / "ambient"
    other.mkdir()
    shutil.copyfile(PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml", other / "h200_sxm.yaml")
    (other / "query_versions.yaml").write_text("defaults: {vllm: {current: '9.0'}}\n")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(other))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)

    snapshot = _synthetic_alias_snapshot(tmp_path, config.model, "prefill", "1.0", backend="vllm")
    raw = _planner_request(None)
    raw["engine"].update(model=config.model, backend_version="current")
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}}
    raw["engine"]["workers"]["prefill"]["timing"] = {
        "systems_paths": ["default"],
        "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
    }
    raw["engine"]["workers"]["decode"]["timing"] = {
        "systems_paths": ["default"],
        "estimation_mode": "fpm_learned",
        "estimator_config": {
            "fpm_learned": {
                "artifact_path": str(_frozen_forest(tmp_path / "forest.json", "decode")),
                "adaptation": "frozen",
            }
        },
    }
    companion = _compile_alias_request(raw, "predict").decode_engine_args["timing_model"]["config"]
    companion.update(backend_version="current", systems_paths=["default"])
    prepared = prepare_snapshot_companion(companion, "decode")
    assert prepared["systems_paths"] == ["default"]
    assert prepared["backend_version"] == "1.0"
    _compile_alias_request(raw, "recommend")
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    resolved = candidate.config["forward_pass_estimators"]["decode"]["config"]
    assert resolved["systems_paths"] == [default]
    assert resolved["backend_version"] == "1.0"
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8


@pytest.mark.parametrize("categories", [("op-latency", "fpm"), ("fpm", "op-latency")])
@pytest.mark.parametrize("id_owner", ["op-latency", "fpm", "absent"])
def test_offline_preflight_defers_non_operation_id_validation(two_families, tmp_path, categories, id_owner):
    from dataclasses import replace

    from .test_fetch import REPO, SHA, FakeTransport, NoNetwork, build_repo

    files = _tree_files(two_families)
    fpm = build_repo(tmp_path / "fpm")
    dataset = json.loads(files["catalog/dataset.json"])
    dataset["categories"].update(json.loads(fpm.pop("catalog/dataset.json"))["categories"])
    files.update(fpm)
    files["catalog/dataset.json"] = json.dumps(dataset).encode()
    ids = {
        category: json.loads(files[f"catalog/{category}.json"])["entries"][0]["configuration_id"]
        for category in ("op-latency", "fpm")
    }
    pin = DataPin(repo=REPO, revision=SHA, categories=("op-latency",), cache_dir=tmp_path / "cache")
    ensure_data(CONFIG, pin, transport=FakeTransport(files))  # cache only operation inputs
    offline = replace(pin, categories=categories, configuration_id=ids.get(id_owner, "absent"), offline=True)
    out = ensure_data(CONFIG, offline, transport=NoNetwork(), op_latency_only=True)
    assert set(out.datasets) == {"op-latency"}
    assert out.downloaded_bytes == 0
    assert (Path(out.config["systems_paths"][0]) / "h200_sxm.yaml").is_file()
    with pytest.raises(MissingDataError, match="fpm.*catalog"):
        ensure_data(CONFIG, offline, transport=NoNetwork())


def test_preflight_and_construction_share_one_download_allowance(two_families, tmp_path, monkeypatch):
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config import CorePredictionConfig
    from aisim.sweeper.forward_pass_estimator import resolve_systems_paths
    from aisim_core.data import Identity
    from aisim_core.data.ensure import data_download_budget
    from aisim_core.data.loaders import FpmData, FpmLoader

    from . import test_fetch

    # Synthetic remote artifacts exercise the real catalog, planning, transfer,
    # cache and operation loader. FPM preparation supplies no timing model.
    monkeypatch.setattr(
        test_fetch,
        "_identity",
        lambda model: Identity(
            hardware=CONFIG["system"],
            framework=CONFIG["backend"],
            framework_version=CONFIG["backend_version"],
            operation_family=None,
            model=model,
            effective_settings={},
            unresolved_identity=None,
        ),
    )
    files = _tree_files(two_families)
    fpm_files = test_fetch.build_repo(tmp_path, models=("m1",), rows=4096)
    dataset = json.loads(files["catalog/dataset.json"])
    dataset["categories"].update(json.loads(fpm_files.pop("catalog/dataset.json"))["categories"])
    files.update(fpm_files)
    files["catalog/dataset.json"] = json.dumps(dataset).encode()

    def prepare(self, root, manifest_path, *, output_dir, config):
        manifest = self.read_manifest(root, manifest_path, config)
        prepared = {
            **config,
            "estimator_config": {
                "op_level": {
                    "execution_profile": {
                        "path": str(tmp_path / "unused-profile.json"),
                        "sha256": "f" * 64,
                    }
                }
            },
        }
        return FpmData(manifest, config=prepared)

    monkeypatch.setattr(FpmLoader, "load", prepare)
    config = {**CONFIG, "model": "m1"}
    kwargs = dict(repo=test_fetch.REPO, revision=test_fetch.SHA, categories=("op-latency", "fpm"))
    unlimited = test_fetch.FakeTransport(files)
    total = ensure_data(config, DataPin(**kwargs, cache_dir=tmp_path / "measure"), transport=unlimited).downloaded_bytes
    assert total == sum(len(files[path]) for path in unlimited.opened)
    cap = total - 1
    cold = test_fetch.FakeTransport(files)
    with pytest.raises(DataTooLargeError):
        ensure_data(config, DataPin(**kwargs, max_bytes=cap, cache_dir=tmp_path / "cold"), transport=cold)

    monkeypatch.setenv("AISIM_DATASET", f"{test_fetch.REPO}@{test_fetch.SHA}")
    monkeypatch.setenv("AISIM_DATA_CATEGORIES", "op-latency,fpm")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "staged"))
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", str(cap))
    staged = test_fetch.FakeTransport(files)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: staged)

    def stages(engine, *, workload, estimate_missing_state_cache=False):
        roots = resolve_systems_paths(None, dataset_config=config)
        assert roots and staged.opened
        return res._ensure_dataset(config, None)

    # Keep the real stages and remote accounting inside the public compiler's
    # request boundary; a new allowance at either stage would exceed the cap.
    monkeypatch.setattr("aisim.compiler._deployment", stages)
    with pytest.raises(DataTooLargeError):
        prediction_to_replay_spec(
            CorePredictionConfig.model_validate(
                {
                    "engine": {
                        "model": "Qwen/Qwen3-0.6B",
                        "hardware": "h200_sxm",
                        "mode": "aggregated",
                        "workers": {"aggregated": {}},
                    },
                    "traffic": {
                        "source": {"type": "synthetic", "input_tokens": 4, "output_tokens": 2},
                        "load": {"type": "concurrency", "concurrency": 1},
                        "stop": {"requests": 1},
                    },
                }
            )
        )
    assert sum(len(files[path]) for path in staged.opened) <= cap

    # A fresh request may reuse the earlier cached operation data. Nested
    # compilation still shares accounting, and a warm request needs no bytes.
    with data_download_budget(), data_download_budget():
        completed = res._ensure_dataset(config, None)
        assert completed.downloaded_bytes > 0
    staged.opened.clear()
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", "0")
    with data_download_budget():
        resolve_systems_paths(None, dataset_config=config)
        assert res._ensure_dataset(config, None).downloaded_bytes == 0
    assert staged.opened == []


def _snapshot_replay_request(native_dataset, tmp_path, *, saved_version):
    from tests.unit.test_recommend_state_snapshot import _planner_request, _synthetic_alias_snapshot

    published, systems, config = native_dataset
    snapshot = _synthetic_alias_snapshot(tmp_path, config.model, "decode", saved_version, backend="vllm")
    raw = _planner_request(snapshot)
    raw["engine"].update(model=config.model, backend="vllm", backend_version="current", context_length=128)
    raw["engine"]["workers"]["prefill"]["parallelism"].update(tensor=1, attention_data=1)
    raw["engine"]["workers"]["prefill"]["timing"] = {"estimation_mode": "op_level"}
    raw["traffic"]["source"].update(input_tokens=4, output_tokens=4)
    # One lane matches the fixture's measured batch=1 row, isolating the
    # selected dataset from batching and recommendation scheduler choices.
    raw["traffic"]["load"]["concurrency"] = 1
    return raw


@pytest.mark.parametrize("capacity_version", [None, "1.0", "2.0"])
@pytest.mark.parametrize("null_snapshot", [False, True])
def test_native_ordinary_timing_validates_capacity_release_before_sizing(
    native_dataset, tmp_path, monkeypatch, capacity_version, null_snapshot
):
    from aisim import _runtime
    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import _materialize_engine_execution_spec
    from tests.unit.test_recommend_state_snapshot import _alias_prediction

    _, systems, _ = native_dataset
    # Both releases are queryable and contain tables, so the conflicting
    # release is not rejected merely because its measurements are absent.
    for family in ("gemm", "attention"):
        base = systems / f"data/h200_sxm/{family}/vllm"
        shutil.copytree(base / "1.0", base / "2.0")
    (systems / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "2.0", previous: "1.0"}}\noverrides: {}\n'
    )
    raw = _snapshot_replay_request(native_dataset, tmp_path, saved_version="1.0")
    raw["engine"].update(backend_version="1.0", systems_paths=[str(systems)])
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    prefill = wire.get("spec", wire)["engine"]["prefill"]
    prefill["num_gpu_blocks_is_explicit"] = False
    prefill["rank"]["timing_model"]["config"]["capacity_backend_version"] = capacity_version
    if null_snapshot:
        prefill["rank"]["timing_model"]["config"]["estimator_config"]["state_snapshot"] = None
    calls = []

    def estimate(*args, **kwargs):
        calls.append(kwargs["backend_version"])
        return 1024

    monkeypatch.setattr("aisim_core.sdk.memory.estimate_num_gpu_blocks", estimate)
    if capacity_version == "2.0":
        with pytest.raises(RuntimeError, match=r"capacity_backend_version \(2.0\).*backend_version \(1.0\)"):
            _runtime.run_replay_json(json.dumps(wire))
        assert calls == []
    else:
        assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 8
        assert calls == ["1.0"]


@pytest.mark.parametrize("saved_version", ["current", "1.0"])
@pytest.mark.parametrize("ambient_version", ["1.0", "2.0"])
def test_snapshot_alias_recommendation_export_replays_with_the_explicit_pin(
    native_dataset, tmp_path, monkeypatch, saved_version, ambient_version
):
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _planner_run, _replay

    raw = _snapshot_replay_request(native_dataset, tmp_path, saved_version=saved_version)
    published, systems, _ = native_dataset
    # Test both matching policies and an ambient fleet that disagrees with the
    # explicit dataset. Snapshot timing inputs must stay bound in either case.
    (systems / "query_versions.yaml").write_text(f"defaults: {{vllm: {{current: '{ambient_version}'}}}}\n")
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(systems))
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    prediction = _alias_prediction(raw).model_dump(mode="json")
    direct = _replay(prediction)
    assert direct.metrics["completed_requests"] == 8
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.prediction_config["engine"]["backend_version"] == "1.0"
    exported = _replay(candidate.prediction_config)
    assert exported.metrics["completed_requests"] == 8
    assert exported.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"] == direct.metrics["mean_ttft_ms"]
    assert exported.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"] == direct.metrics["mean_tpot_ms"]


@pytest.mark.parametrize(
    "sdk_roots", ["unset", "default", "concrete", "restored_default", "mixed_default", "restored_mixed_default"]
)
def test_compiled_dataset_revision_survives_replay_process_handoff(native_dataset, tmp_path, monkeypatch, sdk_roots):
    import pickle
    import subprocess
    import sys
    from copy import deepcopy
    from dataclasses import replace

    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.data import default_systems as ds
    from aisim_core.data import fetch as fetch_module
    from aisim_core.data.ensure import data_download_budget
    from aisim_core.sdk import perf_database
    from tests.unit.test_recommend_state_snapshot import _alias_prediction

    from .test_fetch import SHA, SHA2, FakeTransport

    raw = _snapshot_replay_request(native_dataset, tmp_path, saved_version="1.0")
    raw["engine"]["backend_version"] = "1.0"
    published, systems, _ = native_dataset
    # Publish a second commit with a much slower prefill attention table.
    first = _tree_files(published)
    table_path = systems / "data/h200_sxm/attention/vllm/1.0/context_attention_perf.parquet"
    table = pq.read_table(table_path)
    pq.write_table(pa.Table.from_pylist([{**table.to_pylist()[0], "latency": 70.0}]), table_path)
    newer = tmp_path / "newer"
    _build(systems, newer)
    second = _tree_files(newer)

    class MovingTransport(FakeTransport):
        def __init__(self):
            super().__init__(first)
            self.head = SHA

        def resolve_revision(self, repo, revision):
            self.resolves += 1
            return self.head

        def open_file(self, repo, sha, path):
            self.files = first if sha == SHA else second
            return super().open_file(repo, sha, path)

    transport = MovingTransport()
    monkeypatch.setattr(fetch_module, "HfTransport", lambda: transport)
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    monkeypatch.setenv("AISIM_DATASET", "org/dataset@main")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    root = spec.backend_deployment.prefill_engine_args["timing_model"]["config"]["systems_paths"]
    transport.head = SHA2
    runner = EngineReplayRunnerFactory().create(0)
    try:
        report = runner.run(spec)
    finally:
        runner.close()
    assert report.metrics["completed_requests"] == 8
    assert transport.resolves == 1
    assert spec.data_revisions == (("org/dataset", "main", SHA),)
    # The receiving process may already have expanded its SDK default at a
    # different commit. Replay pins must still govern an omitted timing root;
    # a concrete SDK root, however, remains an explicit override.
    monkeypatch.delenv("AISIM_DATASET")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setenv(ds.DATASET_ENV, "org/dataset@main")
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    if sdk_roots != "unset":
        with data_download_budget(revisions=(("org/dataset", "main", SHA2),)):
            default = ds.default_systems_path()
            if "mixed" in sdk_roots:
                custom = tmp_path / "empty-sdk-root"
                custom.mkdir()
                perf_database.set_systems_paths([str(custom), "default"])
            else:
                perf_database.set_systems_paths([default] if sdk_roots == "concrete" else "default")
        if sdk_roots.startswith("restored_"):
            previous = perf_database.explicit_systems_paths()
            perf_database.set_systems_paths(None)
            perf_database.restore_systems_paths(previous)
    omitted = deepcopy(spec.backend_deployment.prefill_engine_args)
    omitted["timing_model"]["config"]["systems_paths"] = []
    replay_spec = replace(spec, backend_deployment=replace(spec.backend_deployment, prefill_engine_args=omitted))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        received = runner.run(replay_spec)
    finally:
        runner.close()
    assert received.metrics["completed_requests"] == 8
    # The synthetic model has one prefill attention op: 70 - 7 = 63 ms.
    delta = 63.0 if sdk_roots == "concrete" else 0.0
    assert received.metrics["mean_ttft_ms"] == pytest.approx(report.metrics["mean_ttft_ms"] + delta)
    perf_database.set_systems_paths(None)
    monkeypatch.setenv("AISIM_DATASET", "org/dataset@main")
    # A fresh interpreter has no ContextVar state. Only the serialized ReplaySpec
    # can keep main pinned, and the first commit is already fully cached.
    spec_path = tmp_path / "replay.pkl"
    spec_path.write_bytes(pickle.dumps(spec))
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json, pickle, sys
from aisim.runner import EngineReplayRunnerFactory
from aisim_core.data.fetch import HfTransport
HfTransport.resolve_revision = lambda *args: (_ for _ in ()).throw(AssertionError("re-resolved symbolic pin"))
spec = pickle.load(open(sys.argv[1], "rb"))
runner = EngineReplayRunnerFactory().create(0)
try:
    result = runner.run(spec)
    print(json.dumps(result.metrics))
finally:
    runner.close()
""",
            str(spec_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    metrics = json.loads(child.stdout)
    assert metrics["completed_requests"] == 8
    assert metrics["mean_ttft_ms"] == report.metrics["mean_ttft_ms"]
    assert metrics["mean_tpot_ms"] == report.metrics["mean_tpot_ms"]
    assert spec.backend_deployment.prefill_engine_args["timing_model"]["config"]["systems_paths"] == root
    # A separate request may resolve the new commit. Its single prefill layer
    # has one attention op: replacing 7 ms by 70 ms must add exactly 63 ms.
    newer_spec = prediction_to_replay_spec(_alias_prediction(raw))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        slower = runner.run(newer_spec)
    finally:
        runner.close()
    assert slower.metrics["completed_requests"] == 8
    assert slower.metrics["mean_ttft_ms"] == pytest.approx(report.metrics["mean_ttft_ms"] + 63.0)


def test_snapshot_pin_policy_needs_no_operation_tables_for_its_hardware(native_dataset, tmp_path, monkeypatch):
    from aisim_core.data.ensure import pinned_backend_version

    published, _, _ = native_dataset
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    assert pinned_backend_version("b200_sxm", "vllm", "current") == "1.0"
    with pytest.raises(MissingDataError, match="no vllm operation data for b200_sxm"):
        ensure_data({**CONFIG, "system": "b200_sxm", "backend_version": "current"}, _pin(published, tmp_path))


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("custom_hardware", [False, True])
def test_hardware_only_learned_companion_uses_pin_policy_without_operation_rows(
    native_dataset, tmp_path, monkeypatch, command, custom_hardware
):
    from tests.unit.test_recommend_state_snapshot import (
        _compile_alias_request,
        _frozen_forest,
        _planner_request,
        _synthetic_alias_snapshot,
    )

    published, _, config = native_dataset
    snapshot = _synthetic_alias_snapshot(tmp_path, config.model, "decode", "1.0", backend="vllm")
    raw = _planner_request(snapshot)
    raw["engine"].update(model=config.model, backend="vllm", backend_version="current")
    prefill = raw["engine"]["workers"]["prefill"]
    prefill.update(
        hardware="b200_sxm",
        timing={
            "estimation_mode": "fpm_learned",
            "estimator_config": {
                "fpm_learned": {
                    "artifact_path": str(_frozen_forest(tmp_path / "prefill.json", "prefill")),
                    "adaptation": "frozen",
                }
            },
        },
    )
    if custom_hardware:
        policy = tmp_path / "custom-hardware"
        policy.mkdir()
        shutil.copyfile(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", policy / "custom_b200.yaml")
        prefill["hardware"] = "custom_b200"
        prefill["timing"]["systems_paths"] = [str(policy)]
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"].update(tensor=1, attention_data=1)
        worker["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    compiled = _compile_alias_request(raw, command)
    assert compiled.backend_version == "1.0"
    if command == "predict":
        from tests.unit.test_recommend_state_snapshot import _alias_prediction, _replay

        assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    with pytest.raises(MissingDataError, match="no vllm operation data for b200_sxm"):
        ensure_data({**CONFIG, "system": "b200_sxm", "backend_version": "current"}, _pin(published, tmp_path))


@pytest.mark.parametrize("roots", ["configured", "sdk", "pin"])
@pytest.mark.parametrize("matching", [False, True])
def test_packed_snapshot_records_concrete_release_and_checks_request_policy(
    native_dataset, tmp_path, monkeypatch, roots, matching
):
    from dataclasses import replace

    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.sdk import RustForwardPassPerfModel
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _request, _synthetic_alias_snapshot

    _, systems, config = native_dataset
    snapshot = tmp_path / "packed"
    perf = RustForwardPassPerfModel.best_available(replace(config, backend_version="next", kv_block_size=16))
    try:
        perf.save_state_snapshot(snapshot, include_perf_db=True)
    finally:
        perf.close()
    assert json.loads((snapshot / "config.json").read_text())["backend_version"] == "1.0"
    # The packed root holds only h200 at 1.0. A separate fleet root advances
    # next to 2.0 using another hardware SKU, without changing saved timings.
    fleet = tmp_path / "fleet"
    shutil.copytree(systems, fleet)
    (fleet / "other.yaml").write_text("data_dir: data/other\n")
    newer = fleet / f"data/other/gemm/vllm/{'1.0' if matching else '2.0'}"
    newer.mkdir(parents=True)
    shutil.copyfile(fleet / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet", newer / "gemm_perf.parquet")
    decode = _synthetic_alias_snapshot(tmp_path, config.model, "decode", "1.0", backend="vllm")
    raw = _request(snapshot, mode="disaggregated", role="prefill")
    raw["engine"].update(model=config.model, backend="vllm", backend_version="next")
    raw["engine"]["workers"]["decode"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(decode)}}}
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}}
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    if roots == "configured":
        raw["engine"]["systems_paths"] = [str(fleet)]
    elif roots == "sdk":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(fleet))
    else:
        published = tmp_path / "fleet-dataset"
        _build(fleet, published)
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
        monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))

        def no_default():
            pytest.fail("a local pin and packed snapshot must not compose the default dataset")

        monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", no_default)
    if not matching:
        with pytest.raises(ValueError, match="next.*2.0.*prefill snapshot records '1.0'"):
            prediction_to_replay_spec(_alias_prediction(raw))
        return
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    deployment = spec.backend_deployment
    assert deployment.backend_version == "1.0"
    timing = deployment.prefill_engine_args["timing_model"]["config"]
    assert timing["backend_version"] == "1.0"
    # Authored policy/hardware roots survive compilation. An ambient SDK root
    # stays out of the spec, so packed hardware is not overridden by it. Core
    # reads timing tables from the packed snapshot independently of those roots.
    assert timing["systems_paths"] == ([str(fleet)] if roots == "configured" else [])
    restored = RustForwardPassPerfModel.best_available(timing)
    try:
        timing_root = restored.diagnostics()["provenance"]["selected_systems_root"]
        assert Path(timing_root).is_relative_to(snapshot)
    finally:
        restored.close()
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.fixture
def snapshot_replay_dataset(native_dataset, tmp_path):
    """Extend the prefill-only dataset with a synthetic 3 ms decode cell."""
    _, systems, config = native_dataset
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "batch_size": 1,
                    "isl": 4,
                    "step": 1,
                    "num_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "kv_cache_dtype": "bfloat16",
                    "latency": 3.0,
                }
            ]
        ),
        systems / "data/h200_sxm/attention/vllm/1.0/generation_attention_perf.parquet",
    )
    published = tmp_path / "snapshot-replay-published"
    _build(systems, published)
    return published, systems, config


@pytest.mark.parametrize(
    "root_source,has_hardware",
    [(source, hardware) for source in ("configured", "sdk", "environment") for hardware in (False, True)]
    + [("packed", True), ("unpacked", False)],
)
def test_literal_packed_snapshots_with_hardware_roots_ignore_uncached_remote_pin(
    snapshot_replay_dataset, tmp_path, monkeypatch, root_source, has_hardware
):
    from dataclasses import replace

    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.sdk import RustForwardPassPerfModel
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _request

    _, systems, config = snapshot_replay_dataset
    raw = _request(None, mode="disaggregated")
    raw["engine"].update(model=config.model, backend="vllm", backend_version="1.0", context_length=128)
    raw["traffic"]["source"].update(input_tokens=4, output_tokens=4)
    for role, worker in raw["engine"]["workers"].items():
        snapshot = tmp_path / f"{role}-packed"
        perf = RustForwardPassPerfModel.best_available(replace(config, worker_type=role, kv_block_size=16))
        try:
            perf.save_state_snapshot(snapshot, include_perf_db=root_source != "unpacked")
        finally:
            perf.close()
        worker.update(
            parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    # The request root supplies hardware only; both snapshots own their tables.
    shutil.rmtree(systems / "data")
    if not has_hardware:
        (systems / "h200_sxm.yaml").unlink()
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    monkeypatch.setenv("AISIM_DATASET", "owner/uncached@" + "d" * 40)
    monkeypatch.setenv("AISIM_DATA_CATEGORIES", "op-latency")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold-cache"))
    if root_source == "configured":
        raw["engine"]["systems_paths"] = [str(systems)]
    elif root_source == "sdk":
        monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", [str(systems)])
    elif root_source == "environment":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(systems))
    # Packed hardware remains a fallback when explicit or ambient roots lack
    # the system YAML. An unpacked snapshot still needs external hardware.
    if root_source == "unpacked":
        with pytest.raises(MissingDataError, match="offline"):
            prediction_to_replay_spec(_alias_prediction(raw))
        return
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    for role in ("prefill", "decode"):
        assert (tmp_path / f"{role}-packed/perf_db/systems/data").is_dir()
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    assert not (tmp_path / "cold-cache" / "datasets").exists()


@pytest.mark.parametrize("ordinary_role", ["prefill", "decode"])
@pytest.mark.parametrize("ordinary_current", ["1.0", "2.0"])
def test_runner_checks_flat_aic_role_policy_beside_rootless_learned_role(
    snapshot_replay_dataset, tmp_path, monkeypatch, ordinary_role, ordinary_current
):
    from copy import deepcopy
    from dataclasses import replace

    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _frozen_forest, _planner_request

    published, systems, config = snapshot_replay_dataset
    raw = _planner_request(None)
    raw["engine"].update(
        model=config.model, backend="vllm", backend_version="current", systems_paths=[str(systems)], context_length=128
    )
    raw["traffic"]["source"].update(input_tokens=4, output_tokens=4)
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
            kv_cache={"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}},
            timing={
                "estimation_mode": "fpm_learned",
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / f"{role}.json", role)),
                        "adaptation": "frozen",
                    }
                },
            },
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    ordinary_policy = tmp_path / "ordinary-policy"
    shutil.copytree(systems, ordinary_policy)
    (ordinary_policy / "query_versions.yaml").write_text(f'defaults: {{vllm: {{current: "{ordinary_current}"}}}}\n')
    updates = {"backend_version": "current"}
    for role in ("prefill", "decode"):
        args = deepcopy(getattr(spec.backend_deployment, f"{role}_engine_args"))
        if role == ordinary_role:
            args.pop("timing_model")
            args.update(
                aic_model_path=config.model,
                aic_system=config.system,
                aic_backend_version="1.0",
                systems_path=str(ordinary_policy),
            )
        else:
            args["timing_model"]["config"]["systems_paths"] = []
        updates[f"{role}_engine_args"] = args
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, **updates))
    # Rootless learned timing uses the default hardware policy. The flat AIC
    # role's explicit root has its own policy, which must also be checked.
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(published))
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        if ordinary_current != "1.0":
            with pytest.raises(ValueError, match=f"{ordinary_role} backend version '1.0'.*backend_version='2.0'"):
                runner.run(spec)
        else:
            assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("remote", [False, True])
def test_learned_policy_only_pin_supplies_hardware_and_validates_configuration_id(two_families, tmp_path, remote):
    from aisim_core.data.fetch import Cache
    from tests.unit.data.test_fetch import REPO, SHA, FakeTransport

    config = {**CONFIG, "backend_version": "current", "estimation_mode": "fpm_learned"}
    index = json.loads((two_families / "catalog/op-latency.json").read_text())
    identity = index["entries"][0]["configuration_id"]
    files = {p.relative_to(two_families).as_posix(): p.read_bytes() for p in two_families.rglob("*") if p.is_file()}
    transport = FakeTransport(files) if remote else None
    source = {"repo": REPO, "revision": SHA} if remote else {"local_root": two_families}
    kwargs = {**source, "categories": ("op-latency",), "cache_dir": tmp_path / "cache"}
    # The fixture publishes this ID at 1.0, while current resolves to 2.0.
    with pytest.raises(MissingDataError, match="configuration.*(match|1.0|2.0)"):
        ensure_data(config, DataPin(**kwargs, configuration_id=identity), transport=transport, op_latency_only=True)
    out = ensure_data(
        {**config, "backend_version": "1.0"},
        DataPin(**kwargs, configuration_id=identity),
        transport=transport,
        op_latency_only=True,
    )
    assert out.config["backend_version"] == "1.0"
    root = Path(out.config["systems_paths"][0])
    assert (root / "h200_sxm.yaml").is_file()
    assert (root / "b200_sxm.yaml").is_file()
    assert not list(Cache(tmp_path / "cache").root.rglob("*_perf.parquet"))
    if remote:
        assert all("/gemm/" not in name and "/attention/" not in name for name in transport.opened)
    with pytest.raises(MissingDataError, match="configuration cfg-missing.*op-latency catalog"):
        ensure_data(config, DataPin(**kwargs, configuration_id="cfg-missing"), transport=transport)


@pytest.mark.parametrize("mismatch", ["version", "hardware", "backend"])
def test_learned_public_estimator_rejects_an_operation_id_for_another_role(two_families, tmp_path, mismatch):
    from tests.unit.test_recommend_state_snapshot import _frozen_forest

    index = json.loads((two_families / "catalog/op-latency.json").read_text())
    identity = index["entries"][0]["configuration_id"]
    config = {
        **CONFIG,
        "estimation_mode": "fpm_learned",
        "worker_type": "aggregated",
        "estimator_config": {
            "fpm_learned": {
                "artifact_path": str(_frozen_forest(tmp_path / "forest.json", "aggregated")),
                "adaptation": "frozen",
            }
        },
        **{
            "version": {"backend_version": "current"},
            "hardware": {"system": "b200_sxm"},
            "backend": {"backend": "sglang"},
        }[mismatch],
    }
    with pytest.raises(MissingDataError, match="configuration.*match"):
        res.RustForwardPassPerfModel.best_available(
            config, dataset=_pin(two_families, tmp_path, configuration_id=identity)
        )


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("requested", [None, "current", "1.0"])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_learned_pin_preflight_retains_release_for_agreement_and_inferred_capacity(
    native_dataset, tmp_path, monkeypatch, command, requested, heterogeneous
):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from tests.unit.test_recommend_state_snapshot import (
        _alias_prediction,
        _frozen_forest,
        _planner_request,
        _planner_run,
    )

    published, _, config = native_dataset
    raw = _planner_request(None)
    raw["engine"].update(model=config.model, backend="vllm", backend_version=requested, estimation_mode="fpm_learned")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            hardware="b200_sxm" if heterogeneous and role == "decode" else "h200_sxm",
            parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
            # No recorded or fixed capacity: enumeration must size it using the pin's release.
            kv_cache={"block_size": 16},
            timing={
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / f"{role}.json", role)),
                        "adaptation": "frozen",
                    }
                }
            },
        )
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == "1.0"
        prediction = _alias_prediction(candidate.prediction_config)
    else:
        prediction = _alias_prediction(raw)
    spec = prediction_to_replay_spec(prediction)
    assert spec.backend_deployment.backend_version == "1.0"
    for role in ("prefill", "decode"):
        args = getattr(spec.backend_deployment, f"{role}_engine_args")
        assert materialize_aic_num_gpu_blocks(args)["num_gpu_blocks"] > 0
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


def test_known_snapshot_companion_capacity_uses_aliased_canonical_root(native_dataset, tmp_path, monkeypatch):
    import yaml

    from aisim.config import CoreRecommendationConfig
    from aisim.recommend import _candidate_prediction, recommendation_to_sweeper
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper import kv_estimate
    from aisim.sweeper.search import Sweeper
    from tests.unit.test_recommend_state_snapshot import (
        _planner_request,
        _synthetic_alias_snapshot,
    )

    _, complete, config = native_dataset
    snapshot = _synthetic_alias_snapshot(tmp_path, config.model, "decode", "1.0", backend="vllm")
    first = tmp_path / "first"
    shutil.copytree(complete, first)
    (first / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.9', previous: '1.0'}}\n")
    hardware_path = first / "h200_sxm.yaml"
    hardware = yaml.safe_load(hardware_path.read_text())
    # This root can price literal 1.0, but cannot serve current=0.9 using
    # newer measurements. Choosing it would halve the available GPU memory.
    hardware["gpu"]["mem_capacity"] //= 2
    hardware_path.write_text(yaml.safe_dump(hardware))
    raw = _planner_request(snapshot)
    raw["engine"].update(model=config.model, backend_version="current")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
            timing={"systems_paths": [str(first), str(complete)] if role == "prefill" else [str(complete)]},
            kv_cache={"block_size": 16},
        )
    raw["engine"]["workers"]["decode"]["timing"]["estimator_config"] = {"state_snapshot": {"path": str(snapshot)}}
    capacity_roots = []
    estimate = kv_estimate.estimate_kv_tokens

    def record(*args, **kwargs):
        capacity_roots.append(kwargs["systems_paths"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(kv_estimate, "estimate_kv_tokens", record)
    # Run in process so the observer covers topology pruning as well as replay.
    request = CoreRecommendationConfig.model_validate(raw)
    result = Sweeper(
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
        prediction_config_factory=lambda sample, spec: _candidate_prediction(
            request, sample, spec, adapter_sections={}
        ),
    ).run(recommendation_to_sweeper(request))
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    ordinary = candidate.config["forward_pass_estimators"]["prefill"]["config"]
    assert ordinary["backend_version"] == "1.0"
    assert ordinary["systems_paths"] == [str(complete)]
    assert capacity_roots and all(roots == [str(complete)] for roots in capacity_roots)


@pytest.mark.parametrize("saved_source", [False, True])
@pytest.mark.parametrize("identity_bound", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_rootless_learned_inferred_capacity_uses_default_policy_offline(
    native_dataset, tmp_path, monkeypatch, saved_source, identity_bound, nested
):
    from copy import deepcopy
    from dataclasses import replace

    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory, _materialize_engine_execution_spec
    from aisim_core.data.config import InitConfig, save_config
    from aisim_core.data.default_systems import default_backend_version
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _frozen_forest, _planner_request

    published, _, config = native_dataset
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "offline-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    if saved_source:
        save_config(InitConfig(mode="on-demand", repo="unavailable/saved", revision="a" * 40))
    assert default_backend_version("h200_sxm", "vllm", "current") == "1.0"
    raw = _planner_request(None, mode="aggregated")
    raw["engine"].update(model=config.model, backend="vllm", backend_version="current", estimation_mode="fpm_learned")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
            kv_cache={"block_size": 16},
            timing={
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / f"{role}.json", role)),
                        "adaptation": "frozen",
                    }
                }
            },
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    # A receiving SDK client can omit learned timing roots: its artifact owns
    # timing, while capacity uses the cached request policy and local hardware.
    args = deepcopy(spec.backend_deployment.agg_engine_args)
    args["timing_model"]["config"]["systems_paths"] = []
    if identity_bound:
        identity_config = dict(args["timing_model"]["config"])
        for name in ("gpu_memory_utilization", "cuda_graph_reserved_bytes"):
            identity_config.pop(name, None)
        path = tmp_path / "aggregated.json"
        forest = json.loads(path.read_text())
        forest["metadata"] = {"identity": res.RustForwardPassPerfModel.learned_identity(identity_config)}
        assert forest["metadata"]["identity"]["backend_version"] == "current"
        path.write_text(json.dumps(forest))
        # Recompile after binding so the canonical source digest names the
        # final artifact, rather than the unbound bootstrap forest.
        spec = prediction_to_replay_spec(_alias_prediction(raw))
        args = deepcopy(spec.backend_deployment.agg_engine_args)
        args["timing_model"]["config"]["systems_paths"] = []
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, agg_engine_args=args))
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("learned capacity must not compose operation tables"),
    )
    wire = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=True)
    if nested:
        rank = deepcopy(wire["spec"]["engine"]["rank"])
        rank.pop("num_gpu_blocks", None)
        timing = rank["timing_model"]["config"]
        timing.pop("capacity_backend_version", None)
        timing["systems_paths"] = []
        spec = replace(spec, backend_deployment=replace(spec.backend_deployment, agg_engine_args={"rank": rank}))
        wire = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    timing = rank["timing_model"]["config"]
    assert timing["backend_version"] == "current"
    assert timing["capacity_backend_version"] == "1.0"
    # Hardware expansion must not become the authored alias policy. Both wire
    # forms retain rootless timing and resolve the explicit default dataset.
    assert timing["systems_paths"] == []
    if not nested:
        assert rank["num_gpu_blocks"] > 0
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


def test_fixed_prefill_with_unknown_snapshot_uses_ordinary_alias_capacity(native_dataset, tmp_path, monkeypatch):
    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _planner_request, _synthetic_alias_snapshot

    _, systems, config = native_dataset
    snapshot = _synthetic_alias_snapshot(tmp_path, config.model, "decode", "unknown", backend="vllm")
    raw = _planner_request(snapshot)
    raw["engine"].update(model=config.model, backend_version="current", systems_paths=[str(systems)])
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1}
    raw["engine"]["workers"]["prefill"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    raw["engine"]["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    aliased = prediction_to_replay_spec(_alias_prediction(raw))
    raw["engine"]["backend_version"] = "1.0"
    literal = prediction_to_replay_spec(_alias_prediction(raw))
    assert (
        aliased.backend_deployment.prefill_engine_args["num_gpu_blocks"]
        == literal.backend_deployment.prefill_engine_args["num_gpu_blocks"]
        > 0
    )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        actual, expected = runner.run(aliased), runner.run(literal)
    finally:
        runner.close()
    assert actual.metrics["completed_requests"] == expected.metrics["completed_requests"] == 8
    assert actual.metrics["mean_ttft_ms"] == expected.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
def test_packed_op_level_alias_request_saves_concrete_identity_and_replays(
    native_dataset, tmp_path, monkeypatch, alias
):
    import aisim_core
    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _planner_request, _synthetic_alias_snapshot

    _, systems, config = native_dataset
    (systems / "query_versions.yaml").write_text("defaults: {vllm: {current: '1.0', previous: '1.0'}}\n")
    # Even the direct native constructor resolves the authored alias before
    # saving provenance. Exercise the actual writer, without editing manifests.
    payload = {**config.to_dict(), "backend_version": alias, "kv_block_size": 16}
    native = res.RustForwardPassPerfModel(aisim_core.RustForwardPassPerfModel.best_available(json.dumps(payload)))
    snapshot = tmp_path / "packed-alias"
    try:
        native.save_state_snapshot(snapshot, include_perf_db=True)
    finally:
        native.close()
    assert json.loads((snapshot / "config.json").read_text())["backend_version"] == "1.0"
    decode = _synthetic_alias_snapshot(tmp_path, config.model, "decode", "1.0", backend="vllm")
    raw = _planner_request(decode)
    raw["engine"].update(model=config.model, backend_version=alias, systems_paths=[str(systems)])
    raw["engine"]["workers"]["prefill"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}}
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
