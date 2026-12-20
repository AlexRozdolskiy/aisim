# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""aisim-e2e/v1: InferenceX and developer fixtures share one evaluator loader."""

import gzip
import hashlib
import json
from dataclasses import replace

import pyarrow.parquet as pq
import pytest

from aisim_core.data import check_dataset, check_manifest
from aisim_core.data.e2e import (
    LOG_CAP_BYTES,
    E2eManifestBody,
    MetricRow,
    ProvenanceFile,
    ProvenanceInfo,
    Setting,
    SnapshotAcquisition,
    SnapshotMember,
    aiperf_to_configuration,
    evaluation_points,
    inferencex_to_configurations,
    load_e2e,
    make_metric,
    public_release_problems,
    read_provenance,
    read_raw_record,
    read_snapshot,
    redact,
    store_provenance,
    throughput_per_device,
    to_canonical,
    write_configuration,
    write_snapshot,
)
from aisim_core.data.loaders import LoaderError
from aisim_core.data.parquet import read_parquet_schema_id

pytestmark = pytest.mark.unit


def _infx_record(**over):
    # Same shape as the InferenceX cache fixture in tests/test_e2e_hf_measurements.py.
    rec = dict(
        model="test-model",
        hardware="h100_sxm",
        framework="vllm",
        precision="fp8",
        spec_method="none",
        disagg=False,
        is_multinode=False,
        prefill_tp=1,
        prefill_ep=1,
        prefill_dp_attention=False,
        prefill_num_workers=0,
        decode_tp=8,
        decode_ep=1,
        decode_dp_attention=False,
        decode_num_workers=1,
        num_prefill_gpu=0,
        num_decode_gpu=8,
        id=123,
        date="2026-10-17",
        isl=1024,
        osl=128,
        conc=32,
        metrics={
            "mean_ttft": 0.1,
            "median_ttft": 0.09,
            "p99_ttft": 0.3,
            "mean_tpot": 0.01,
            "median_tpot": 0.0,
            "mean_e2el": 1.5,
            "tput_per_gpu": 1200.0,
            "output_tput_per_gpu": 150.0,
            "mean_intvty": 100.0,
            "weird_metric": 7,
        },
        image="test-image",
        benchmark_type="single_turn",
        run_url="https://github.com/SemiAnalysisAI/InferenceX/actions/runs/987/attempts/2",
    )
    rec.update(over)
    return rec


def _dev_body():
    return E2eManifestBody(
        origin="self-collected",
        model_id="test-model",
        deployment="aggregated",
        hardware="h100_sxm",
        framework="vllm",
        framework_version="0.11.0",
        parallelism={"aggregated": {"tp": 8, "ep": 1}},
        parallelism_complete=True,
        precision={"weights": "fp8"},
        settings={"max_num_seqs": Setting(value=256, authority="observed")},
        source_kind="developer",
    )


def _aiperf_summary(**over):
    s = {
        "is_complete": True,
        "was_cancelled": False,
        "request_count": {"avg": 2},
        "error_request_count": {"avg": 0},
        "time_to_first_token": {"unit": "ms", "avg": 100.0, "p50": 90.0, "p90": 150.0, "p99": 300.0},
        "inter_token_latency": {"unit": "ms", "avg": 10.0, "p50": 9.0, "p90": 14.0},
        "request_latency": {"unit": "seconds", "avg": 1.5, "p50": 1.4, "p90": 2.0},
        "output_token_throughput": {"unit": "tokens/second", "avg": 9600.0},
    }
    s.update(over)
    return s


def _aiperf_records():
    return [
        {
            "request_id": i,
            "error": None,
            "metrics": {
                "input_sequence_length": {"value": 1024, "unit": "tokens"},
                "output_sequence_length": {"value": 128, "unit": "tokens"},
                "time_to_first_token": {"value": 0.1, "unit": "seconds"},
                "inter_token_latency": {"value": 10, "unit": "ms"},
            },
        }
        for i in range(2)
    ]


def _dev_config(**kw):
    return aiperf_to_configuration(
        _aiperf_summary(), _aiperf_records(), _dev_body(), observation_id="dev:1", device_count=8, **kw
    )


def _index_configuration(root, path):
    from tests.unit.data.test_fetch import _artifact_json

    manifest = json.loads((root / path).read_bytes())
    index = {
        "schema_version": "aisim-category-index/v1",
        "category": "e2e",
        "entries": [
            {
                **{k: manifest[k] for k in ("configuration_id", "identity", "purpose")},
                "manifest": _artifact_json("manifest", path, (root / path).read_bytes(), format="json"),
            }
        ],
    }
    (root / "catalog").mkdir(exist_ok=True)
    (root / "catalog/e2e.json").write_text(json.dumps(index))
    dataset = {
        "schema_version": "aisim-dataset-index/v1",
        "dataset_id": "org/e2e",
        "categories": {
            "e2e": {
                "root": "data",
                "layout": "category",
                "index": _artifact_json(
                    "e2e-index", "catalog/e2e.json", (root / "catalog/e2e.json").read_bytes(), format="json"
                ),
            }
        },
    }
    (root / "catalog/dataset.json").write_text(json.dumps(dataset))


def test_check_dataset_dispatches_e2e_and_checks_the_protocol(tmp_path):
    path = write_configuration(tmp_path, _dev_config())
    _index_configuration(tmp_path, path)
    assert check_dataset(tmp_path).categories.keys() == {"e2e"}
    manifest = json.loads((tmp_path / path).read_bytes())
    manifest["provenance"]["e2e"]["hardware"] = "b200_sxm"
    (tmp_path / path).write_text(json.dumps(manifest))
    _index_configuration(tmp_path, path)
    with pytest.raises(LoaderError, match="body disagrees with the envelope"):
        check_dataset(tmp_path)


def test_check_dataset_checks_e2e_catalog_identity(tmp_path):
    path = write_configuration(tmp_path, _dev_config())
    _index_configuration(tmp_path, path)
    from tests.unit.data.test_fetch import _artifact_json

    index = json.loads((tmp_path / "catalog/e2e.json").read_bytes())
    index["entries"][0]["identity"]["hardware"] = "b200_sxm"
    (tmp_path / "catalog/e2e.json").write_text(json.dumps(index))
    dataset = json.loads((tmp_path / "catalog/dataset.json").read_bytes())
    dataset["categories"]["e2e"]["index"] = _artifact_json(
        "e2e-index", "catalog/e2e.json", (tmp_path / "catalog/e2e.json").read_bytes(), format="json"
    )
    (tmp_path / "catalog/dataset.json").write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match="catalog and manifest identity mismatch"):
        check_dataset(tmp_path)


# ---------------------------------------------------------------- metrics


def test_missing_is_never_zero():
    assert make_metric("o", "ttft", "mean", None, "s").status == "missing"
    zero = make_metric("o", "ttft", "mean", 0, "s")
    assert zero.status == "valid" and zero.value == 0.0
    for bad in (float("nan"), float("inf"), -1.0, True, "1"):
        row = make_metric("o", "ttft", "mean", bad, "s")
        assert row.status == "invalid" and row.value is None
    with pytest.raises(ValueError):
        MetricRow(observation_id="o", metric="ttft", statistic="mean", unit="ms", status="missing", value=0.0)
    with pytest.raises(ValueError):
        MetricRow(observation_id="o", metric="ttft", statistic="mean", unit="ms", status="valid")


def test_unit_conversions():
    assert to_canonical(0.25, "s", "ms") == 250.0
    assert to_canonical(250, "milliseconds", "ms") == 250
    assert to_canonical(500, "us", "ms") == pytest.approx(0.5)
    assert to_canonical(3, "tok/s", "tokens/s") == 3
    with pytest.raises(ValueError):
        to_canonical(1, "furlongs", "ms")
    with pytest.raises(ValueError):
        to_canonical(1, "tokens/s", "ms")
    row = make_metric("o", "ttft", "p90", 0.2, "s")
    assert (row.value, row.unit, row.source_value, row.source_unit) == (200.0, "ms", 0.2, "s")


def test_per_device_throughput_is_explicit():
    per = make_metric("o", "output_throughput", "value", 150.0, "tokens/s", normalization="per_device", device_count=8)
    total = make_metric("o", "output_throughput", "value", 1200.0, "tokens/s", normalization="total", device_count=8)
    assert throughput_per_device(per) == 150.0 and throughput_per_device(total) == 150.0
    unknown = total.model_copy(update={"device_count": None})
    with pytest.raises(ValueError, match="device_count"):
        throughput_per_device(unknown)
    with pytest.raises(ValueError):
        throughput_per_device(make_metric("o", "ttft", "mean", 1, "ms"))


# ---------------------------------------------------------------- round trip through one loader


def test_inferencex_and_developer_share_the_evaluator_loader(tmp_path):
    (infx,) = inferencex_to_configurations([_infx_record()])
    dev = _dev_config(log=b"server log\n" * 10, log_redacted=True)
    points = {}
    for name, cfg in (("infx", infx), ("dev", dev)):
        path = write_configuration(tmp_path, cfg)
        check = load_e2e(tmp_path, path, config=None)
        assert check.manifest.category == "e2e" and check.manifest.configuration_id == cfg.body.configuration_id()
        (point,) = evaluation_points(check)
        points[name] = point
        for artifact in check.manifest.artifacts:
            if artifact.format == "parquet":
                assert read_parquet_schema_id(tmp_path / artifact.path) == artifact.artifact_schema
                assert pq.ParquetFile(tmp_path / artifact.path).metadata.row_group(0).column(0).compression == "ZSTD"
    i, d = points["infx"], points["dev"]
    # Canonical units regardless of source: seconds and ms both become ms.
    assert i.metrics[("ttft", "mean")] == pytest.approx(100.0) and d.metrics[("ttft", "mean")] == pytest.approx(100.0)
    assert i.metrics[("e2el", "mean")] == pytest.approx(1500.0) and d.metrics[("e2el", "mean")] == pytest.approx(1500.0)
    assert d.metrics[("ttft", "p90")] == 150.0
    assert ("ttft", "p90") in i.unavailable  # InferenceX did not report P90
    assert ("itl", "mean") in d.unavailable  # AIPerf has no separate ITL
    assert (
        i.per_device_throughput["output_throughput"] == 150.0 and d.per_device_throughput["output_throughput"] == 1200.0
    )
    assert i.per_device_throughput["total_throughput"] == 1200.0
    assert set(i.__dataclass_fields__) == set(d.__dataclass_fields__)


def test_inferencex_metrics_every_statistic_zero_vs_missing(tmp_path):
    (cfg,) = inferencex_to_configurations([_infx_record()])
    path = write_configuration(tmp_path, cfg)
    ds = load_e2e(tmp_path, path)
    by_key = {(m.metric, m.statistic): m for m in ds.metrics}
    assert by_key[("ttft", "p99")].value == pytest.approx(300.0)  # extra statistic stored
    assert by_key[("tpot", "median")].status == "valid" and by_key[("tpot", "median")].value == 0.0
    assert by_key[("itl", "mean")].status == "missing" and by_key[("itl", "mean")].value is None
    for metric in ("ttft", "tpot", "itl", "e2el"):
        for stat in ("mean", "median", "p90"):
            assert (metric, stat) in by_key
    assert by_key[("output_throughput", "value")].normalization == "per_device"
    assert by_key[("output_throughput", "value")].device_count == 8
    assert by_key[("interactivity", "mean")].normalization == "per_user"
    # Unmapped metrics are not invented; they stay in the raw artifact and are noted verbatim.
    assert ds.body.source_fields["unmapped_metrics"] == ["weird_metric"]
    raw = read_raw_record(tmp_path, ds, ds.observations[0].observation_id)
    assert b"weird_metric" in raw
    assert json.loads(ds.observations[0].unmapped_metrics_json) == {"weird_metric": 7}  # typed, verbatim
    assert ds.body.dp_attention == {"decode": False, "prefill": False}  # booleans never become degrees


def test_inferencex_disaggregated_groups_and_identity():
    configs = inferencex_to_configurations(
        [
            _infx_record(),
            _infx_record(id=124, conc=64),
            _infx_record(id=125, disagg=True, prefill_tp=4, prefill_ep=2, prefill_num_workers=1, num_prefill_gpu=4),
        ]
    )
    assert sorted(len(c.observations) for c in configs) == [1, 2]
    dis = next(c for c in configs if c.body.deployment == "disaggregated")
    assert dis.body.parallelism == {"decode": {"tp": 8}, "prefill": {"tp": 4, "ep": 2}}
    assert dis.observations[0].device_count == 12
    assert dis.body.configuration_id() != next(c for c in configs if c is not dis).body.configuration_id()


def test_open_settings_do_not_change_identity():
    base = _dev_body()
    more = base.model_copy(update={"settings": {**base.settings, "new_flag": Setting(value=True, authority="unknown")}})
    assert base.configuration_id() == more.configuration_id()
    other = base.model_copy(update={"parallelism": {"aggregated": {"tp": 4}}})
    assert base.configuration_id() != other.configuration_id()


def test_requests_table_and_developer_observation(tmp_path):
    cfg = _dev_config()
    ds = load_e2e(tmp_path, write_configuration(tmp_path, cfg))
    assert len(ds.requests) == 2 and ds.requests[0].ttft_ms == pytest.approx(100.0)
    assert ds.requests[0].itl_ms is None  # not measured is null, not zero
    obs = ds.observations[0]
    assert (obs.input_tokens, obs.output_tokens, obs.requests_total, obs.outcome) == (1024, 128, 2, "complete")
    assert check_manifest is not None


def test_aiperf_per_user_throughput_unit_spelling_converts():
    summary = _aiperf_summary(output_token_throughput_per_user={"unit": "tokens/sec/user", "avg": 42.0})
    cfg = aiperf_to_configuration(summary, _aiperf_records(), _dev_body(), observation_id="dev:1", device_count=8)
    row = next(m for m in cfg.metrics if m.metric == "interactivity" and m.statistic == "mean")
    assert (row.status, row.value, row.unit) == ("valid", 42.0, "tokens/s/user")


@pytest.mark.parametrize("observer", ["client", None])
@pytest.mark.parametrize("reverse", [False, True])
def test_distinct_aiperf_throughput_statistics_reach_the_evaluator(tmp_path, observer, reverse):
    import dataclasses

    summary = _aiperf_summary(output_token_throughput={"unit": "tokens/second", "avg": 9600.0, "p50": 9000.0})
    cfg = aiperf_to_configuration(summary, _aiperf_records(), _dev_body(), observation_id="dev:1", device_count=8)
    dataset = load_e2e(tmp_path, write_configuration(tmp_path, cfg))
    if reverse:
        dataset = dataclasses.replace(dataset, metrics=list(reversed(dataset.metrics)))
    (point,) = evaluation_points(dataset, observer=observer)
    # Mean and median are different statistics of one observer: both survive, keyed by statistic.
    assert point.metrics[("output_throughput:total", "mean")] == 9600.0
    assert point.metrics[("output_throughput:total", "median")] == 9000.0
    # The per-device value is the documented summary (``value``, else ``mean``): 9600 tokens/s over 8 devices.
    assert point.per_device_throughput == {"output_throughput": 1200.0}


@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_per_device_sources_of_one_statistic_are_rejected_beside_other_statistics(tmp_path, reverse):
    import dataclasses

    dataset = load_e2e(tmp_path, write_configuration(tmp_path, _dev_config()))
    rows = [
        make_metric("dev:1", "output_throughput", "mean", 800.0, "tokens/s", normalization="total", device_count=8),
        make_metric("dev:1", "output_throughput", "median", 790.0, "tokens/s", normalization="total", device_count=8),
        make_metric("dev:1", "output_throughput", "mean", 120.0, "tokens/s", normalization="per_device"),
    ]
    ordered = rows[::-1] if reverse else rows
    with pytest.raises(ValueError, match="ambiguous per-device throughput for output_throughput"):
        evaluation_points(dataclasses.replace(dataset, metrics=ordered))
    # Without the conflicting per-device mean only distinct statistics remain, which is accepted.
    kept = [row for row in ordered if row.normalization == "total"]
    (point,) = evaluation_points(dataclasses.replace(dataset, metrics=kept))
    assert point.per_device_throughput == {"output_throughput": 100.0}


def test_loader_rejects_tamper_and_wrong_schema(tmp_path):
    cfg = _dev_config()
    path = write_configuration(tmp_path, cfg)
    table = next(tmp_path.rglob("metrics.parquet"))
    table.write_bytes(table.read_bytes() + b"x")
    with pytest.raises(ValueError):
        load_e2e(tmp_path, path)


# ---------------------------------------------------------------- provenance


def test_provenance_cap_redaction_and_hash_link(tmp_path):
    big = b"A" * 100 + b"x" * (LOG_CAP_BYTES + 10) + b"Z" * 100
    artifact, info = store_provenance(tmp_path, "d", ProvenanceFile("log", big, "o"))
    assert info.truncated and info.tier == 3 and info.full_bytes == len(big)
    assert info.full_sha256 != artifact.sha256
    kept = read_provenance(tmp_path, artifact)
    assert kept.startswith(b"AAAA") and kept.endswith(b"ZZZZ") and len(kept) < len(big)
    small, small_info = store_provenance(tmp_path, "d", ProvenanceFile("log", b"hello", "o", name="s"))
    assert not small_info.truncated and gzip.decompress((tmp_path / small.path).read_bytes()) == b"hello"
    with pytest.raises(ValueError, match="never truncated"):
        store_provenance(tmp_path, "d", ProvenanceFile("raw-output", b"x" * 11, "o", cap_bytes=10))
    assert b"hf_" not in redact(b"token=hf_" + b"a" * 30)
    body = _dev_body().model_copy(update={"provenance_artifacts": [info]})
    assert public_release_problems(body) == [f"unredacted tier-3 artifact: {info.artifact_id}"]


def test_provenance_manifest_mismatch_detected(tmp_path):
    cfg = _dev_config(log=b"log")
    path = write_configuration(tmp_path, cfg)
    ds = load_e2e(tmp_path, path)
    assert ds.observations[0].log_artifact_id in {p.artifact_id for p in ds.body.provenance_artifacts}


# ---------------------------------------------------------------- snapshot


@pytest.mark.parametrize("document", ["catalog", "manifest"])
@pytest.mark.parametrize("malformed", ["duplicate", "oversized"])
def test_snapshot_binding_checks_only_required_documents(tmp_path, document, malformed):
    from aisim_core.data.hygiene import CandidatePolicy, DuplicateJsonKeyError

    catalog = tmp_path / "catalog/dataset.json"
    catalog.parent.mkdir()
    logical = "data/old/manifest.json"
    canonical = "data/e2e/local/manifest.json"
    path = catalog if document == "catalog" else tmp_path / canonical
    path.parent.mkdir(parents=True, exist_ok=True)
    if malformed == "duplicate":
        path.write_text('{"categories": {}, "categories": {}}')
    else:
        path.write_bytes(b"{}" + b" " * (CandidatePolicy().max_json_bytes - 1))
    observation = _dev_config().observations[0]
    member = SnapshotMember.from_observation(observation, logical if document == "catalog" else canonical)
    kwargs = {"source_scope": {"kind": "test"}, "selection_policy": "all", "completeness": "complete"}
    if malformed == "duplicate":
        with pytest.raises(DuplicateJsonKeyError):
            write_snapshot(tmp_path, "invalid.json", [member], **kwargs)
    else:
        with pytest.raises(ValueError, match="byte limit"):
            write_snapshot(tmp_path, "invalid.json", [member], **kwargs)
    assert not (tmp_path / "invalid.json").exists()
    external = member.model_copy(update={"manifest_path": "data/e2e/external/manifest.json"})
    write_snapshot(tmp_path, "external.json", [external], **kwargs)
    assert read_snapshot(tmp_path, "external.json")[1] == [external]


def test_snapshot_round_trip_and_tamper(tmp_path):
    members = [
        SnapshotMember(
            configuration_id="cfg-" + "a" * 64, observation_id="o2", record_sha256="b" * 64, manifest_path="m"
        ),
        SnapshotMember(
            configuration_id="cfg-" + "a" * 64, observation_id="o1", record_sha256="c" * 64, manifest_path="m"
        ),
    ]
    snap = write_snapshot(
        tmp_path,
        "snap.json",
        members,
        source_scope={"kind": "api-current-model-view"},
        selection_policy="p",
        completeness="complete",
        acquisition=[SnapshotAcquisition(observation_id="o1", source_uri="https://x")],
    )
    got, rows = read_snapshot(tmp_path, "snap.json")
    assert got == snap and [r.observation_id for r in rows] == ["o1", "o2"]
    data = (tmp_path / "snap.json").read_text().replace('"complete"', '"partial"')
    (tmp_path / "snap.json").write_text(data)
    assert read_snapshot(tmp_path, "snap.json")[0].completeness == "partial"
    (tmp_path / "snap.json").write_text(data.replace(snap.snapshot_id, "0" * 64))
    with pytest.raises(ValueError, match="snapshot ID"):
        read_snapshot(tmp_path, "snap.json")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((1, 1.5), [1.0, 1.5]),
        (({"a": 1}, {"b": 2}), [{"a": 1, "b": None}, {"a": None, "b": 2}]),
    ],
)
def test_snapshot_id_uses_persisted_member_extensions(tmp_path, values, expected):
    from aisim_core.data.e2e import snapshot_id, verify_snapshot_members

    first = _dev_config()
    second = aiperf_to_configuration(
        _aiperf_summary(), _aiperf_records(), first.body, observation_id="dev:second", device_count=8
    )
    cfg = replace(
        first,
        observations=[*first.observations, *second.observations],
        metrics=[*first.metrics, *second.metrics],
        requests=[*first.requests, *second.requests],
    )
    path = write_configuration(tmp_path, cfg)
    rows = sorted(load_e2e(tmp_path, path).observations, key=lambda o: o.observation_id)
    members = [
        SnapshotMember.from_observation(row, path).model_copy(update={"source_extension": value})
        for row, value in zip(rows, values, strict=True)
    ]
    members[0] = members[0].model_copy(update={"label": "original"})
    snapshot = write_snapshot(
        tmp_path, "snap.json", members, source_scope={}, selection_policy="all", completeness="complete"
    )
    loaded, stored = read_snapshot(tmp_path, "snap.json")
    assert loaded.snapshot_id == snapshot.snapshot_id == snapshot_id(stored, {}, "all")
    assert [m.source_extension for m in stored] == expected
    assert [m.label for m in stored] == ["original", None]
    assert [m.observation_sha256 for m in stored] == [row.observation_sha256 for row in rows]
    verify_snapshot_members(tmp_path, stored)
    changed = stored[0].model_copy(update={"label": "updated"})
    assert snapshot_id([changed, stored[1]], {}, "all") != snapshot.snapshot_id


def test_loader_refuses_foreign_table_schema(tmp_path):
    from aisim_core.data.loaders import E2eLoader

    path = write_configuration(tmp_path, _dev_config())
    with pytest.raises(LoaderError, match="unsupported table schema"):
        E2eLoader(accepted_schemas=("aisim-e2e-requests/v1",)).load(tmp_path, path)


# ---------------------------------------------------------------- review regressions


def _snapshot_args(observation):
    member = SnapshotMember(
        configuration_id="cfg-" + "a" * 64, observation_id=observation, record_sha256="b" * 64, manifest_path="m"
    )
    return [member], {"source_scope": {"kind": "k"}, "selection_policy": "p", "completeness": "complete"}


def test_sibling_snapshots_in_one_directory_stay_readable(tmp_path):
    (tmp_path / "snapshots").mkdir()
    for name, observation in (("a", "o1"), ("b", "o2")):
        members, kwargs = _snapshot_args(observation)
        write_snapshot(
            tmp_path,
            f"snapshots/{name}.json",
            members,
            acquisition=[SnapshotAcquisition(observation_id=observation, source_uri="https://x")],
            **kwargs,
        )
    assert [m.observation_id for m in read_snapshot(tmp_path, "snapshots/a.json")[1]] == ["o1"]
    assert [m.observation_id for m in read_snapshot(tmp_path, "snapshots/b.json")[1]] == ["o2"]


def test_snapshot_configuration_count_is_verified(tmp_path):
    members, kwargs = _snapshot_args("o1")
    write_snapshot(tmp_path, "snap.json", members, **kwargs)
    document = json.loads((tmp_path / "snap.json").read_text())
    document["counts"]["configurations"] = 2
    (tmp_path / "snap.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="configuration count"):
        read_snapshot(tmp_path, "snap.json")


def test_a_failed_replacement_leaves_the_existing_configuration_readable(tmp_path):
    import dataclasses

    cfg = _dev_config()
    path = write_configuration(tmp_path, cfg)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    changed = [cfg.metrics[0].model_copy(update={"value": 12345.0}), *cfg.metrics[1:]]
    oversize = ProvenanceFile("raw-output", b"x" * 11, "dev:1", cap_bytes=10)
    with pytest.raises(ValueError, match="never truncated"):
        write_configuration(tmp_path, dataclasses.replace(cfg, metrics=changed, provenance=[oversize]))
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before  # nothing staged is left either
    assert len(load_e2e(tmp_path, path).metrics) == len(cfg.metrics)


def test_two_tables_for_one_schema_are_rejected(tmp_path):
    path = write_configuration(tmp_path, _dev_config())
    manifest = json.loads((tmp_path / path).read_text())
    table = next(a for a in manifest["artifacts"] if a["schema"] == "aisim-e2e-metrics/v1")
    copy = {**table, "artifact_id": "metrics-2", "path": table["path"].replace("metrics.parquet", "metrics-2.parquet")}
    (tmp_path / copy["path"]).write_bytes((tmp_path / table["path"]).read_bytes())
    manifest["artifacts"].append(copy)
    (tmp_path / path).write_text(json.dumps(manifest))
    with pytest.raises(LoaderError, match="one table per schema"):
        load_e2e(tmp_path, path)


@pytest.mark.parametrize("client_first", [True, False])
def test_client_and_server_timings_never_mix_in_an_evaluation_point(tmp_path, client_first):
    import dataclasses

    ds = load_e2e(tmp_path, write_configuration(tmp_path, _dev_config()))
    rows = [m for m in ds.metrics if (m.metric, m.statistic) != ("ttft", "mean")]
    pair = [
        make_metric("dev:1", "ttft", "mean", value, "ms", observer=who)
        for who, value in (("client", 200.0), ("server", 20.0))
    ]
    both = dataclasses.replace(ds, metrics=[*rows, *(pair if client_first else pair[::-1])])
    with pytest.raises(ValueError, match="select one with observer"):
        evaluation_points(both)
    for who, expected in (("client", 200.0), ("server", 20.0)):
        (point,) = evaluation_points(both, observer=who)
        assert point.metrics[("ttft", "mean")] == expected and point.observers[("ttft", "mean")] == who


def test_series_phase_spelling_is_checked(tmp_path):
    from aisim_core.data.e2e import SeriesRow, name_findings_for

    ds = load_e2e(tmp_path, write_configuration(tmp_path, _dev_config()))
    series = [SeriesRow(observation_id="dev:1", metric="running_requests", start_ms=0.0, end_ms=1.0, phase="profiling")]
    findings = name_findings_for(ds.body, ds.observations, ds.metrics, ds.requests, series)
    assert [(f.kind, f.location, f.canonical) for f in findings] == [("phase", "series[0].phase", "profile")]


def test_aiperf_request_count_is_the_successful_requests(tmp_path):
    summary = _aiperf_summary(request_count={"avg": 8}, error_request_count={"avg": 2})
    cfg = aiperf_to_configuration(summary, _aiperf_records(), _dev_body(), observation_id="dev:1", device_count=8)
    ds = load_e2e(tmp_path, write_configuration(tmp_path, cfg))
    obs = ds.observations[0]
    assert (obs.requests_total, obs.requests_completed, obs.requests_failed) == (10, 8, 2)


def test_a_failure_while_publishing_restores_the_files_already_replaced(tmp_path, monkeypatch):
    import dataclasses

    from aisim_core.data import e2e as e2e_module

    cfg = _dev_config()
    path = write_configuration(tmp_path, cfg)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    changed = [cfg.metrics[0].model_copy(update={"value": 12345.0}), *cfg.metrics[1:]]
    real_replace = e2e_module.os.replace

    def fail_on_the_second_publish(src, dst):
        if str(dst).endswith("metrics.parquet") and ".previous" not in str(src):
            raise OSError("disk full")  # observations.parquet was already replaced when this fires
        return real_replace(src, dst)

    monkeypatch.setattr(e2e_module.os, "replace", fail_on_the_second_publish)
    new_observation = cfg.observations[0].model_copy(update={"input_tokens": 999})
    with pytest.raises(OSError, match="disk full"):
        write_configuration(tmp_path, dataclasses.replace(cfg, observations=[new_observation], metrics=changed))
    monkeypatch.setattr(e2e_module.os, "replace", real_replace)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert load_e2e(tmp_path, path).observations[0].input_tokens == cfg.observations[0].input_tokens


@pytest.mark.parametrize("client_first", [True, False])
def test_total_and_per_device_throughput_cannot_overwrite_the_same_output(tmp_path, client_first):
    import dataclasses

    ds = load_e2e(tmp_path, write_configuration(tmp_path, _dev_config()))
    pair = [
        make_metric(
            "dev:1",
            "output_throughput",
            "value",
            800.0,
            "tokens/s",
            normalization="total",
            device_count=8,
            observer="client",
        ),
        make_metric(
            "dev:1", "output_throughput", "value", 120.0, "tokens/s", normalization="per_device", observer="server"
        ),
    ]
    both = dataclasses.replace(ds, metrics=pair if client_first else pair[::-1])
    with pytest.raises(ValueError, match="ambiguous per-device throughput for output_throughput"):
        evaluation_points(both)
    for observer, expected in [("client", 100.0), ("server", 120.0)]:
        (point,) = evaluation_points(both, observer=observer)
        assert point.per_device_throughput["output_throughput"] == expected


def test_a_rejected_snapshot_replacement_leaves_the_existing_snapshot_readable(tmp_path):
    members, kwargs = _snapshot_args("o1")
    write_snapshot(tmp_path, "baseline.json", members, **kwargs)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    other, kwargs = _snapshot_args("o2")
    with pytest.raises(ValueError):
        write_snapshot(tmp_path, "baseline.json", other, **{**kwargs, "selection_policy": ""})
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert [m.observation_id for m in read_snapshot(tmp_path, "baseline.json")[1]] == ["o1"]


def test_a_registered_metric_must_be_stored_in_its_canonical_unit():
    with pytest.raises(ValueError, match="must be stored in 'ms'"):
        MetricRow(observation_id="o", metric="ttft", statistic="mean", unit="s", status="valid", value=1.0)
    row = MetricRow(observation_id="o", metric="x_custom", statistic="mean", unit="whatever", status="valid", value=1.0)
    assert row.unit == "whatever"  # extension metrics keep their own unit


def test_the_inferencex_transfer_backend_is_part_of_the_configuration_identity():
    configs = inferencex_to_configurations(
        [
            _infx_record(id=1, framework="sglang"),
            _infx_record(id=2, framework="mori-sglang"),
            _infx_record(id=3, framework="mori-sglang", conc=64),  # run telemetry only: merges with id 2
        ]
    )
    assert sorted(len(c.observations) for c in configs) == [1, 2]
    plain = next(c for c in configs if len(c.observations) == 1)
    mori = next(c for c in configs if len(c.observations) == 2)
    assert plain.body.framework == mori.body.framework == "sglang"
    assert mori.body.identity_settings["kv_transfer_backend"] == "mori"
    assert plain.body.configuration_id() != mori.body.configuration_id()


def test_rejected_replacements_leave_the_previous_configuration_loadable(tmp_path):
    import dataclasses

    cfg = _dev_config()
    path = write_configuration(tmp_path, cfg)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    changed = [cfg.metrics[0].model_copy(update={"value": 12345.0}), *cfg.metrics[1:]]
    observation = cfg.observations[0]
    duplicated = dataclasses.replace(cfg, metrics=changed, observations=[observation, observation])
    with pytest.raises(ValueError, match="duplicate observation_id"):
        write_configuration(tmp_path, duplicated)
    dangling = observation.model_copy(update={"raw_artifact_id": "raw-output:missing"})
    with pytest.raises(ValueError, match="references unknown artifact raw-output:missing"):
        write_configuration(tmp_path, dataclasses.replace(cfg, metrics=changed, observations=[dangling]))
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert len(load_e2e(tmp_path, path).metrics) == len(cfg.metrics)


@pytest.mark.parametrize("client_first", [True, False])
def test_rows_that_differ_only_in_normalization_collide_on_the_returned_key(tmp_path, client_first):
    import dataclasses

    ds = load_e2e(tmp_path, write_configuration(tmp_path, _dev_config()))
    per_user = make_metric(
        "dev:1", "interactivity", "mean", 40.0, "tokens/s/user", normalization="per_user", observer="client"
    )
    plain = make_metric(
        "dev:1", "interactivity", "mean", 90.0, "tokens/s/user", normalization="none", observer="server"
    )
    both = dataclasses.replace(ds, metrics=[*ds.metrics, *([per_user, plain] if client_first else [plain, per_user])])
    with pytest.raises(ValueError, match="select one with observer"):
        evaluation_points(both)
    (client,) = evaluation_points(both, observer="client")
    (server,) = evaluation_points(both, observer="server")
    assert client.metrics[("interactivity", "mean")] == 40.0 and client.observers[("interactivity", "mean")] == "client"
    assert server.metrics[("interactivity", "mean")] == 90.0


def test_a_retained_provenance_entry_without_its_artifact_is_rejected_before_publishing(tmp_path):
    import dataclasses

    cfg = _dev_config()
    path = write_configuration(tmp_path, cfg)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    stale = ProvenanceInfo(
        artifact_id="raw-output:retired", observation_id="dev:1", kind="raw-output", redacted=True, truncated=False,
        full_sha256="0" * 64, full_bytes=1, stored_bytes=1, cap_bytes=1,
    )  # fmt: skip
    body = cfg.body.model_copy(update={"provenance_artifacts": [stale]})
    observation = cfg.observations[0].model_copy(
        update={"raw_artifact_id": None, "log_artifact_id": None, "evidence_refs": []}
    )
    replacement = dataclasses.replace(cfg, body=body, observations=[observation], provenance=[])
    with pytest.raises(ValueError, match="provenance artifacts and manifest body disagree"):
        write_configuration(tmp_path, replacement)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert len(load_e2e(tmp_path, path).metrics) == len(cfg.metrics)


def test_raw_output_and_log_with_the_same_name_have_distinct_verified_bytes(tmp_path):
    cfg = _dev_config()
    raw = b'{"record": 1}'
    cfg.provenance = [
        ProvenanceFile("raw-output", raw, "dev:1", name="same"),
        ProvenanceFile("log", b"log bytes", "dev:1", name="same"),
    ]
    cfg.observations = [
        cfg.observations[0].model_copy(
            update={
                "raw_artifact_id": "raw-output:same",
                "log_artifact_id": "log:same",
                "record_sha256": hashlib.sha256(raw).hexdigest(),
                "raw_record_sha256": hashlib.sha256(raw).hexdigest(),  # the raw check prefers this digest
                "evidence_refs": [],
            }
        )
    ]
    ds = load_e2e(tmp_path, write_configuration(tmp_path, cfg))
    assert read_raw_record(tmp_path, ds, "dev:1") == raw
    logs = [a for a in ds.manifest.artifacts if a.role == "log"]
    assert read_provenance(tmp_path, logs[0]) == b"log bytes"
    assert len({a.path for a in ds.manifest.artifacts}) == len(ds.manifest.artifacts)


def test_duplicate_provenance_destinations_leave_the_published_configuration_intact(tmp_path):
    cfg = _dev_config()
    path = write_configuration(tmp_path, cfg)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    duplicate = ProvenanceFile("log", b"new", "dev:1", name="same")
    with pytest.raises(FileExistsError):
        write_configuration(tmp_path, replace(cfg, provenance=[duplicate, duplicate]))
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert load_e2e(tmp_path, path).observations


@pytest.mark.parametrize(
    "destination", ["../escaped/snap.json", "/tmp/escaped-snapshot.json", "a/../snap.json", "a\\snap.json"]
)
def test_snapshot_paths_are_validated_before_any_table_write(tmp_path, monkeypatch, destination):
    from aisim_core.data import e2e as mod

    def no_write(*args, **kwargs):
        pytest.fail("invalid destination reached the table writer")

    monkeypatch.setattr(mod, "write_parquet", no_write)
    members, kwargs = _snapshot_args("o1")
    with pytest.raises(ValueError, match="repository-relative path"):
        write_snapshot(tmp_path / "dataset", destination, members, **kwargs)
    assert not (tmp_path / "dataset").exists()


@pytest.mark.parametrize("name", ["../escape", "../../escape", "/tmp/escape", "a\\escape"])
def test_provenance_names_are_validated_before_writing(tmp_path, name):
    with pytest.raises(ValueError, match="relative path"):
        store_provenance(tmp_path, "d", ProvenanceFile("log", b"bytes", name=name))
    assert not list(tmp_path.iterdir())


def test_provenance_directory_cannot_write_through_a_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        store_provenance(root, "linked", ProvenanceFile("log", b"bytes", name="a"))
    assert not list(outside.iterdir())


@pytest.mark.parametrize("reverse", [False, True])
def test_conflicting_per_device_throughput_never_depends_on_row_order(tmp_path, reverse):
    ds = load_e2e(tmp_path, write_configuration(tmp_path, _dev_config()))
    total = make_metric("dev:1", "output_throughput", "value", 800.0, "tokens/s", normalization="total", device_count=8)
    per_device = make_metric("dev:1", "output_throughput", "value", 110.0, "tokens/s", normalization="per_device")
    rows = [total, per_device]
    if reverse:
        rows.reverse()
    with pytest.raises(ValueError, match="ambiguous per-device throughput"):
        evaluation_points(replace(ds, metrics=rows))
    for row in rows:
        (point,) = evaluation_points(replace(ds, metrics=[row]))
        assert point.per_device_throughput["output_throughput"] == (100.0 if row == total else 110.0)
    # Several sources at the selected statistic are ambiguous even when they agree.
    equivalent = per_device.model_copy(update={"value": 100.0})
    with pytest.raises(ValueError, match="ambiguous per-device throughput"):
        evaluation_points(replace(ds, metrics=[total, equivalent]))


@pytest.mark.parametrize("reverse", [False, True])
def test_a_per_device_mean_never_competes_with_a_total_value(tmp_path, reverse):
    ds = load_e2e(tmp_path, write_configuration(tmp_path, _dev_config()))
    total = make_metric("dev:1", "output_throughput", "value", 800.0, "tokens/s", normalization="total", device_count=8)
    mean = make_metric("dev:1", "output_throughput", "mean", 110.0, "tokens/s", normalization="per_device")
    rows = [mean, total] if reverse else [total, mean]
    (point,) = evaluation_points(replace(ds, metrics=rows))
    assert point.per_device_throughput["output_throughput"] == 100.0  # statistic ``value`` first, whatever the order


def test_inferencex_manifest_keeps_only_public_run_facts(tmp_path):
    raw = _infx_record()
    run = {
        "run_attempt": 2,
        "head_sha": "a" * 40,
        "run_started_at": "2026-11-07T00:00:00Z",
        "status": "completed",
        "conclusion": "success",
        "html_url": raw["run_url"],
        "head_branch": "internal-host",
        "token": "private-credential",
        "container_digest": "sha256:secret",
    }
    (cfg,) = inferencex_to_configurations([raw], runs={raw["run_url"]: run})
    path = write_configuration(tmp_path, cfg)
    doc = (tmp_path / path).read_text()
    for secret in ("https://", "internal-host", "private-credential", "sha256:secret"):
        assert secret not in doc
    ds = load_e2e(tmp_path, path)
    assert ds.body.source_fields["producer_runs"] == {
        "SemiAnalysisAI/InferenceX#987/attempts/2": {
            k: v for k, v in run.items() if k in {"run_attempt", "head_sha", "run_started_at", "status", "conclusion"}
        }
        | {"github_run_id": "987"}
    }
    assert ds.observations[0].producer_attempt == 2


@pytest.mark.parametrize("tamper", [False, True])
def test_provenance_decompresses_only_the_payload_that_passed_verification(tmp_path, monkeypatch, tamper):
    from pathlib import Path

    artifact, _ = store_provenance(tmp_path, "logs", ProvenanceFile("log", b"verified log", name="run"))
    target = tmp_path / artifact.path
    if tamper:
        target.write_bytes(gzip.compress(b"bad bytes"))
        with pytest.raises(ValueError, match="integrity mismatch"):
            read_provenance(tmp_path, artifact)
        return
    real_read = Path.read_bytes
    reads = []

    def swap_after_read(self):
        payload = real_read(self)
        if self == target:
            reads.append(self)
            self.write_bytes(gzip.compress(b"unverified replacement"))
        return payload

    monkeypatch.setattr(Path, "read_bytes", swap_after_read)
    assert read_provenance(tmp_path, artifact) == b"verified log"
    assert reads == [target]


@pytest.mark.parametrize("bad", ["/absolute", "../escape", "a/../../escape", "a\\escape"])
def test_configuration_prefixes_and_provenance_names_are_preflighted(tmp_path, bad):
    root = tmp_path / "new"
    with pytest.raises(ValueError, match="relative path"):
        write_configuration(root, _dev_config(), prefix=bad)
    cfg = _dev_config()
    cfg.provenance.append(ProvenanceFile("log", b"log", name=bad))
    with pytest.raises(ValueError, match="relative path"):
        write_configuration(root, cfg)
    assert not root.exists()
    with pytest.raises(ValueError, match="relative path"):
        store_provenance(root, "safe", ProvenanceFile("log", b"log", name=bad))
    assert not root.exists()


def test_nested_writes_work_and_symlinked_destinations_cannot_escape(tmp_path):
    members, kwargs = _snapshot_args("o1")
    root = tmp_path / "root"
    write_snapshot(root, "nested/snap.json", members, **kwargs)
    assert read_snapshot(root, "nested/snap.json")[1] == members
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "linked").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        write_snapshot(root, "linked/snap.json", members, **kwargs)
    assert list(outside.iterdir()) == []
    cfg = _dev_config()
    cfg.provenance.append(ProvenanceFile("log", b"log", name="nested/log"))
    path = write_configuration(root, cfg, prefix="nested/data")
    assert load_e2e(root, path).observations


@pytest.mark.parametrize("reverse", [False, True])
def test_aiperf_distinct_throughput_statistics_reach_the_evaluator(tmp_path, reverse):
    summary = _aiperf_summary(output_token_throughput={"unit": "tokens/second", "avg": 9600.0, "p90": 11000.0})
    cfg = aiperf_to_configuration(summary, [], _dev_body(), observation_id="dev:1", device_count=8)
    if reverse:
        cfg.metrics.reverse()
    dataset = load_e2e(tmp_path, write_configuration(tmp_path, cfg))
    (point,) = evaluation_points(dataset)
    assert point.metrics[("output_throughput:total", "mean")] == 9600.0
    assert point.metrics[("output_throughput:total", "p90")] == 11000.0
    assert point.per_device_throughput == {"output_throughput": 1200.0}
    # Equal evaluator keys remain ambiguous, even for the same observer.
    throughput = next(row for row in dataset.metrics if row.metric == "output_throughput")
    dataset.metrics.append(throughput.model_copy())
    with pytest.raises(ValueError, match="reported by observers"):
        evaluation_points(dataset)


@pytest.mark.parametrize(
    "statistics,expected", [(["value", "mean", "p90"], 100.0), (["p90"], 300.0), (["p90", "p99"], ValueError)]
)
def test_per_device_projection_selects_a_representative_statistic(tmp_path, statistics, expected):
    cfg = _dev_config()
    values = {"value": 400.0, "mean": 800.0, "p90": 1200.0, "p99": 1600.0}
    cfg.metrics = [
        make_metric("dev:1", "output_throughput", stat, values[stat], "tokens/s", normalization="total", device_count=4)
        for stat in statistics
    ]
    dataset = load_e2e(tmp_path, write_configuration(tmp_path, cfg))
    if expected is ValueError:  # no value/mean and several others: nothing representative to pick
        with pytest.raises(ValueError, match="ambiguous per-device throughput"):
            evaluation_points(dataset)
        return
    (point,) = evaluation_points(dataset)
    assert point.metrics == {("output_throughput:total", stat): values[stat] for stat in statistics}
    assert point.per_device_throughput == {"output_throughput": expected}


def test_republishing_edited_requests_refreshes_the_snapshot_version(tmp_path):
    from aisim_core.data.e2e import snapshot_id

    cfg = _dev_config()

    def publish():
        manifest = write_configuration(tmp_path, cfg)
        loaded = load_e2e(tmp_path, manifest)
        observation = loaded.observations[0]
        snapshot = write_snapshot(
            tmp_path,
            "republish.json",
            [SnapshotMember.from_observation(observation, manifest)],
            source_scope={"kind": "test"},
            selection_policy="all",
            completeness="complete",
        )
        return loaded, snapshot

    first, initial = publish()
    unchanged, repeated = publish()
    assert first.requests[0].ttft_ms == unchanged.requests[0].ttft_ms == 100.0
    assert first.observations[0].observation_sha256 == cfg.observations[0].observation_sha256
    assert initial.snapshot_id == repeated.snapshot_id
    cfg.requests[0].ttft_ms = 200.0
    edited, corrected = publish()
    assert edited.requests[0].ttft_ms == 200.0
    assert edited.observations[0].record_sha256 == first.observations[0].record_sha256
    assert corrected.snapshot_id != initial.snapshot_id
    assert cfg.observations[0].observation_sha256 == first.observations[0].observation_sha256
    # An explicitly refreshed version is retained on another identical publish.
    cfg.observations[0].observation_sha256 = edited.observations[0].observation_sha256
    refreshed, repeated = publish()
    assert refreshed.observations[0].observation_sha256 == edited.observations[0].observation_sha256
    assert repeated.snapshot_id == corrected.snapshot_id
    _, members = read_snapshot(tmp_path, "republish.json")
    assert snapshot_id(members, {"kind": "test"}, "all") == corrected.snapshot_id


def test_aiperf_request_corrections_version_snapshots_without_changing_raw_audit(tmp_path):
    import hashlib

    from aisim_core.data.e2e import _canonical, snapshot_id

    def convert(records):
        return aiperf_to_configuration(_aiperf_summary(), records, _dev_body(), observation_id="dev:1", device_count=8)

    before = convert(_aiperf_records())
    records = _aiperf_records()
    records[0]["metrics"]["time_to_first_token"]["value"] = 0.2
    after = convert(records)
    first, second = before.observations[0], after.observations[0]
    raw_digest = hashlib.sha256(_canonical(_aiperf_summary())).hexdigest()
    assert first.raw_record_sha256 == second.raw_record_sha256 == raw_digest
    assert first.record_sha256 != second.record_sha256 and first.observation_sha256 != second.observation_sha256
    ids = []
    for index, cfg in enumerate((before, after)):
        manifest = write_configuration(tmp_path, cfg)
        observation = cfg.observations[0]
        member = SnapshotMember(
            configuration_id=observation.configuration_id,
            observation_id=observation.observation_id,
            record_sha256=observation.record_sha256,
            manifest_path=manifest,
        )  # legacy callers are also bound to the persisted observation version
        snapshot = write_snapshot(
            tmp_path,
            f"snap-{index}.json",
            [member],
            source_scope={"kind": "test"},
            selection_policy="all",
            completeness="complete",
        )
        loaded = load_e2e(tmp_path, manifest)
        assert read_raw_record(tmp_path, loaded, "dev:1") == _canonical(_aiperf_summary())
        assert loaded.requests[0].ttft_ms == (100.0 if index == 0 else 200.0)
        _, members = read_snapshot(tmp_path, f"snap-{index}.json")
        assert members[0].observation_sha256 == observation.observation_sha256
        explicit = SnapshotMember.from_observation(observation, manifest)
        assert snapshot.snapshot_id == snapshot_id([explicit], {"kind": "test"}, "all")
        ids.append(snapshot.snapshot_id)
    assert ids[0] != ids[1]


def test_snapshot_verification_groups_interleaved_requests_in_persisted_order(tmp_path):
    from aisim_core.data.e2e import verify_snapshot_members

    first = _dev_config()
    second = aiperf_to_configuration(
        _aiperf_summary(), _aiperf_records(), first.body, observation_id="dev:second", device_count=8
    )
    combined = replace(
        first,
        observations=[*first.observations, *second.observations],
        metrics=[*first.metrics, *second.metrics],
        requests=[row for pair in zip(first.requests, second.requests, strict=True) for row in pair],
    )
    manifest = write_configuration(tmp_path, combined)
    loaded = load_e2e(tmp_path, manifest)
    assert len(loaded.observations) == 2 and len(loaded.requests) == 4
    assert [r.observation_id for r in loaded.requests] == [
        o.observation_id for _ in range(2) for o in loaded.observations
    ]
    members = [SnapshotMember.from_observation(o, manifest) for o in loaded.observations]
    verify_snapshot_members(tmp_path, members)
    verify_snapshot_members(tmp_path, members[:1])  # another observation's rows cannot enter this digest


@pytest.mark.parametrize("versioned", [False, True])
def test_snapshot_verification_releases_each_configuration_before_loading_next(tmp_path, monkeypatch, versioned):
    import gc
    import weakref

    from aisim_core.data import e2e

    by_configuration = []
    for index in range(3):
        body = _dev_body().model_copy(update={"model_id": f"test-model-{index}"})
        configurations = [
            aiperf_to_configuration(
                _aiperf_summary(), _aiperf_records(), body, observation_id=f"dev:{index}:{sample}", device_count=8
            )
            for sample in range(2)
        ]
        data = replace(
            configurations[0],
            observations=[o for cfg in configurations for o in cfg.observations],
            metrics=[m for cfg in configurations for m in cfg.metrics],
            requests=[r for cfg in configurations for r in cfg.requests],
        )
        path = write_configuration(tmp_path, data)
        observations = load_e2e(tmp_path, path).observations
        members = [SnapshotMember.from_observation(o, path) for o in observations]
        if not versioned:
            members = [m.model_copy(update={"observation_sha256": None}) for m in members]
        by_configuration.append(members)
    # Nonadjacent members of each configuration must share one load without retaining other configurations.
    members = [m for group in zip(*by_configuration, strict=True) for m in group]
    load = e2e.load_e2e
    calls, live_requests = [], []

    def tracked_load(*args, **kwargs):
        gc.collect()
        assert not any(ref() is not None for ref in live_requests), "retained requests from another configuration"
        loaded = load(*args, **kwargs)
        live_requests.extend(weakref.ref(row) for row in loaded.requests)
        calls.append(args[1])
        return loaded

    monkeypatch.setattr(e2e, "load_e2e", tracked_load)
    e2e.verify_snapshot_members(tmp_path, members)
    assert calls == [group[0].manifest_path for group in by_configuration]
    gc.collect()
    assert not any(ref() is not None for ref in live_requests)


@pytest.mark.parametrize("table_name", ["observations", "requests"])
@pytest.mark.parametrize("extension_value", ["source-specific", {"phase": "profile"}, [1, 2.5]])
def test_snapshot_versions_use_persisted_extension_fields(tmp_path, table_name, extension_value):
    from aisim_core.data.e2e import verify_snapshot_members

    first = _dev_config()
    second = aiperf_to_configuration(
        _aiperf_summary(), _aiperf_records(), first.body, observation_id="dev:second", device_count=8
    )
    cfg = replace(
        first,
        observations=[*first.observations, *second.observations],
        metrics=[*first.metrics, *second.metrics],
        requests=[*first.requests, *second.requests],
    )
    rows = getattr(cfg, table_name)
    rows[0] = rows[0].model_copy(update={"source_extension": extension_value})
    original_observations = [o.model_dump() for o in cfg.observations]
    original_requests = [r.model_dump() for r in cfg.requests]

    manifest = write_configuration(tmp_path, cfg)
    loaded = load_e2e(tmp_path, manifest)
    stored_rows = getattr(loaded, table_name)
    assert stored_rows[0].model_extra["source_extension"] == extension_value
    assert all(row.model_extra["source_extension"] is None for row in stored_rows[1:])
    assert [o.model_dump() for o in cfg.observations] == original_observations
    assert [r.model_dump() for r in cfg.requests] == original_requests
    assert all(o.observation_sha256 is not None for o in loaded.observations)
    write_snapshot(
        tmp_path,
        "extensions.json",
        [SnapshotMember.from_observation(o, manifest) for o in loaded.observations],
        source_scope={"kind": "test"},
        selection_policy="all",
        completeness="complete",
    )
    _, members = read_snapshot(tmp_path, "extensions.json")
    verify_snapshot_members(tmp_path, members)
    write_configuration(tmp_path, cfg)
    verify_snapshot_members(tmp_path, members)
    rows[0] = rows[0].model_copy(update={"source_extension": "corrected"})
    write_configuration(tmp_path, cfg)
    with pytest.raises(ValueError, match="snapshot member observation version differs"):
        verify_snapshot_members(tmp_path, members)


@pytest.mark.parametrize("table_name", ["observations", "requests"])
@pytest.mark.parametrize(
    "before, appended, stored, correction",
    [
        (None, "second-only", None, "first-changed"),
        ({"x": 1}, {"y": 2}, {"x": 1, "y": None}, {"x": 3}),
        ([None, {"x": 1}], [{"y": 2}], [None, {"x": 1, "y": None}], [{"x": 1}, None]),
        (1, 1.5, 1.0, 1.25),
    ],
    ids=["column", "struct", "list", "number"],
)
def test_appending_sparse_extensions_preserves_existing_snapshot(
    tmp_path, table_name, before, appended, stored, correction
):
    from aisim_core.data.e2e import verify_snapshot_members
    from aisim_core.data.mirror import validate_tree
    from aisim_core.data.promote import register_manifests

    first = _dev_config()
    original_rows = getattr(first, table_name)
    if before is not None:
        original_rows[0] = original_rows[0].model_copy(update={"source_extension": before})
    manifest = write_configuration(tmp_path, first, prefix="data")
    original = load_e2e(tmp_path, manifest).observations[0]
    snapshot = write_snapshot(
        tmp_path,
        "data/e2e/pinned.json",
        [SnapshotMember.from_observation(original, manifest)],
        source_scope={"kind": "test"},
        selection_policy="first",
        completeness="complete",
    )
    _, members = read_snapshot(tmp_path, "data/e2e/pinned.json")
    second = aiperf_to_configuration(
        _aiperf_summary(), _aiperf_records(), first.body, observation_id="dev:second", device_count=8
    )
    rows = getattr(second, table_name)
    rows[0] = rows[0].model_copy(update={"source_extension": appended})
    combined = replace(
        first,
        observations=[*first.observations, *second.observations],
        metrics=[*first.metrics, *second.metrics],
        requests=[*first.requests, *second.requests],
    )
    assert write_configuration(tmp_path, combined, prefix="data") == manifest
    loaded = load_e2e(tmp_path, manifest)
    value = getattr(loaded, table_name)[0].model_extra["source_extension"]
    assert value == stored
    if isinstance(stored, float):
        assert isinstance(value, float)
    assert loaded.observations[0].observation_sha256 == original.observation_sha256
    verify_snapshot_members(tmp_path, members)
    current, _ = read_snapshot(tmp_path, "data/e2e/pinned.json")
    assert current.snapshot_id == snapshot.snapshot_id
    register_manifests(tmp_path, [manifest], "synthetic/append-test")
    for profile in ("mirror", "public"):
        report = validate_tree(tmp_path, profile=profile)
        assert not [f for f in report.errors if f.code == "snapshot-invalid"]

    # A genuine correction (including a moved null list element) must still invalidate the pin.
    rows = getattr(combined, table_name)
    rows[0] = rows[0].model_copy(update={"source_extension": correction})
    write_configuration(tmp_path, combined, prefix="data")
    with pytest.raises(ValueError, match="snapshot member observation version differs"):
        verify_snapshot_members(tmp_path, members)


def test_digest_normalizes_only_equivalent_extension_values():
    from aisim_core.data.e2e import _observation_sha256

    cfg = _dev_config()
    observation = cfg.observations[0]

    def digest(value):
        row = observation.model_copy(update={"source_extension": value})
        return _observation_sha256(row, cfg.requests)

    assert digest({"a": [1, None, {"b": 2}]}) == digest({"a": [1.0, None, {"b": 2.0, "c": None}]})
    assert digest({"a": [1, None]}) != digest({"a": [None, 1]})
    assert digest(None) == _observation_sha256(observation, cfg.requests)
    values = (None, False, 0, True, 1, 1.25, "", {}, [], [None], 2**53, 2**53 + 1)
    assert len({digest(v) for v in values}) == len(values)


@pytest.mark.parametrize("table_name", ["observations", "requests"])
@pytest.mark.parametrize("extra", [None, 1.0])
@pytest.mark.parametrize("append", [False, True])
def test_legacy_snapshot_rechecks_exact_persisted_extension_values(tmp_path, monkeypatch, table_name, extra, append):
    from aisim_core.data import e2e

    cfg = _dev_config()
    rows = getattr(cfg, table_name)
    rows[0] = rows[0].model_copy(update={"source_extension": extra})

    def legacy_digest(observation, requests, **_kwargs):
        # Reproduce the digest in the old writer without relying on the new normalization.
        return e2e._sha(
            e2e._canonical(
                {
                    "observation": observation.model_dump(exclude={"observation_sha256"}),
                    "requests": [r.model_dump() for r in requests],
                }
            )
        )

    with monkeypatch.context() as writer:
        writer.setattr(e2e, "_observation_sha256", legacy_digest)
        manifest = write_configuration(tmp_path, cfg)
    loaded = load_e2e(tmp_path, manifest)
    obs = loaded.observations[0]
    member = SnapshotMember.from_observation(obs, manifest)
    assert member.observation_sha256 != e2e._observation_sha256(obs, loaded.requests)
    e2e.verify_snapshot_members(tmp_path, [member])

    snapshot = write_snapshot(
        tmp_path, "legacy.json", [member], source_scope={}, selection_policy="all", completeness="complete"
    )
    republished = replace(cfg, observations=loaded.observations, requests=loaded.requests)
    if append:
        added = _dev_config()
        added.observations[0] = added.observations[0].model_copy(update={"observation_id": "dev:2"})
        added.requests = [r.model_copy(update={"observation_id": "dev:2"}) for r in added.requests]
        republished = replace(
            republished,
            observations=[*republished.observations, *added.observations],
            requests=[*republished.requests, *added.requests],
        )
    assert write_configuration(tmp_path, republished) == manifest
    current, members = read_snapshot(tmp_path, "legacy.json")
    assert current.snapshot_id == snapshot.snapshot_id
    e2e.verify_snapshot_members(tmp_path, members)
    loaded = load_e2e(tmp_path, manifest)
    assert loaded.observations[0].observation_sha256 == member.observation_sha256

    # Leave the stored digest and member untouched while changing a request.
    loaded.requests[0] = loaded.requests[0].model_copy(update={"ttft_ms": 999.0})
    monkeypatch.setattr(e2e, "load_e2e", lambda root, path: loaded)
    with pytest.raises(ValueError, match="snapshot member observation version differs"):
        e2e.verify_snapshot_members(tmp_path, [member])


@pytest.mark.parametrize("table_name", ["observations", "requests"])
@pytest.mark.parametrize("extension", [1.0, {"x": 1.0}, [None, {"x": 1.0}]])
@pytest.mark.parametrize("tamper", ["value", "order"])
def test_legacy_snapshot_hashed_before_arrow_fills_sparse_float_extensions(
    tmp_path, monkeypatch, table_name, extension, tamper
):
    from aisim_core.data import e2e
    from aisim_core.data.mirror import validate_tree
    from aisim_core.data.promote import register_manifests

    cfg = _dev_config()
    if table_name == "observations":
        second = aiperf_to_configuration(
            _aiperf_summary(), _aiperf_records(), cfg.body, observation_id="dev:second", device_count=8
        )
        second.observations[0] = second.observations[0].model_copy(update={"another_extension": "second-only"})
        cfg = replace(
            cfg,
            observations=[*cfg.observations, *second.observations],
            metrics=[*cfg.metrics, *second.metrics],
            requests=[*cfg.requests, *second.requests],
        )
    rows = getattr(cfg, table_name)
    rows[0] = rows[0].model_copy(update={"source_extension": extension})
    # The base writer hashed caller rows, BEFORE Arrow filled missing extension fields.
    # Compute those pins independently; patch only their persistence by the newer writer.
    pins = {
        o.observation_id: hashlib.sha256(
            json.dumps(
                {
                    "observation": o.model_dump(exclude={"observation_sha256"}),
                    "requests": [r.model_dump() for r in cfg.requests if r.observation_id == o.observation_id],
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest()
        for o in cfg.observations
    }

    def persist_legacy():
        with monkeypatch.context() as writer:
            writer.setattr(
                e2e, "_observation_sha256", lambda observation, requests, **_kwargs: pins[observation.observation_id]
            )
            return write_configuration(tmp_path, cfg, prefix="data")

    manifest = persist_legacy()
    loaded = load_e2e(tmp_path, manifest)
    observation = loaded.observations[0]
    requests = [r for r in loaded.requests if r.observation_id == observation.observation_id]
    pin = pins[observation.observation_id]
    assert pin != e2e._observation_sha256(observation, requests)
    assert pin != e2e._observation_sha256(observation, requests, normalize_extensions=False)
    snapshot = write_snapshot(
        tmp_path,
        "data/e2e/legacy-sparse.json",
        [SnapshotMember.from_observation(observation, manifest)],
        source_scope={"kind": "test"},
        selection_policy="first",
        completeness="complete",
    )
    _, members = read_snapshot(tmp_path, "data/e2e/legacy-sparse.json")
    e2e.verify_snapshot_members(tmp_path, members)
    register_manifests(tmp_path, [manifest], "synthetic/legacy-test")
    for profile in ("mirror", "public"):
        report = validate_tree(tmp_path, profile=profile)
        assert not [f for f in report.errors if f.code == "snapshot-invalid"]
    assert read_snapshot(tmp_path, "data/e2e/legacy-sparse.json")[0].snapshot_id == snapshot.snapshot_id

    if tamper == "value":
        rows[0] = rows[0].model_copy(update={"source_extension": 9.0})
    else:
        cfg.requests[0], cfg.requests[1] = cfg.requests[1], cfg.requests[0]
    persist_legacy()  # Refresh artifact pins, retaining the old observation and snapshot pins.
    with pytest.raises(ValueError, match="snapshot member observation version differs"):
        e2e.verify_snapshot_members(tmp_path, members)


def test_legacy_snapshot_ids_remain_verifiable_without_the_additive_version_field():
    import hashlib

    from aisim_core.data.e2e import _canonical, snapshot_id

    members, _ = _snapshot_args("o1")
    legacy_members = [m.model_dump(exclude={"observation_sha256"}) for m in members]
    legacy_id = hashlib.sha256(
        _canonical({"members": legacy_members, "source_scope": {"kind": "k"}, "selection_policy": "p"})
    ).hexdigest()
    assert snapshot_id(members, {"kind": "k"}, "p") == legacy_id
