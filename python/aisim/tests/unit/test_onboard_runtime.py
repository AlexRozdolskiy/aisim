# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public onboarding from synthetic, independently validated runtime evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from collector.fpm_forward.runtime_probe import normalize_probe_launch

import aisim.main as cli
from aisim.support.checkpoint import _load, report, save_checkpoint
from aisim.support.schema import SupportRequest

from .collector.test_fpm_runtime_probe import shared_private_delivery_root  # noqa: F401
from .collector.test_runtime_observations import _derive_observer_copies, _mutate, _shift_group, observation_fixture

pytestmark = [
    pytest.mark.unit,
    # Onboarding still writes the old estimator fields into its replay configs, so reading one back warns.
    pytest.mark.filterwarnings("ignore::aisim_core.ais_perf_model.AisPerfModelDeprecationWarning"),
]


def _write(path, value):
    path.write_text(json.dumps(value))


def _campaign(
    tmp_path,
    *,
    capacity_multiplier=1,
    context_length=None,
    tp=2,
    cpu_policy=True,
    worker_type=None,
    model=None,
    resource_overrides=None,
    page_bytes=128,
    block_tokens=(16, 16),
    layout="attention",
    decode_prefix_caching=True,
    warmup_iterations=None,
    checkpoint=None,
):
    # The GLM-5.3-Flash records hold the 1,048,576-token context of the live probe record.
    if context_length is None:
        context_length = 1_048_576 if layout == "glm_tp4" else 4096
    index, launches = observation_fixture(
        tmp_path / "probe",
        dense=True,
        tp=tp,
        layout=layout,
        decode_prefix_caching=decode_prefix_caching,
        checkpoint=checkpoint,
    )
    launch = launches["tp2"]
    if cpu_policy:
        cpus, binding = cpu_policy if isinstance(cpu_policy, tuple) else (16, "cores")
        launch["deployment"].update(cpus_per_task=cpus, cpu_bind=binding)
    model_path = Path(launch["model_config"]["path"])
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "max_position_embeddings": 4096,
        "torch_dtype": "bfloat16",
        "hidden_size": 128,
        "vocab_size": 1024,
        "num_hidden_layers": 2,
        "num_attention_heads": max(4, tp),
        "num_key_value_heads": max(4, tp),
        "intermediate_size": 256,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": "none"},
    }
    if layout == "glm_tp4":
        # The runtime-resolved GLM-5.3-Flash shape: a sparse attention layer after every three linear-attention
        # layers, and no ordinary head size. The dense probe fixture has no experts.
        del config["model_type"]
        config.update(
            architectures=["Glm5NextForConditionalGeneration"],
            # The text_config value of the live model config.
            max_position_embeddings=1_048_576,
            num_hidden_layers=45,
            head_dim=0,
            layer_types=["deepseek_sparse_attention" if index % 4 == 3 else "linear_attention" for index in range(45)],
            linear_attn_config={"head_dim": 128},
            num_experts=0,
            # The probe runs an fp8 KV cache, whose FMHA label is the checkpoint-native fp8 of this NVFP4 checkpoint.
            quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"},
        )
    _write(model_path, config)
    checkpoint_model = tmp_path / "model-checkpoint"
    checkpoint_model.mkdir()
    (checkpoint_model / "config.json").write_bytes(model_path.read_bytes())
    launch["identity"]["model"] = model or str(checkpoint_model)
    if model is not None:
        launch["identity"]["model_revision"] = "4" * 40
    launch["model_config"]["sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    launch["collection"]["max_model_len"] = context_length
    if warmup_iterations is not None:
        launch["collection"]["warmup_iterations"] = warmup_iterations
    if worker_type is not None:
        launch["worker_type"] = worker_type
        launch["collection"]["cudagraph_mode"] = {
            "prefill": "PIECEWISE",
            "decode": "FULL_DECODE_ONLY",
            "aggregated": "FULL_AND_PIECEWISE",
        }[worker_type]
    launch = normalize_probe_launch(launch)
    document = json.loads(index.read_text())
    document["configurations"]["tp2"]["launch"] = launch
    if worker_type in {"prefill", "decode"}:
        document["configurations"]["tp2"]["attempts"][0]["phases"].pop(
            "decode" if worker_type == "prefill" else "prefill"
        )
    first_workers: dict = {}
    for phase in document["configurations"]["tp2"]["attempts"][0]["phases"].values():
        for ref in [phase["launch_manifest"], *phase["artifacts"]]:
            path = index.parent / ref["path"]
            if path.name == "model-config.json":
                # The probe stages the model configuration that the launch names.
                path.write_bytes(model_path.read_bytes())
                ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                continue
            value = json.loads(path.read_text())
            value["launch"] = launch
            if ref.get("kind") == "observation":
                value["identity"] = launch["identity"]
                value["resolved_config"]["model_config"].update(
                    model=launch["identity"]["model"], revision=launch["identity"]["model_revision"]
                )
                value["model_config_sha256"] = launch["model_config"]["sha256"]
                value["resolved_config"]["model_config"]["max_model_len"] = context_length
                if worker_type is not None:
                    value["resolved_config"]["compilation_config"]["cudagraph_mode"] = launch["collection"][
                        "cudagraph_mode"
                    ]
                cache = value["cache"]
                cache["num_blocks"] *= capacity_multiplier
                if value["kind"] == "worker":
                    for field in ("available_cache_bytes", "allocated_cache_bytes"):
                        cache[field] *= capacity_multiplier
                    for storage in cache["storages"]:
                        storage["size_bytes"] *= capacity_multiplier
                    for allocation in cache["tensor_allocations"]:
                        allocation["size"] *= capacity_multiplier
                        if "layer_stride" in allocation:
                            # A vLLM 0.33.0 layer-outer tensor keeps every block of one layer in one region, so its
                            # regions, and the views in them, move with the pool size.
                            for position, name in enumerate(allocation["layers"]):
                                region = allocation["offset"] + position * allocation["layer_stride"]
                                for view in cache["layer_tensors"][name]:
                                    view["storage_offset_bytes"] += region * (capacity_multiplier - 1)
                            allocation["offset"] *= capacity_multiplier
                            allocation["layer_stride"] *= capacity_multiplier
                    for views in cache["layer_tensors"].values():
                        # A vLLM 0.33.0 layer has a list of views; older records have one view per layer.
                        for view in views if isinstance(views, list) else [views]:
                            view["shape"][view["block_axis"]] *= capacity_multiplier
                    if page_bytes != 128:
                        # The fixture gives each pool block one 128-byte page, which both cache groups share.
                        pool = cache["num_blocks"] * page_bytes
                        cache.update(available_cache_bytes=pool + 256, allocated_cache_bytes=pool)
                        cache["storages"][0]["size_bytes"] = cache["tensor_allocations"][0]["size"] = pool
                        for view in cache["layer_tensors"].values():
                            view["stride_bytes"][view["block_axis"]] = page_bytes
                else:
                    cache["initial_free_blocks"] = cache["num_blocks"] - cache["reserved_blocks"]
                    if "kv_cache_max_concurrency" in cache:
                        # A vLLM 0.33.0 scheduler divides its pool blocks by the blocks of one request
                        # (kv_cache_utils.py:1076-1087), so its concurrency grows with the pool.
                        cache["kv_cache_max_concurrency"] *= capacity_multiplier
                        cache["kv_cache_size_tokens"] = int(cache["kv_cache_max_concurrency"] * context_length)
                if block_tokens != (16, 16):
                    # The fixture gives both cache groups 16-token blocks, one kernel block per pool block.
                    for group, tokens in zip(cache["groups"], block_tokens, strict=True):
                        group["block_size_tokens"] = tokens
                        if value["kind"] == "worker":
                            for name in group["layer_names"]:
                                cache["layer_tensors"][name]["kernel_block_size_tokens"] = tokens
                _derive_observer_copies(value, first_workers)
            _write(path, value)
            ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    precision = dict(launch["precision"])
    precision["kv_cache_dtype"] = precision.pop("kvcache_quant_mode")
    draft = {
        **({"worker_type": worker_type} if worker_type is not None else {}),
        "identity": launch["identity"],
        "workload": {"input_tokens": 64, "output_tokens": 16, "concurrency": 1, "request_count": 1},
        "search": {
            "tensor_parallel": tp,
            "attention_data_parallel": 1,
            "moe_tensor_parallel": 1,
            "moe_expert_parallel": 1,
            "context_length": context_length,
        },
        "collection": {
            "max_num_tokens": 1024,
            "max_batch_size": 64,
            "gpu_memory_utilization": 0.9,
            "prefill_cudagraph_policy": "runtime",
            **({"cudagraph_mode": launch["collection"]["cudagraph_mode"]} if worker_type is not None else {}),
        },
    }
    checkpoint = tmp_path / "checkpoint.json"
    save_checkpoint(
        checkpoint,
        patch={
            "inputs": {"model_config": str(model_path)},
            "configurations": {
                name: {
                    "draft_request": copy.deepcopy(draft),
                    "inputs": {
                        "precision": precision,
                        "collection_deployment": launch["deployment"],
                        **({"resource_overrides": resource_overrides} if resource_overrides else {}),
                        **({"warmup_iterations": warmup_iterations} if warmup_iterations is not None else {}),
                    },
                }
                for name in ("tp2", "incomplete")
            },
        },
        expected_revision=None,
        accept=[],
    )
    return checkpoint, index, launch


def _import(checkpoint, index, output, *, configurations=()):
    args = [
        "onboard",
        "import-observations",
        "--checkpoint",
        str(checkpoint),
        "--observations",
        str(index),
        "--output-dir",
        str(output),
    ]
    for name in configurations:
        args.extend(("--configuration", name))
    return cli.main(args)


def test_import_keeps_partial_results_and_memory_is_independent_of_timing(tmp_path, capsys):
    checkpoint, index, _ = _campaign(tmp_path)
    assert _import(checkpoint, index, tmp_path / "drafts") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["configurations"]["tp2"]["status"] == "complete"
    assert result["configurations"]["incomplete"]["status"] == "incomplete"
    # Without a cache layout claim, the result names no layout outcome.
    assert "cache_layout_reason" not in result["configurations"]["tp2"]
    state = _load(checkpoint)
    request = SupportRequest.model_validate(state.configurations["tp2"].draft_request)
    assert request.profile_deployment().resources.runtime_memory.kv_cache_bytes == 93 * 128
    assert state.configurations["tp2"].acceptance is None
    assert not state.configurations["incomplete"].draft_request.get("fpm_profile")
    assert state.configurations["incomplete"].progress.status == "blocked"
    assert state.configurations["incomplete"].progress.blockers == result["configurations"]["incomplete"]["diagnostics"]
    assert not list((tmp_path / "drafts").rglob("*.parquet"))
    assert not report(state, checkpoint)["integrity_issues"]
    previous = next(item for item in state.configurations["tp2"].history if item["event"] == "draft_replaced")
    assert previous["draft_request"]["search"]["tensor_parallel"] == 2


@pytest.mark.parametrize("declared_sm", [False, True])
def test_custom_hardware_probe_import_can_be_accepted_without_explicit_defaults(tmp_path, capsys, declared_sm):
    from aisim.support.runtime import checkpoint_launch

    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    draft = copy.deepcopy(state.configurations["tp2"].draft_request)
    draft["system_spec"] = "gpu: {mem_capacity: 1000000000, sm_version: 103}\nnode: {num_gpus_per_node: 8}\n"
    if not declared_sm:
        draft["identity"].pop("sm")
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": draft}}},
        expected_revision=state.revision,
        accept=[],
    )
    _, launch, _ = checkpoint_launch(state, "tp2", checkpoint)
    assert launch["system_spec"]["data_dir"] == "data/gb300"
    assert launch["identity"]["sm"] == 103
    document = json.loads(index.read_text())
    document["configurations"]["tp2"]["launch"] = launch
    for phase in document["configurations"]["tp2"]["attempts"][0]["phases"].values():
        for reference in [phase["launch_manifest"], *phase["artifacts"]]:
            path = index.parent / reference["path"]
            value = json.loads(path.read_text())
            if "launch" in value:
                value["launch"] = launch
                if "identity" in value:
                    value["identity"] = launch["identity"]
                _write(path, value)
                reference["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    capsys.readouterr()
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]


def _accepted_legacy_probe(tmp_path, capsys, monkeypatch, **kwargs):
    import yaml

    from aisim.support import runtime
    from aisim.support.checkpoint import Acceptance, _atomic_save, _context
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    checkpoint, index, _ = _campaign(tmp_path, **kwargs)
    state = _load(checkpoint)
    hardware = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "gb300.yaml").read_text())
    state.configurations["tp2"].draft_request["system_spec"] = yaml.safe_dump(hardware)
    _atomic_save(state, checkpoint)
    checkpoint_launch = runtime.checkpoint_launch

    def historical_launch(*args, **kwargs):
        payload, launch, overrides = checkpoint_launch(*args, **kwargs)
        launch.pop("system_spec")
        return payload, launch, overrides

    # Reproduce the earlier writer: keep hardware in the imported request but
    # omit it from the archived launch. The acceptance below is synthetic.
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "checkpoint_launch", historical_launch)
        assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    files = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    state = _load(checkpoint)
    config = state.configurations["tp2"]
    config.acceptance = Acceptance(sha256=_context(state, config, "acceptance"), revision=state.revision)
    _atomic_save(state, checkpoint)
    return checkpoint, index, SupportRequest.model_validate(config.draft_request), files


@pytest.mark.parametrize("edit", [None, "capacity", "layout", "deployment", "source", "unaccepted"])
def test_accepted_legacy_probe_keeps_only_unchanged_hardware(tmp_path, capsys, monkeypatch, edit):
    import yaml

    from aisim.support import runtime
    from aisim.support.checkpoint import _atomic_save, _context

    checkpoint, _, request, _ = _accepted_legacy_probe(tmp_path, capsys, monkeypatch, capacity_multiplier=10)
    state = _load(checkpoint)
    config = state.configurations["tp2"]
    hardware = yaml.safe_load(request.system_spec)
    before = checkpoint.read_bytes()
    request = SupportRequest.model_validate(config.draft_request)
    assert runtime.verify_runtime_profile(request) is not None
    runtime.verify_checkpoint_runtime(state, "tp2", checkpoint)
    assert cli.main(["onboard", "resume", "--checkpoint", str(checkpoint)]) == 0
    assert json.loads(capsys.readouterr().out)["configurations"]["tp2"]["profile_accepted"]
    assert checkpoint.read_bytes() == before
    # Even accepted legacy sessions qualify their next probe with hardware.
    assert "system_spec" in runtime.checkpoint_launch(state, "tp2", checkpoint)[1]
    if edit is None:
        return
    if edit in {"capacity", "layout"}:
        if edit == "capacity":
            hardware["gpu"]["mem_capacity"] *= 2
        else:
            hardware["node"]["num_gpus_per_node"] = 1
        config.draft_request["system_spec"] = yaml.safe_dump(hardware)
    elif edit == "deployment":
        config.inputs["collection_deployment"]["cpus_per_task"] *= 2
    elif edit == "source":
        source = tmp_path / "accepted-input.txt"
        source.write_text("original")
        from aisim.support.checkpoint import Artifact

        state.artifacts["accepted-source"] = Artifact(
            path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()
        )
        config.acceptance.sha256 = _context(state, config, "acceptance")
        source.write_text("changed")
    else:
        config.acceptance = None
    _atomic_save(state, checkpoint)
    assert not report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    changed = SupportRequest.model_validate(config.draft_request)
    with pytest.raises(ValueError, match="compatible fresh probe"):
        runtime.verify_runtime_profile(changed)


@pytest.mark.parametrize("edit", ["seed", "objective", "workload"])
def test_accepted_legacy_probe_allows_standalone_validation_edits(tmp_path, capsys, monkeypatch, edit):
    import yaml

    from aisim.support.plan import request_id, validation_id
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, _, original, _ = _accepted_legacy_probe(tmp_path, capsys, monkeypatch, capacity_multiplier=10)
    request = original.model_copy(deep=True)
    if edit == "seed":
        request.search.seed += 1
    elif edit == "objective":
        request.search.objective = "goodput" if request.search.objective != "goodput" else "throughput"
    else:
        request.workload.request_count += 1
    assert request_id(request) == request_id(original)
    assert validation_id(request) != validation_id(original)
    before = checkpoint.read_bytes()
    assert verify_runtime_profile(request) is not None
    config = tmp_path / "validation-edit.yaml"
    config.write_text(yaml.safe_dump(request.model_dump(mode="json", exclude_none=True)))
    root = tmp_path / "validation-plan"
    assert cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(root)]) == 0
    capsys.readouterr()
    assert SupportRequest.from_yaml(root / "request.yaml") == request
    assert checkpoint.read_bytes() == before


def test_unbound_probe_cannot_qualify_new_hardware(tmp_path, capsys):
    from aisim.support.checkpoint import _atomic_save
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    state.configurations["tp2"].draft_request["system_spec"] = (PACKAGED_SYSTEMS_DIR / "gb300.yaml").read_text()
    _atomic_save(state, checkpoint)
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 1
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    assert result["status"] == "incomplete"
    assert not _load(checkpoint).configurations["tp2"].draft_request.get("fpm_profile")


@pytest.mark.parametrize("edit", [None, "equivalent", "capacity", "layout", "remove", "add"])
@pytest.mark.parametrize("packaged_hardware", [False, True])
def test_standalone_plan_binds_imported_probe_to_draft_hardware(tmp_path, capsys, monkeypatch, edit, packaged_hardware):
    import yaml

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    from .collector.test_runtime_observations import _replace_launch

    hardware = {"gpu": {"mem_capacity": 1000000000, "sm_version": 103}, "node": {"num_gpus_per_node": 8}}
    if packaged_hardware:
        hardware = yaml.safe_load((PACKAGED_SYSTEMS_DIR / "gb300.yaml").read_text())
        assert all(type(key) is int for key in hardware["misc"]["nccl_mem"])
    original = observation_fixture

    def with_hardware(*args, **kwargs):
        index, launches = original(*args, **kwargs)
        for name, launch in launches.items():
            launch["system_spec"] = {"data_dir": f"data/{launch['identity']['gpu']}", **copy.deepcopy(hardware)}
            launches[name] = normalize_probe_launch(launch)
        _replace_launch(index, launches)
        return index, launches

    if edit != "add":
        monkeypatch.setattr(sys.modules[__name__], "observation_fixture", with_hardware)
    checkpoint, index, _ = _campaign(tmp_path, capacity_multiplier=10)
    state = _load(checkpoint)
    if edit != "add":
        state.configurations["tp2"].draft_request["system_spec"] = yaml.safe_dump(hardware)
        state, _ = save_checkpoint(
            checkpoint,
            patch={"configurations": {"tp2": {"draft_request": state.configurations["tp2"].draft_request}}},
            expected_revision=state.revision,
            accept=[],
        )
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    files = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    request = SupportRequest.from_yaml(files["request"])
    payload = request.model_dump(mode="json", exclude_none=True)
    if edit == "capacity":
        hardware["gpu"]["mem_capacity"] *= 2
    elif edit == "layout":
        hardware["node"]["num_gpus_per_node"] = 1
    elif edit == "equivalent":
        hardware.pop("data_dir", None)
    if edit == "remove":
        payload.pop("system_spec")
    elif edit is not None:
        # The equivalent YAML omits data_dir and uses a different field order.
        payload["system_spec"] = yaml.safe_dump(hardware, sort_keys=False)
    config = tmp_path / "standalone.yaml"
    _write(config, SupportRequest.model_validate(payload).model_dump(mode="json", exclude_none=True))
    root = tmp_path / "collection"
    command = ["onboard", "plan", "--config", str(config), "--output-dir", str(root)]
    if edit in (None, "equivalent"):
        assert cli.main(command) == 0
        assert (root / "support-plan.json").is_file()
    else:
        with pytest.raises(SystemExit) as error:
            cli.main(command)
        assert error.value.code == 2
        assert "runtime-affecting draft edits require a compatible fresh probe" in capsys.readouterr().err
        assert not (root / "support-plan.json").exists()


def test_legacy_memory_import_keeps_missing_cpu_policy_and_source_bytes(tmp_path, capsys):
    checkpoint, index, launch = _campaign(tmp_path, cpu_policy=False)
    preserved = {path: path.read_bytes() for path in index.parent.rglob("*") if path.is_file()}
    assert "cpus_per_task" not in launch["deployment"]
    assert _import(checkpoint, index, tmp_path / "legacy-drafts", configurations=["tp2"]) == 0
    assert all(path.read_bytes() == contents for path, contents in preserved.items())
    state = _load(checkpoint)
    assert "cpus_per_task" not in state.configurations["tp2"].inputs["collection_deployment"]
    request = SupportRequest.model_validate(state.configurations["tp2"].draft_request)
    assert request.profile_deployment().resources.runtime_memory.kv_cache_bytes == 93 * 128
    assert not report(state, checkpoint)["integrity_issues"]


def test_snapshot_acceptance_survives_unrelated_probe_progress_but_detects_raw_tamper(tmp_path, capsys):
    checkpoint, index, _ = _campaign(tmp_path)
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    capsys.readouterr()
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    document = json.loads(index.read_text())
    document["configurations"]["unrelated"] = {"attempts": []}
    _write(index, document)
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    snapshot = next((tmp_path / "drafts").rglob("worker-0-0.json"))
    snapshot.write_text("{}")
    status = report(state, checkpoint)
    assert not status["configurations"]["tp2"]["profile_accepted"]
    assert status["integrity_issues"]


@pytest.mark.parametrize("legacy_inventory", [False, True])
def test_draft_verifies_bound_geometry_from_its_staged_checkpoint(tmp_path, legacy_inventory):
    from collector.fpm_forward.runtime_observations import validate_observations

    from aisim.support.finalization import _merge_resources
    from aisim.support.runtime import runtime_probe_manifest, verify_runtime_profile

    from .collector.test_runtime_observations import _mutate

    checkpoint, index, launch = _campaign(tmp_path)
    _mutate(index, lambda record: record["resolved_config"]["model_config"].update(hf_overrides={}))
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    request = SupportRequest.model_validate(_load(checkpoint).configurations["tp2"].draft_request)
    manifest = runtime_probe_manifest(request)
    from aisim.support.runtime import _probe_provenance

    assert _probe_provenance("\ufeff" + json.dumps(manifest)) == manifest
    for raw in (json.dumps(manifest)[:-1], "\ufeff\ufeff" + json.dumps(manifest), "\u00a0" + json.dumps(manifest)):
        with pytest.raises(ValueError, match="structured runtime memory provenance"):
            _probe_provenance(raw)
    assert _probe_provenance("archived operator note") is None
    workers = manifest["nixl_observation"]["worker_observations"]
    assert any(row.get("model_heads", {}).get("num_kv_heads") == 4 for row in workers)
    expected = verify_runtime_profile(request)
    cell = validate_observations(index, {"tp2": launch})["tp2"]["resources"]

    if legacy_inventory:
        manifest = {
            **manifest,
            "schema_version": "aisimulate-onboarding-runtime-probe/v1",
            "source_artifacts": [
                {key: item[key] for key in ("path", "sha256")} for item in manifest["source_artifacts"]
            ],
        }

    def finalized():
        return _merge_resources([cell], {"runtime_probe": manifest}, source_references=True)

    original = finalized()
    (saved_cell,) = json.loads(original["runtime_memory"]["provenance"])["cell_observations"]
    compact = json.loads(saved_cell["runtime_memory"]["provenance"])
    assert sorted(
        (row["phase"], row["tp_rank"], row["dp_rank"], row["model_heads"]["num_kv_heads"])
        for row in compact["worker_observations"]
    ) == [(phase, tp, 0, 4) for phase in ("decode", "prefill") for tp in range(2)]
    Path(launch["model_config"]["path"]).rename(tmp_path / "moved-original.json")
    assert finalized() == original
    assert verify_runtime_profile(request) == expected
    staged = Path(manifest["observations_index"]).with_name("model-config.json")
    staged.write_text("{}")
    with pytest.raises(ValueError, match="source artifact changed"):
        verify_runtime_profile(request)


def test_resume_reports_invalid_compact_cell_lists(tmp_path, capsys):
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, _, request, _ = _imported(tmp_path, capsys)
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    saved = json.loads(checkpoint.read_text())
    memory = request.profile_deployment().resources.runtime_memory
    legacy = {"schema_version": "aisimulate-onboarding-finalization/v1"}
    for cells in ({}, {"cell_observations": []}):
        memory.provenance = json.dumps({**legacy, **cells})
        assert verify_runtime_profile(request) is None
    memory.provenance = json.dumps({**legacy, "cell_observations": None})
    with pytest.raises(ValueError, match="finalized cell_observations must be a list"):
        verify_runtime_profile(request)
    for version in ("source_references", "source_references_v2"):
        for cells in ({}, {"cell_observations": None}, {"cell_observations": []}, {"cell_observations": "invalid"}):
            memory.provenance = json.dumps({**legacy, "observation_provenance": version, **cells})
            saved["configurations"]["tp2"]["draft_request"] = request.model_dump(mode="json", exclude_none=True)
            _write(checkpoint, saved)
            assert cli.main(["onboard", "resume", "--checkpoint", str(checkpoint)]) == 2
            status = json.loads(capsys.readouterr().out)
            assert not status["configurations"]["tp2"]["profile_accepted"]
            assert any("cell_observations" in issue["detail"] for issue in status["integrity_issues"])


@pytest.mark.parametrize("omit_schema", [False, True])
def test_compact_worker_observations_check_physical_block_ids(tmp_path, omit_schema):
    from collector.fpm_forward.runtime_observations import validate_observations

    from aisim import _runtime
    from aisim.support.runtime import _worker_observations

    from .collector.test_runtime_observations import _move

    path, launches = observation_fixture(tmp_path, layout="layer_outer_short")
    cell = validate_observations(path, launches)["tp2"]["resources"]
    evidence = json.loads(cell["runtime_memory"]["provenance"])
    worker = next(item["evidence"] for item in evidence["artifacts"] if item["evidence"]["kind"] == "worker")
    projected = json.loads(_runtime.nixl_worker_observations(json.dumps([worker]), None))
    saved = _worker_observations(evidence)
    assert len(projected) == 1 and saved
    for bounds in ({"kv_cache_bytes": 1}, {"cache_groups": "[]"}):
        with pytest.raises(ValueError, match="observation envelope"):
            _runtime.nixl_worker_observations(json.dumps([worker]), **bounds)
    if omit_schema:
        del worker["schema_version"]
        assert json.loads(_runtime.nixl_worker_observations(json.dumps([worker]), None)) == projected
        assert _worker_observations(evidence) == saved
    _runtime.GroupedPdObservation("decode", (json.dumps(evidence), None, "auto"))
    # Shift half a page so one state block aliases two distinct attention blocks.
    _move(worker["cache"], ["mamba.1"], 4096)
    for allocation in worker.get("raw_cache_config", {}).get("tensor_allocations", []):
        if allocation["layers"] == ["mamba.1"]:
            allocation["offset"] += 4096
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.nixl_worker_observations(json.dumps([worker]), None)
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _worker_observations(evidence)
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _runtime.GroupedPdObservation("decode", (json.dumps(evidence), None, "auto"))


@pytest.mark.parametrize(
    ("field", "value"), [("kind", None), ("kind", "unknown"), ("kind", "scheduler"), ("schema_version", "unknown/v99")]
)
def test_measured_worker_checks_its_record_identity(tmp_path, field, value):
    from collector.fpm_forward.runtime_observations import validate_observations

    from aisim import _runtime
    from aisim.support.runtime import _worker_observations

    path, launches = observation_fixture(tmp_path, layout="layer_outer_short")
    cell = validate_observations(path, launches)["tp2"]["resources"]
    evidence = json.loads(cell["runtime_memory"]["provenance"])
    worker = next(item["evidence"] for item in evidence["artifacts"] if item["evidence"]["kind"] == "worker")
    if value is None:
        del worker[field]
    else:
        worker[field] = value
    with pytest.raises(ValueError, match="worker roster"):
        _runtime.nixl_worker_observations(json.dumps([worker]), None)
    with pytest.raises(ValueError, match="worker roster"):
        _worker_observations(evidence)
    with pytest.raises(ValueError, match="worker roster"):
        _runtime.GroupedPdObservation("decode", (json.dumps(evidence), None, "auto"))


def test_pinned_ds_state_split_checks_declared_transfer_widths(tmp_path):
    from collector.fpm_forward import runtime_observations

    from aisim import _runtime

    path, launches = observation_fixture(tmp_path, layout="glm_tp4")
    resources = runtime_observations.validate_observation_phase(
        path,
        "tp2",
        launches["tp2"],
        phase="prefill",
        attempt_id="attempt-001",
    )["resources"]
    groups = resources["cache_groups"]
    omitted = [{key: value for key, value in group.items() if key != "transfer_bytes_per_block"} for group in groups]
    for retained in ({"conv_shape", "state_bytes"}, {"conv_shape"}, {"state_bytes"}, set()):
        for accurate, pinned in ((True, True), (False, True), (False, False)):
            evidence = json.loads(resources["runtime_memory"]["provenance"])
            for artifact in evidence["artifacts"]:
                rank = artifact["evidence"]
                if rank["kind"] != "worker":
                    continue
                split = rank["cache"]["nixl_transfer"]
                if not pinned:
                    del split["source_files"]
                for key in ("conv_shape", "state_bytes"):
                    if key not in retained:
                        del split[key]
                    elif not accurate:
                        split[key][-1] += 1
                artifact["sha256"] = hashlib.sha256((json.dumps(rank, sort_keys=True) + "\n").encode()).hexdigest()
            source = (json.dumps(evidence), None, "auto")
            _runtime.GroupedPdObservation("prefill", source, groups=json.dumps(omitted))
            for altered in (False, True):
                declared = [
                    {**g, "transfer_bytes_per_block": g["transfer_bytes_per_block"] + int(altered)} for g in groups
                ]
                if pinned and ((retained and not accurate) or (len(retained) == 2 and altered)):
                    with pytest.raises(ValueError, match="transfer_bytes_per_block"):
                        _runtime.GroupedPdObservation("prefill", source, groups=json.dumps(declared))
                else:
                    _runtime.GroupedPdObservation("prefill", source, groups=json.dumps(declared))


@pytest.mark.parametrize("discriminator", ["configuration", "attempt_id", "bundle_sha256"])
@pytest.mark.parametrize("schedulers_first", [True, False])
def test_detached_scheduler_layout_requires_an_identifiable_capture(discriminator, schedulers_first):
    from aisim import _runtime

    origin = {"configuration": "cfg", "attempt_id": "a", "bundle_sha256": "1" * 64}
    other = {**origin, discriminator: "2" * 64}
    partial = {key: value for key, value in origin.items() if key != discriminator}
    worker = {"phase": "decode", "dp_rank": 0, "kind": "worker"}
    scheduler = {**worker, "kind": "scheduler", "cache": {"kv_cache_layout": "HND"}}

    def layouts(workers, schedulers, *, bound=False):
        rows = schedulers + workers if schedulers_first else workers + schedulers[::-1]
        records = {"artifacts": [{"evidence": row} for row in rows]} if bound else rows
        projected = json.loads(_runtime.nixl_worker_observations(json.dumps(records)))
        return [row.get("gpu_cache_layout") for row in projected]

    workers = [{**worker, **origin}, {**worker, **other}]
    ambiguous = {**scheduler, **partial}
    identified = {**scheduler, **other, "cache": {"kv_cache_layout": "NHD"}}
    assert layouts(workers, [ambiguous]) == [None, None]
    assert layouts(workers, [ambiguous, identified]) == [None, "LBNHC"]
    assert layouts([workers[0], {**workers[1], "cache": identified["cache"]}], [ambiguous]) == [None, "LBNHC"]
    assert layouts(workers[:1], [ambiguous]) == ["LBHNC"]
    assert layouts(workers[:1], [ambiguous], bound=True) == ["LBHNC"]
    with pytest.raises(ValueError, match="kv_cache_layout"):
        layouts(workers[1:], [ambiguous, identified])

    # The third worker can belong to either capture. Only their common layout is established.
    workers.append({**worker, **partial})
    assert layouts(workers, [identified]) == [None, "LBNHC", None]
    assert layouts(workers, [{**scheduler, **origin}, identified]) == ["LBHNC", "LBNHC", None]
    assert layouts(workers, [{**scheduler, **origin}, {**scheduler, **other}]) == ["LBHNC"] * 3


def test_detached_partial_rows_reuse_their_identified_captures():
    from aisim import _runtime

    worker = {"kind": "worker", "phase": "decode", "dp_rank": 0}
    scheduler = {**worker, "kind": "scheduler"}
    workers = [{**worker, "configuration": name, "attempt_id": name, "bundle_sha256": name * 64} for name in "abc"] + [
        {**worker, "attempt_id": "b"}
    ]
    schedulers = [
        {**scheduler, "configuration": "a", "cache": {"kv_cache_layout": "NHD"}},
        {**scheduler, "bundle_sha256": "b" * 64, "cache": {"kv_cache_layout": "HND"}},
        {**scheduler, "phase": "prefill", "configuration": "c", "cache": {"kv_cache_layout": "HND"}},
        {**scheduler, "dp_rank": 1, "configuration": "c", "cache": {"kv_cache_layout": "NHD"}},
    ]
    for rows in [workers + schedulers, schedulers[::-1] + workers]:
        projected = json.loads(_runtime.nixl_worker_observations(json.dumps(rows)))
        assert [row.get("gpu_cache_layout") for row in projected] == ["LBNHC", "LBHNC", None, "LBHNC"]


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_compact_tp_workers_share_layout_when_one_omits_its_release(version):
    from aisim import _runtime

    common = {
        "configuration": "c",
        "attempt_id": "a",
        "bundle_sha256": "1" * 64,
        "kind": "worker",
        "phase": "decode",
        "dp_rank": 0,
    }
    left = {**common, "tp_rank": 0, "runtime": {"version": version}, "cache": {"kv_cache_layout": "HND"}}
    right = {**common, "tp_rank": 1, "cache": {"kv_cache_layout": "NHD"}}
    for records in ([left, right], [right, left]):
        with pytest.raises(ValueError, match="kv_cache_layout"):
            _runtime.nixl_worker_observations(json.dumps(records))
    right["dp_rank"] = 1
    assert len(json.loads(_runtime.nixl_worker_observations(json.dumps([left, right])))) == 2


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0", "0.33.0"])
def test_detached_worker_version_only_applies_to_its_executor(version):
    from aisim import _runtime

    common = {
        "kind": "worker",
        "configuration": "tp2",
        "attempt_id": "a",
        "bundle_sha256": "1" * 64,
        "phase": "decode",
        "dp_rank": 0,
    }
    left = {**common, "tp_rank": 0, "cache": {"kv_cache_layout": "HND"}}
    right = {**common, "tp_rank": 1, "cache": {"kv_cache_layout": "NHD"}}
    witness = {**common, "tp_rank": 2, "runtime": {"version": version}}

    def envelope(*workers, **fields):
        return json.dumps({"artifacts": [{"evidence": worker} for worker in workers], **fields})

    with pytest.raises(ValueError, match="kv_cache_layout"):
        _runtime.nixl_worker_observations(envelope(left, right, witness))
    with pytest.raises(ValueError, match="kv_cache_layout"):
        _runtime.nixl_worker_observations(envelope(left, right, runtime={"version": version}))
    labeled = {**left, "backend_version": version}
    assert len(json.loads(_runtime.nixl_worker_observations(envelope(labeled, right)))) == 2
    with pytest.raises(ValueError, match="kv_cache_layout"):
        _runtime.nixl_worker_observations(envelope(labeled, right, source="vllm_initialized_cache"))
    formal = {**labeled, "schema_name": "aisimulate_fpm_runtime_memory", "schema_version": 1}
    for rank, measured in [(formal, version), (labeled, None)]:
        workers = json.loads(_runtime.nixl_worker_observations(json.dumps([rank])))
        assert workers[0].get("runtime_version") == measured
        for source in [envelope(rank), json.dumps({"worker_observations": workers})]:
            selected = ("bfloat16", version, None, 1)
            _runtime.GroupedPdObservation("decode", (source, None, "auto"), selected, 1)
            other = ("bfloat16", "0.32.0" if version != "0.32.0" else "0.33.0", None, 1)
            if measured is None:
                _runtime.GroupedPdObservation("decode", (source, None, "auto"), other, 1)
            else:
                with pytest.raises(ValueError, match="vllm_version"):
                    _runtime.GroupedPdObservation("decode", (source, None, "auto"), other, 1)
    with pytest.raises(ValueError, match="kv_cache_layout"):
        _runtime.nixl_worker_observations(json.dumps([formal, right]))
    with pytest.raises(ValueError, match="vllm_version"):
        _runtime.nixl_worker_observations(json.dumps([{**formal, "runtime": {"version": "0.30.0"}}]))
    for key, value in (
        ("configuration", "other"),
        ("attempt_id", "b"),
        ("bundle_sha256", "2" * 64),
        ("phase", "prefill"),
        ("dp_rank", 1),
    ):
        unrelated = {**witness, key: value}
        for i, rows in [(0, [unrelated, left, right]), (2, [left, right, unrelated])]:
            projected = json.loads(_runtime.nixl_worker_observations(envelope(*rows)))
            assert projected == json.loads(_runtime.nixl_worker_observations(json.dumps(rows)))
            assert projected[i]["runtime_version"] == version
            assert all("runtime_version" not in row for j, row in enumerate(projected) if j != i)


@pytest.mark.parametrize("bundle", [None, "d" * 64])
def test_partial_worker_keeps_a_layout_independently_recorded_for_every_possible_capture(bundle):
    from aisim import _runtime

    common = {"kind": "worker", "phase": "decode", "dp_rank": 0, "bundle_sha256": bundle}
    a = {**common, "configuration": "A", "attempt_id": "X", "tp_rank": 0}
    b = {**common, "configuration": "B", "tp_rank": 0}
    worker = {**common, "attempt_id": "X", "tp_rank": 1}
    for left, right, expected in (
        ("HND", "HND", "LBHNC"),
        ("HND", "NHD", None),
        ("HND", None, None),
        (None, "HND", None),
    ):
        schedulers = [
            {**row, "kind": "scheduler", "cache": {"kv_cache_layout": layout}}
            for row, layout in ((a, left), (b, right))
            if layout
        ]
        for rows in ([a, b, worker, *schedulers], [*schedulers, a, b, worker]):
            projected = json.loads(_runtime.nixl_worker_observations(json.dumps(rows)))
            assert projected[2].get("gpu_cache_layout") == expected


def test_single_role_worker_capture_retains_its_role_after_compaction(tmp_path):
    from collector.fpm_forward.runtime_observations import validate_observations

    from aisim import _runtime
    from aisim.support.finalization import _merge_resources

    _, index, launch = _campaign(tmp_path, worker_type="prefill")
    cell = validate_observations(index, {"tp2": launch})["tp2"]["resources"]
    compact = _merge_resources([cell], {}, source_references=True)
    for observation in (cell, compact):
        evidence = (observation["runtime_memory"]["provenance"], None, "auto")
        _runtime.GroupedPdObservation("prefill", evidence)
        with pytest.raises(ValueError, match="no bound collection phase for decode"):
            _runtime.GroupedPdObservation("decode", evidence)


def test_probe_public_preview_does_not_need_geometry_or_execute_bundle(tmp_path, capsys, monkeypatch):
    checkpoint, index, _ = _campaign(tmp_path)
    from collector.fpm_forward import runtime_probe

    calls = []

    def probe(configurations, **kwargs):
        calls.append((configurations, kwargs))
        return {"status": "preview", "configurations": {key: {"status": "preview"} for key in configurations}}

    monkeypatch.setattr(runtime_probe, "probe_runtime", probe)
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(tmp_path / "preview"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    facts, options = calls[0]
    assert set(facts) == {"tp2", "incomplete"}
    assert all(value["topology"]["tp"] == 2 for value in facts.values())
    assert all("cache_groups" not in str(value) for value in facts.values())
    assert options["execute"] is False
    assert facts["tp2"]["collection"]["prefill_cudagraph_policy"] == "runtime"


@pytest.mark.parametrize("flag,value", [("--cpus-per-task", "32"), ("--cpu-bind", "none")])
@pytest.mark.parametrize("checkpoint_policy", [True, False])
def test_public_probe_partial_resume_recovers_saved_policy_before_validation(
    tmp_path, capsys, monkeypatch, flag, value, checkpoint_policy
):
    from collector.fpm_forward import runtime_probe

    checkpoint, index, launch = _campaign(tmp_path, cpu_policy=(32, "none"))
    from aisim.support import versioning

    monkeypatch.setattr(
        versioning,
        "detect_runtime_versions",
        lambda deployment, **__: {"backend_version": launch["identity"]["framework_version"]},
    )
    if checkpoint_policy:
        assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
        capsys.readouterr()
        state = _load(checkpoint)
        state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
        acceptance = state.configurations["tp2"].acceptance
    else:
        state = _load(checkpoint)
        save_checkpoint(
            checkpoint,
            patch={
                "configurations": {
                    "tp2": {"inputs": {"collection_deployment": {"cpus_per_task": None, "cpu_bind": None}}}
                }
            },
            expected_revision=state.revision,
            accept=[],
        )
    calls = []

    def reused(configurations, **kwargs):
        calls.append((configurations, kwargs))
        return {"status": "completed", "configurations": {"tp2": {"status": "completed", "resumed": True}}}

    monkeypatch.setattr(runtime_probe, "probe_runtime", reused)
    original = _load(checkpoint).configurations["tp2"].draft_request
    before = {path: path.read_bytes() for path in index.parent.rglob("*") if path.is_file()}
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(index.parent),
                "--execute",
                "--resume",
                flag,
                value,
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(calls) == 1
    assert calls[0][0]["tp2"]["deployment"] == launch["deployment"]
    state = _load(checkpoint)
    assert state.configurations["tp2"].draft_request == original
    assert state.configurations["tp2"].inputs["collection_deployment"] == launch["deployment"]
    if checkpoint_policy:
        assert state.configurations["tp2"].acceptance == acceptance
        assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize(
    "hardware,message",
    [
        ({}, "hardware YAML string"),
        ("node: [", "invalid hardware YAML"),
        ("null", "requires gpu and node mappings"),
        (
            "gpu: {mem_capacity: 100, sm_version: 103}\nnode: {num_gpus_per_node: 0}\n",
            "node.num_gpus_per_node must be a positive integer",
        ),
        (
            "gpu: {mem_capacity: 200000000000, sm_version: 100}\nnode: {num_gpus_per_node: 1}\n",
            "--sm differs from system_spec.gpu.sm_version",
        ),
    ],
)
def test_probe_rejects_invalid_explicit_hardware(tmp_path, hardware, message):
    from aisim.support.runtime import checkpoint_launch

    checkpoint, _, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    state.configurations["tp2"].draft_request["system_spec"] = hardware
    with pytest.raises(ValueError, match=message):
        checkpoint_launch(state, "tp2", checkpoint)


@pytest.mark.parametrize("custom_hardware", [False, True])
def test_real_public_preview_parses_bundle_without_executing_python(tmp_path, capsys, custom_hardware):
    checkpoint, index, _ = _campaign(tmp_path)
    if custom_hardware:
        state = _load(checkpoint)
        save_checkpoint(
            checkpoint,
            patch={
                "configurations": {
                    "tp2": {
                        "draft_request": {
                            "system_spec": "gpu: {mem_capacity: 200000000000, sm_version: 103}\n"
                            "node: {num_gpus_per_node: 1}\n"
                        }
                    }
                }
            },
            expected_revision=state.revision,
            accept=[],
        )
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(tmp_path / "preview"),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "preview"
    assert set(result["configurations"]["tp2"]["phases"]) == {"prefill", "decode"}
    preview = tmp_path / "preview"
    launch = json.loads((preview / "probe-plan.json").read_text())["configurations"]["tp2"]
    if custom_hardware:
        assert launch["system_spec"]["node"]["num_gpus_per_node"] == 1
        manifests = list((preview / "previews").glob("*/*/*/k8s_deploy.yaml"))
        assert len(manifests) == 2
        from collector.fpm_forward import runner

        assert all(runner._expected_nodes(path) == 2 for path in manifests)
    else:
        assert "system_spec" not in launch


@pytest.mark.parametrize("workload", [None, {"input_tokens": 1024, "output_tokens": 128}])
def test_launch_only_preview_preserves_workload_without_validating_it(tmp_path, capsys, workload):
    checkpoint, index, _ = _campaign(tmp_path, context_length=512)
    state = _load(checkpoint)
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": {"workload": workload, "search": {"context_length": 512}}}}},
        expected_revision=state.revision,
        accept=[],
    )
    draft = copy.deepcopy(state.configurations["tp2"].draft_request)
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(tmp_path / "preview"),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert set(result["configurations"]["tp2"]["phases"]) == {"prefill", "decode"}
    assert _load(checkpoint).configurations["tp2"].draft_request == draft
    with pytest.raises(ValueError, match="input and output tokens"):
        SupportRequest.model_validate(draft)
    # Import reaches real simulation validation, retaining the user's pending
    # workload rather than inventing a smaller synthetic request.
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert "input and output tokens" in str(result["configurations"]["tp2"]["diagnostics"])
    assert _load(checkpoint).configurations["tp2"].draft_request == draft


@pytest.mark.parametrize(
    ("section", "field", "value", "diagnostic"),
    [
        ("search", "context_length", 0, "context_length"),
        ("search", "attention_data_parallel", 2, "topology"),
        ("collection", "max_num_tokens", 1, "max_num_tokens"),
        ("identity", "model_revision", "main", "pinned revision"),
    ],
)
def test_launch_only_preview_still_rejects_invalid_launch_choices(tmp_path, capsys, section, field, value, diagnostic):
    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": {"workload": None, section: {field: value}}}}},
        expected_revision=state.revision,
        accept=[],
    )
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(tmp_path / "preview"),
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert diagnostic in str(result["configurations"]["tp2"])


def test_probe_preserves_symlinked_config_directory_for_adjacent_sources(tmp_path, capsys):
    from aisim.support.runtime import checkpoint_launch

    checkpoint, index, launch = _campaign(tmp_path)
    snapshot = tmp_path / "hf-snapshot"
    snapshot.mkdir()
    model = snapshot / "config.json"
    model.symlink_to(launch["model_config"]["path"])
    blob = tmp_path / "sidecar-blob"
    _write(blob, {"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "none"}})
    (snapshot / "hf_quant_config.json").symlink_to(blob)
    state = _load(checkpoint)
    state, _ = save_checkpoint(
        checkpoint, patch={"inputs": {"model_config": str(model)}}, expected_revision=state.revision, accept=[]
    )
    _, facts, _ = checkpoint_launch(state, "tp2", checkpoint)
    assert facts["model_config"]["path"] == str(model)
    assert facts["model_config"]["sha256"] == launch["model_config"]["sha256"]
    assert facts["model_config"]["source_files"] == {
        "hf_quant_config.json": hashlib.sha256(blob.read_bytes()).hexdigest()
    }
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(tmp_path / "preview"),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert set(result["configurations"]["tp2"]["phases"]) == {"prefill", "decode"}


def test_incomplete_legacy_profile_can_be_saved_incrementally(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"worker": {"draft_request": {"fpm_profile": {"model": "example/model"}}}}},
        expected_revision=None,
        accept=[],
    )
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"worker": {"draft_request": {"fpm_profile": {"model_revision": "abc123"}}}}},
        expected_revision=state.revision,
        accept=[],
    )
    assert state.revision == 2
    assert state.configurations["worker"].draft_request == {
        "fpm_profile": {"model": "example/model", "model_revision": "abc123"}
    }
    assert state.configurations["worker"].acceptance is None


@pytest.mark.parametrize("remove_profile", [False, True])
def test_changed_scheduler_can_be_saved_and_probed_before_fresh_import(tmp_path, capsys, remove_profile):
    checkpoint, index, request, _ = _imported(tmp_path, capsys)
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    accepted = state.configurations["tp2"].acceptance.model_dump(mode="json")
    draft = {"collection": {"max_num_tokens": 2048}}
    if remove_profile:
        draft["fpm_profile"] = None
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": draft}}},
        expected_revision=state.revision,
        accept=[],
    )
    saved = state.configurations["tp2"]
    assert saved.draft_request["collection"]["max_num_tokens"] == 2048
    assert saved.acceptance is None
    assert saved.history[-1]["acceptance"] == accepted
    if not remove_profile:
        assert saved.draft_request["fpm_profile"] == request.fpm_profile.model_dump(mode="json", exclude_none=True)
        # A second edit to an already incomplete request cannot rewrite the
        # observations or discard source hashes in the imported provenance.
        edited = copy.deepcopy(saved.draft_request)
        runtime = edited["fpm_profile"]["deployments"][0]["resources"]["runtime_memory"]
        provenance = json.loads(runtime["provenance"])
        provenance["observed_resources"]["runtime_memory"]["kv_cache_bytes"] = 1
        provenance["source_artifacts"] = []
        runtime["provenance"] = json.dumps(provenance)
        state, _ = save_checkpoint(
            checkpoint,
            patch={"configurations": {"tp2": {"draft_request": edited}}},
            expected_revision=state.revision,
            accept=[],
        )
        assert state.configurations["tp2"].draft_request["fpm_profile"] == saved.draft_request["fpm_profile"]
    with pytest.raises(ValueError):
        save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(tmp_path / "preview"),
            ]
        )
        == 0
    )
    capsys.readouterr()
    # A separate synthetic probe captures the selected scheduler envelope.
    fresh = tmp_path / "fresh-probe"
    shutil.copytree(index.parent, fresh)
    fresh_index = fresh / index.name
    document = json.loads(fresh_index.read_text())
    entry = document["configurations"]["tp2"]
    entry["launch"]["collection"]["max_num_batched_tokens"] = 2048
    for phase in entry["attempts"][0]["phases"].values():
        for ref in [phase["launch_manifest"], *phase["artifacts"]]:
            path = fresh / ref["path"]
            record = json.loads(path.read_text())
            record["launch"] = entry["launch"]
            if "resolved_config" in record:
                record["resolved_config"]["scheduler_config"]["max_num_batched_tokens"] = 2048
            _write(path, record)
            ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(fresh_index, document)
    assert _import(checkpoint, fresh_index, tmp_path / "new-drafts", configurations=["tp2"]) == 0
    capsys.readouterr()
    state = _load(checkpoint)
    assert state.configurations["tp2"].acceptance is None
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]


def test_failed_reimport_keeps_accepted_profile_and_historical_error_evidence(tmp_path, capsys):
    checkpoint, index, _, _ = _imported(tmp_path, capsys)
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    previous = copy.deepcopy(state.configurations["tp2"])
    valid = index.read_bytes()
    document = json.loads(valid)
    document["configurations"]["tp2"]["attempts"] = []
    _write(index, document)
    failed = tmp_path / "failed-drafts"
    assert _import(checkpoint, index, failed, configurations=["tp2"]) == 1
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    state = _load(checkpoint)
    saved = state.configurations["tp2"]
    assert saved.acceptance == previous.acceptance
    assert saved.draft_request == previous.draft_request
    assert saved.progress.status == "blocked"
    assert saved.progress.blockers == result["diagnostics"]
    assert result["diagnostics"]
    refs = {key: ref for key, ref in saved.artifacts.items() if key not in previous.artifacts}
    assert refs and all(ref.archived and ref.sha256 for ref in refs.values())
    assert saved.history[-1]["validation"] == result["validation"]
    assert saved.history[-1]["sha256"] == hashlib.sha256(Path(result["validation"]).read_bytes()).hexdigest()
    assert cli.main(["onboard", "resume", "--checkpoint", str(checkpoint)]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["configurations"]["tp2"]["profile_accepted"]
    assert resumed["configurations"]["tp2"]["reported_progress"]["blockers"] == result["diagnostics"]
    # Changing failed-attempt files cannot invalidate the independently accepted snapshot.
    for ref in refs.values():
        (checkpoint.parent / ref.path).write_text("changed failed historical evidence")
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    assert report(state, checkpoint)["configurations"]["tp2"]["reported_progress"]["blockers"] == result["diagnostics"]
    index.write_bytes(valid)
    assert _import(checkpoint, index, tmp_path / "replacement-drafts", configurations=["tp2"]) == 0
    capsys.readouterr()
    saved = _load(checkpoint).configurations["tp2"]
    assert saved.acceptance is None
    assert any(item.get("acceptance") == previous.acceptance.model_dump(mode="json") for item in saved.history)


def test_changed_inputs_archive_acceptance_even_when_draft_is_unchanged(tmp_path, capsys):
    checkpoint, _, _, _ = _imported(tmp_path, capsys)
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    previous = copy.deepcopy(state.configurations["tp2"])
    state, _ = save_checkpoint(
        checkpoint,
        patch={
            "configurations": {
                "tp2": {
                    "inputs": {"collection_deployment": {"image": "changed@sha256:" + "d" * 64}},
                    "progress": {
                        "status": "blocked",
                        "blockers": ["Fresh image needs compatible observations."],
                        "next_action": "Run the selected image's probe.",
                    },
                }
            }
        },
        expected_revision=state.revision,
        accept=[],
    )
    saved = state.configurations["tp2"]
    assert saved.draft_request == previous.draft_request
    assert saved.acceptance is None
    history = saved.history[-1]
    assert history["acceptance"] == previous.acceptance.model_dump(mode="json")
    assert history["draft_request"] == previous.draft_request
    assert history["inputs"] == previous.inputs
    assert saved.progress.status == "blocked"
    assert saved.progress.blockers == ["Fresh image needs compatible observations."]


def test_unknown_geometry_does_not_mask_missing_explicit_topology(tmp_path, capsys):
    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": {"search": {"tensor_parallel": None}}}}},
        expected_revision=state.revision,
        accept=[],
    )
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--instrumentation",
                str(index.parent / "manifest.yaml"),
                "--output-dir",
                str(tmp_path / "preview"),
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert "tensor_parallel" in str(result["configurations"]["tp2"]["diagnostics"])


def _imported(
    tmp_path,
    capsys,
    *,
    capacity_multiplier=1,
    context_length=None,
    tp=2,
    worker_type=None,
    model=None,
    resource_overrides=None,
    page_bytes=128,
    block_tokens=(16, 16),
    layout="attention",
    decode_prefix_caching=True,
    warmup_iterations=None,
):
    checkpoint, index, _ = _campaign(
        tmp_path,
        capacity_multiplier=capacity_multiplier,
        context_length=context_length,
        tp=tp,
        worker_type=worker_type,
        model=model,
        resource_overrides=resource_overrides,
        page_bytes=page_bytes,
        block_tokens=block_tokens,
        layout=layout,
        decode_prefix_caching=decode_prefix_caching,
        warmup_iterations=warmup_iterations,
    )
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)
    state = _load(checkpoint)
    request = SupportRequest.model_validate(state.configurations["tp2"].draft_request)
    return checkpoint, index, request, result["configurations"]["tp2"]


def test_public_worker_model_and_its_snapshot_alias_survive_finalization(tmp_path, capsys):
    from collector.fpm_forward.runtime_observations import validate_observations

    from aisim import _runtime
    from aisim.support.finalization import _merge_resources
    from aisim.support.runtime import runtime_probe_manifest

    name = "example/model"
    checkpoint, index, launch = _campaign(tmp_path, model=name)
    snapshot = f"/worker/cache/models--example--model/snapshots/{launch['identity']['model_revision']}"
    _mutate(index, lambda row: row["resolved_config"]["model_config"].update(model=snapshot))
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    request = SupportRequest.from_yaml(result["request"])
    probe = runtime_probe_manifest(request)
    assert probe["nixl_observation"]["runtime_settings"]["model_config"]["model"] == snapshot
    assert "launch" not in probe["nixl_observation"]
    evidence = validate_observations(index, {"tp2": launch})["tp2"]
    assert evidence["status"] == "complete", evidence["diagnostics"]
    assert evidence["provenance"]["launch"]["identity"]["model"] == name
    resources = evidence["resources"]
    receipts = [json.dumps(probe), resources["runtime_memory"]["provenance"]]
    for compact in (False, True):
        combined = _merge_resources([resources], {"runtime_probe": probe}, source_references=compact)
        receipts.append(combined["runtime_memory"]["provenance"])
    for phase in ("prefill", "decode"):
        for receipt in receipts:
            _runtime.GroupedPdObservation(phase, (receipt, None, "auto"))


@pytest.mark.parametrize(
    ("configured", "launched", "flag"),
    [(0, 0, ["--fpm-warmup-iterations", "0"]), (None, 5, None)],
    ids=["set", "default"],
)
def test_warmup_iterations_flow_from_the_checkpoint_to_the_launch_and_the_collector_command(
    tmp_path, capsys, configured, launched, flag
):
    from aisim.support.fpm import fpm_cli_args
    from aisim.support.runtime import checkpoint_launch

    # Import succeeds only when the launch from the checkpoint inputs equals the launch that the probe saved.
    checkpoint, _, request, _ = _imported(tmp_path, capsys, warmup_iterations=configured)
    _, launch, _ = checkpoint_launch(_load(checkpoint), "tp2", checkpoint)
    assert launch["collection"]["warmup_iterations"] == launched
    assert request.collection.warmup_iterations == configured
    command = fpm_cli_args(request, output_dir=tmp_path / "c", plan_only=True)
    if flag is None:
        assert "--fpm-warmup-iterations" not in command
    else:
        position = command.index("--fpm-warmup-iterations")
        assert command[position : position + 2] == flag


def test_request_without_warmup_iterations_keeps_its_identity(tmp_path):
    from aisim.support.plan import request_id

    checkpoint, _, _ = _campaign(tmp_path, model="example/model")
    payload = _load(checkpoint).configurations["tp2"].draft_request
    request = SupportRequest.model_validate(payload)
    for dumped in (request.model_dump(mode="json"), request.model_dump(mode="json", exclude_none=True)):
        assert "warmup_iterations" not in dumped["collection"]
    # Computed before the field existed, so a saved request without it keeps the identity of its collection.
    assert request_id(request) == "onboarding-5c6d7d093c812afbd24896bf52f326ae41372178b176eff2c0dd2d9d6ab8676a"
    warmed = SupportRequest.model_validate({**payload, "collection": {**payload["collection"], "warmup_iterations": 0}})
    assert request_id(warmed) != request_id(request)


def _with_warmup_iterations(request, value):
    payload = request.model_dump(mode="json")
    payload["collection"]["warmup_iterations"] = value
    return SupportRequest.model_validate(payload)


def _probe_launch(request):
    from collector.fpm_forward.runtime_instrumentation import read_json

    from aisim.support.runtime import runtime_probe_manifest

    manifest = runtime_probe_manifest(request)
    return read_json(Path(manifest["observations_index"]))["configurations"][manifest["configuration"]]["launch"]


def test_warmup_iterations_edit_after_the_probe_needs_a_fresh_probe(tmp_path, capsys):
    from aisim.support.runtime import verify_runtime_profile

    _, _, request, _ = _imported(tmp_path, capsys, warmup_iterations=0)
    assert verify_runtime_profile(request) is not None
    # Without a count the request compares as the collector default, which differs from the 0 of the launch.
    for other in (5, None):
        with pytest.raises(ValueError, match="runtime-affecting draft edits require a compatible fresh probe"):
            verify_runtime_profile(_with_warmup_iterations(request, other))


def test_request_without_a_warmup_count_verifies_against_a_launch_with_the_default(tmp_path, capsys):
    from aisim.support.runtime import verify_runtime_profile

    # The probe launch holds the collector default when the request names no count.
    _, _, request, _ = _imported(tmp_path, capsys)
    assert request.collection.warmup_iterations is None
    assert _probe_launch(request)["collection"]["warmup_iterations"] == 5
    assert verify_runtime_profile(request) is not None
    assert verify_runtime_profile(_with_warmup_iterations(request, 5)) is not None


def test_request_launch_leaves_a_launch_without_the_count_as_it_is(tmp_path, capsys):
    from aisim.support.runtime import _request_launch

    _, _, request, _ = _imported(tmp_path, capsys, warmup_iterations=0)
    launch = copy.deepcopy(_probe_launch(request))
    del launch["collection"]["warmup_iterations"]
    assert request.collection.warmup_iterations == 0
    assert _request_launch(request, launch) == launch


# The dense probe fixture measures two full-attention groups of 128 bytes per 16-token block: 16 bytes per token.
_LINEAR_CLAIM = {"kv_bytes_per_token": 16}


def test_matching_linear_claim_is_imported_and_accepted_as_a_linear_profile(tmp_path, capsys):
    from aisim.support.runtime import runtime_probe_manifest, verify_runtime_profile

    checkpoint, _, request, result = _imported(tmp_path, capsys, resource_overrides=_LINEAR_CLAIM)
    resources = request.profile_deployment().resources
    assert resources.cache_layout == "linear" and resources.kv_bytes_per_token == 16 and not resources.cache_groups
    # The import result names the layout outcome of the claim with the reason that the profile provenance keeps.
    assert result["cache_layout_reason"] == (
        "linear: import wrote the linear layout because the supplied kv_bytes_per_token matched the measured "
        "full-attention groups"
    )
    assert json.loads(request.fpm_profile.provenance)["cache_layout_reason"] == result["cache_layout_reason"]
    # The probe manifest records the evidence, which stays grouped.
    assert runtime_probe_manifest(request)["observed_resources"]["cache_layout"] == "grouped"
    verify_runtime_profile(request)
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]


def test_linear_layout_claim_with_a_fractional_measurement_is_imported_as_grouped(tmp_path, capsys):
    # The probe measures two full-attention groups of 100 bytes per 16-token block: 25/4 bytes per token each, as
    # the 25-byte page per 4-token block in test_support_config_profile.py, and 25/2 in all. A linear profile needs
    # a whole number.
    _, _, request, result = _imported(tmp_path, capsys, page_bytes=100, resource_overrides={"cache_layout": "linear"})
    assert request.profile_deployment().resources.cache_layout == "grouped"
    reason = (
        "grouped: the supplied cache_layout matched the measured full-attention groups, but the measured bytes per "
        "token, 25/2, are not a whole number"
    )
    assert json.loads(request.fpm_profile.provenance)["cache_layout_reason"] == reason
    # The command exits 0. Its result names the grouped outcome, and import.json holds the same result.
    assert result["cache_layout_reason"] == reason
    assert json.loads((tmp_path / "drafts" / "import.json").read_text())["configurations"]["tp2"] == result


def _linear_hint(kv_bytes_per_token):
    return (
        f"a linear layout describes this measurement exactly (kv_bytes_per_token={kv_bytes_per_token}); to get a "
        "linear profile, add cache_layout: linear to inputs.resource_overrides of this configuration in the checkpoint "
        "and run onboard import-observations again into a fresh --output-dir"
    )


_LINEAR_HINT = _linear_hint(16)

# The two full-attention groups that the dense probe fixture measures, as a cache_groups claim.
_DENSE_GROUPS = [
    {
        "name": f"runtime_group_{index}",
        "kind": "attention",
        "num_layers": 1,
        "block_size_tokens": 16,
        "page_size_bytes": 128,
        "sliding_window": None,
    }
    for index in range(2)
]


def test_import_names_the_linear_layout_when_no_claim_was_typed(tmp_path, capsys):
    checkpoint, _, request, result = _imported(tmp_path, capsys)
    assert request.profile_deployment().resources.cache_layout == "grouped"
    assert result["linear_layout_hint"] == _LINEAR_HINT and "cache_layout_reason" not in result
    assert json.loads((tmp_path / "drafts" / "import.json").read_text())["configurations"]["tp2"] == result
    # The hint is no part of the profile, the validation record or the checkpoint, so no saved file changes.
    assert "linear_layout_hint" not in request.fpm_profile.provenance
    assert "linear_layout_hint" not in Path(result["validation"]).read_text()
    assert "linear_layout_hint" not in checkpoint.read_text()


def test_linear_hint_names_the_bytes_per_token_of_the_measurement(tmp_path, capsys):
    # Two full-attention groups of 128-byte pages per 2-token block: 128 / 2 + 128 / 2 = 128 bytes per token.
    _, _, _, result = _imported(tmp_path, capsys, block_tokens=(2, 2))
    assert result["linear_layout_hint"] == _linear_hint(128 // 2 + 128 // 2)


def test_an_override_that_is_no_layout_claim_keeps_the_linear_hint(tmp_path, capsys):
    _, _, _, result = _imported(tmp_path, capsys, resource_overrides={"max_num_tokens": 1024})
    assert result["linear_layout_hint"] == _LINEAR_HINT


def test_a_shared_layout_claim_gives_no_linear_hint(tmp_path, capsys):
    # The import reads the shared inputs of the checkpoint together with those of the configuration.
    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={"inputs": {"resource_overrides": {"cache_layout": "linear"}}},
        expected_revision=state.revision,
        accept=[],
    )
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    assert result["cache_layout_reason"].startswith("linear: ") and "linear_layout_hint" not in result


@pytest.mark.parametrize(
    "arguments",
    [
        {"resource_overrides": {"cache_layout": "linear"}},
        {"resource_overrides": {"kv_bytes_per_token": 16}},
        {"resource_overrides": {"cache_layout": "grouped"}},
        {"resource_overrides": {"cache_groups": _DENSE_GROUPS}},
        {"block_tokens": (16, 32)},  # two block sizes have no linear form
        {"page_bytes": 100},  # 25/2 bytes per token are no whole number
        {"layout": "mamba_hybrid"},  # state groups have no linear form
    ],
)
def test_import_gives_no_linear_hint_when_it_does_not_apply(tmp_path, capsys, arguments):
    _, _, _, result = _imported(tmp_path, capsys, **arguments)
    assert result["status"] == "complete" and "linear_layout_hint" not in result


def test_import_that_fails_after_its_records_pass_gives_no_linear_hint(tmp_path, capsys):
    # The records pass and hold the measured groups, but the draft refuses an override that differs from the probe.
    checkpoint, index, _ = _campaign(tmp_path, resource_overrides={"max_num_tokens": 999})
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 1
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    assert result["status"] == "incomplete"
    refusal = "resource_overrides.max_num_tokens=999 differs from the runtime probe's measured"
    assert refusal in str(result["diagnostics"])
    assert json.loads(Path(result["validation"]).read_text())["resources"]["cache_groups"]
    assert "linear_layout_hint" not in result


def test_following_the_linear_hint_gives_a_linear_profile(tmp_path, capsys):
    checkpoint, index, _, result = _imported(tmp_path, capsys)
    assert result["linear_layout_hint"] == _LINEAR_HINT
    # The hint, word by word: cache_layout: linear into inputs.resource_overrides of the configuration, with the
    # checkpoint command, then the same import into a fresh --output-dir.
    patch = tmp_path / "patch.json"
    _write(patch, {"configurations": {"tp2": {"inputs": {"resource_overrides": {"cache_layout": "linear"}}}}})
    revision = str(_load(checkpoint).revision)
    command = ["onboard", "checkpoint", "--file", str(checkpoint), "--update", str(patch)]
    assert cli.main([*command, "--expect-revision", revision]) == 0
    capsys.readouterr()
    assert _import(checkpoint, index, tmp_path / "again", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    assert "linear_layout_hint" not in result
    resources = SupportRequest.model_validate(_load(checkpoint).configurations["tp2"].draft_request)
    resources = resources.profile_deployment().resources
    assert resources.cache_layout == "linear" and resources.kv_bytes_per_token == 16 and not resources.cache_groups


def _copy_observation_configuration(index, name):
    document = json.loads(index.read_text())
    entry = copy.deepcopy(document["configurations"]["tp2"])

    def relabel(value):
        if isinstance(value, dict):
            return {key: name if key == "configuration" else relabel(item) for key, item in value.items()}
        return [relabel(item) for item in value] if isinstance(value, list) else value

    for phase in entry["attempts"][0]["phases"].values():
        for ref in [phase["launch_manifest"], *phase["artifacts"]]:
            source = index.parent / ref["path"]
            target = index.parent / name / ref["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix == ".json":
                _write(target, relabel(json.loads(source.read_text())))
            else:
                shutil.copyfile(source, target)
            ref.update(
                path=str(target.relative_to(index.parent)), sha256=hashlib.sha256(target.read_bytes()).hexdigest()
            )
    document["configurations"][name] = entry
    _write(index, document)


@pytest.mark.parametrize(
    ("concurrency", "window", "error"),
    [
        (1e308, True, "finite token capacity"),
        (10**400, True, "positive kv_cache_max_concurrency"),
        (10**400, False, "positive kv_cache_max_concurrency"),
    ],
    ids=["overflowing-product", "oversized-window-concurrency", "oversized-startup-concurrency"],
)
def test_import_keeps_valid_configuration_after_out_of_range_concurrency(tmp_path, capsys, concurrency, window, error):
    from .collector.test_runtime_observations import _window_attention

    checkpoint, index, _ = _campaign(tmp_path, layout="mamba_hybrid")
    _copy_observation_configuration(index, "incomplete")

    def edit(record):
        if window:
            _window_attention(record)
        if record["kind"] == "scheduler":
            record["cache"]["kv_cache_max_concurrency"] = concurrency
            if type(concurrency) is int:
                record["cache"]["kv_cache_size_tokens"] = concurrency * record["launch"]["collection"]["max_model_len"]

    _mutate(index, edit, configuration="incomplete")
    status = _import(checkpoint, index, tmp_path / "drafts", configurations=["incomplete", "tp2"])
    results = json.loads(capsys.readouterr().out)["configurations"]
    assert status == 1
    assert results["incomplete"]["status"] == "incomplete"
    assert error in results["incomplete"]["diagnostics"][0]
    assert results["tp2"]["status"] == "complete"
    state = _load(checkpoint)
    assert state.configurations["incomplete"].progress.status == "blocked"
    assert SupportRequest.model_validate(state.configurations["tp2"].draft_request).profile_deployment()


def test_each_configuration_of_an_import_gets_its_own_linear_hint(tmp_path, capsys):
    # A second configuration measures the same groups and types a claim; a third has no observations.
    checkpoint, index, _ = _campaign(tmp_path)
    _copy_observation_configuration(index, "claimed")
    state = _load(checkpoint)
    claimed = copy.deepcopy(state.configurations["tp2"].model_dump(mode="json"))
    claimed["inputs"]["resource_overrides"] = {"cache_layout": "linear"}
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"claimed": {key: claimed[key] for key in ("draft_request", "inputs")}}},
        expected_revision=state.revision,
        accept=[],
    )
    status = _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2", "claimed", "incomplete"])
    results = json.loads(capsys.readouterr().out)["configurations"]
    assert status == 1
    assert [results[name]["status"] for name in ("tp2", "claimed", "incomplete")] == [
        "complete",
        "complete",
        "incomplete",
    ]
    assert results["tp2"]["linear_layout_hint"] == _LINEAR_HINT
    assert results["claimed"]["cache_layout_reason"].startswith("linear: ")
    assert "linear_layout_hint" not in results["claimed"] and "linear_layout_hint" not in results["incomplete"]


def test_grouped_layout_claim_with_kv_bytes_per_token_is_imported_as_incomplete(tmp_path, capsys):
    # The campaign writes the overrides into the checkpoint without intake, as a hand-edited checkpoint does. The
    # fixture measures 16 bytes per token, so each claim alone matches the probe.
    overrides = {"cache_layout": "grouped", "kv_bytes_per_token": 16}
    checkpoint, index, _ = _campaign(tmp_path, resource_overrides=overrides)
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 1
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    assert result["status"] == "incomplete"
    assert "kv_bytes_per_token cannot be combined with grouped cache_layout" in result["diagnostics"]
    assert not _load(checkpoint).configurations["tp2"].draft_request.get("fpm_profile")


def test_linear_claim_on_groups_with_different_block_sizes_is_imported_as_grouped(tmp_path, capsys):
    # The two groups have 128-byte pages of 16 and 32 tokens: 8 + 4 = 12 bytes per token, so the claim matches. A
    # linear profile replays one block size, so import keeps the measured groups.
    checkpoint, _, request, result = _imported(
        tmp_path, capsys, block_tokens=(16, 32), resource_overrides={"kv_bytes_per_token": 12}
    )
    assert request.profile_deployment().resources.cache_layout == "grouped"
    reason = (
        "grouped: the supplied kv_bytes_per_token matched the measured full-attention groups, but cache groups "
        "runtime_group_0 and runtime_group_1 have different block sizes, 16 and 32 tokens"
    )
    assert json.loads(request.fpm_profile.provenance)["cache_layout_reason"] == reason
    assert result["cache_layout_reason"] == reason
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]


def test_linear_draft_with_a_changed_value_is_refused_at_acceptance(tmp_path, capsys):
    checkpoint, _, request, _ = _imported(tmp_path, capsys, resource_overrides=_LINEAR_CLAIM)
    payload = request.model_dump(mode="json", exclude_none=True)
    payload["fpm_profile"]["deployments"][0]["resources"]["kv_bytes_per_token"] = 17
    state = _load(checkpoint)
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": payload}}},
        expected_revision=state.revision,
        accept=[],
    )
    with pytest.raises(ValueError, match="runtime cache geometry or settings changed; a compatible fresh probe"):
        save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])


# The groups that the GLM-5.3-Flash TP4 probe fixture imports, as the import of its live vLLM 0.33.0 record gives them:
# four KDA groups with one prefill checkpoint block aligned to 16 tokens each, the 11 MLA and 11 indexer layers and the
# 11 tail layers. Every page is one pool block of 13,516,800 bytes. Only the tail takes no part in prefix caching. Each
# group holds the transfer bytes that the import computes for this cache shape.
_GLM_GROUPS = [
    {
        "name": f"runtime_group_{index}",
        "kind": "attention" if index == 4 else "state",
        "num_layers": layers,
        "block_size_tokens": 4 if index == 5 else 2176,
        "page_size_bytes": 13_516_800,
        "sliding_window": None,
        **({} if index == 4 else {"blocks_per_request": 1}),
        **({"prefill_checkpoint_blocks": 1, "prefill_checkpoint_alignment": 16} if index < 4 else {}),
        "prefix_cacheable": index != 5,
        "transfer_bytes_per_block": 21_978_496 if index == 4 else 92_288 if index == 5 else 9_768_960,
    }
    for index, layers in enumerate((9, 9, 8, 8, 22, 11))
]


def test_glm_state_groups_import_into_a_grouped_draft(tmp_path, capsys):
    from aisim.support.runtime import runtime_probe_manifest, verify_runtime_profile

    _, _, request, result = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    assert "transfer_bytes_reason" not in result
    resources = request.profile_deployment().resources
    assert resources.cache_layout == "grouped"
    groups = resources.cache_groups
    assert len(groups) == 6
    assert [group.kind for group in groups].count("state") == 5
    assert all(group.blocks_per_request == 1 for group in groups if group.kind == "state")
    assert [group.model_dump(mode="json") for group in groups] == _GLM_GROUPS
    runtime = resources.runtime_memory
    assert (runtime.enable_prefix_caching, runtime.mamba_cache_mode, runtime.hash_block_size_tokens) == (
        True,
        "align",
        2176,
    )
    assert verify_runtime_profile(request) is not None
    assert runtime_probe_manifest(request)["observed_resources"]["runtime_memory"]["mamba_cache_mode"] == "align"


@pytest.mark.parametrize("blocks", [1, 2])
def test_state_group_claim_must_match_blocks_per_request(tmp_path, capsys, blocks):
    # The exact claim imports, so blocks_per_request is the only difference that refuses the second one.
    claim = copy.deepcopy(_GLM_GROUPS)
    claim[0]["blocks_per_request"] = blocks
    checkpoint, index, _ = _campaign(tmp_path, tp=4, layout="glm_tp4", resource_overrides={"cache_groups": claim})
    status = _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"])
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    diagnostics = "\n".join(json.loads(Path(result["validation"]).read_text())["diagnostics"])
    if blocks == 1:
        assert (status, diagnostics) == (0, "")
    else:
        assert status == 1
        assert "resource_overrides.cache_groups" in diagnostics
        assert '"blocks_per_request":2' in diagnostics and "differs from the runtime probe's measured" in diagnostics


# The cache group fields that only the runtime probe import writes.
_PROBE_FIELDS = (
    "prefix_cacheable",
    "transfer_bytes_per_block",
    "prefill_checkpoint_blocks",
    "prefill_checkpoint_alignment",
)


@pytest.mark.parametrize(
    ("stated", "accepted"),
    [
        # The documented claim gives the geometry only, without the fields that only the probe import writes.
        ({}, True),
        # Stated fields must match the probe, and here they do: each KDA group has one block aligned to 16 tokens.
        (
            {
                "prefill_checkpoint_blocks": [1, 1, 1, 1, None, None],
                "prefill_checkpoint_alignment": [16, 16, 16, 16, None, None],
            },
            True,
        ),
        # The alignment differs from the probe.
        (
            {
                "prefill_checkpoint_blocks": [1, 1, 1, 1, None, None],
                "prefill_checkpoint_alignment": [32, 32, 32, 32, None, None],
            },
            False,
        ),
        # A field stated for one group is compared on every group, and the other groups then differ.
        ({"prefill_checkpoint_blocks": [1, None, None, None, None, None]}, False),
        # The stated marker matches the probe: only the tail ring takes no part in prefix caching.
        ({"prefix_cacheable": [True, True, True, True, True, False]}, True),
        ({"prefix_cacheable": [True] * 6}, False),
        ({"prefix_cacheable": [None, None, None, None, None, False]}, False),
        # The stated transfer bytes match the values that the import computes for this cache shape.
        ({"transfer_bytes_per_block": [9_768_960] * 4 + [21_978_496, 92_288]}, True),
        # The page is not the transfer size of a group.
        ({"transfer_bytes_per_block": [13_516_800] * 6}, False),
        ({"transfer_bytes_per_block": [None, None, None, None, 21_978_496, None]}, False),
    ],
)
def test_cache_group_claim_compares_probe_fields_only_when_stated(tmp_path, capsys, stated, accepted):
    claim = [{key: value for key, value in group.items() if key not in _PROBE_FIELDS} for group in _GLM_GROUPS]
    for field, values in stated.items():
        for group, value in zip(claim, values, strict=True):
            if value is not None:
                group[field] = value
    # The KDA specs prefill with FlashKDA: one checkpoint block aligned to 16 tokens.
    checkpoint, index, _ = _campaign(
        tmp_path, tp=4, layout="glm_tp4", checkpoint=(1, 16), resource_overrides={"cache_groups": claim}
    )
    status = _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"])
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    diagnostics = "\n".join(json.loads(Path(result["validation"]).read_text())["diagnostics"])
    if accepted:
        assert (status, diagnostics) == (0, "")
    else:
        assert status == 1
        assert "resource_overrides.cache_groups" in diagnostics
        assert "differs from the runtime probe's measured" in diagnostics


_TRANSFER_CLAIM = (
    "states transfer_bytes_per_block, but the runtime probe evidence holds no transfer_bytes_per_block for its cache "
    "groups; remove transfer_bytes_per_block from the override."
)


@pytest.mark.parametrize(
    ("groups", "wrong_geometry"),
    [([0], False), (range(6), False), ([0], True)],
    ids=["one_group", "every_group", "and_a_wrong_page"],
)
def test_cache_group_claim_with_transfer_bytes_is_refused_for_evidence_without_them(
    tmp_path, capsys, groups, wrong_geometry
):
    # A decode role that the probe ran without prefix caching. The import gives no transfer bytes for it, so a stated
    # value has no value to match. Without prefix caching a KDA block holds the whole context.
    claim = [{key: value for key, value in group.items() if key not in _PROBE_FIELDS} for group in _GLM_GROUPS]
    for group in claim[:4]:
        group["block_size_tokens"] = 1_048_576
    for index in groups:
        claim[index]["transfer_bytes_per_block"] = claim[index]["page_size_bytes"]
    if wrong_geometry:
        claim[1]["page_size_bytes"] += 1
    checkpoint, index, _ = _campaign(
        tmp_path,
        tp=4,
        layout="glm_tp4",
        checkpoint=(1, 16),
        worker_type="decode",
        decode_prefix_caching=False,
        resource_overrides={"cache_groups": claim},
    )
    status = _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"])
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    diagnostics = "\n".join(json.loads(Path(result["validation"]).read_text())["diagnostics"])
    assert status == 1
    if wrong_geometry:
        # Main's text names the measured groups, which shows the other difference too.
        assert "differs from the runtime probe's measured cache_groups=" in diagnostics
        assert _TRANSFER_CLAIM not in diagnostics
    else:
        assert _TRANSFER_CLAIM in diagnostics


@pytest.mark.parametrize(
    ("layout", "tp", "reason"),
    [
        ("mamba_hybrid", 2, "the cache is not one storage of whole block rows with one block stride"),
        ("attention", 2, "the record holds no hybrid cache evidence of vLLM 0.33.0"),
    ],
)
def test_import_result_gives_the_reason_for_a_draft_without_transfer_bytes(tmp_path, capsys, layout, tp, reason):
    _, _, request, result = _imported(tmp_path, capsys, tp=tp, layout=layout)
    assert all(group.transfer_bytes_per_block is None for group in request.profile_deployment().resources.cache_groups)
    assert result["transfer_bytes_reason"] == reason
    assert json.loads(Path(result["validation"]).read_text())["transfer_bytes_reason"] == reason


def test_cache_group_claim_with_transfer_bytes_against_evidence_without_groups_keeps_main_text():
    from aisim.support.config_profile import _observation_mismatch

    claim = [{**_GLM_GROUPS[4], "transfer_bytes_per_block": 1}]
    text = _observation_mismatch("cache_groups", claim, {"cache_layout": "linear", "kv_bytes_per_token": 512})
    assert ", but the runtime probe measured no cache_groups for its linear cache_layout;" in text
    assert "transfer_bytes_per_block from the override" not in text


@pytest.mark.parametrize("claim", [False, True])
def test_plan_names_the_cache_geometry_of_an_observed_profile(tmp_path, capsys, claim):
    _, _, request, files = _imported(
        tmp_path, capsys, capacity_multiplier=10, resource_overrides=_LINEAR_CLAIM if claim else None
    )
    assert request.profile_deployment().resources.cache_layout == ("linear" if claim else "grouped")
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    prerequisite = json.loads((root / "support-plan.json").read_text())["prerequisites"][0]
    # A linear profile has no cache groups. The grouped text stays as it was, so grouped outputs do not change.
    geometry = "cache geometry" if claim else "grouped geometry"
    assert prerequisite["status"] == "runtime_memory_resolved"
    assert prerequisite["detail"] == (
        f"Observed cache capacity and {geometry} are bound to this deployment and runtime envelope."
    )


def test_plan_admits_the_imported_glm_draft_at_its_observed_capacity(tmp_path, capsys):
    # The live GLM probe record leaves 13,696 usable pool blocks of 13,516,800 bytes. vLLM's startup check reserves,
    # for one request at its 1,048,576-token context, 482 attention blocks of 2,176 tokens, one block of the 4-token
    # tail ring, and 2 + c = 3 blocks (running, previous, checkpoint) in each of the four KDA groups of align mode,
    # whose spec has one prefill checkpoint block (v0.33.0 kv_cache_interface.py:1135-1141): 482 + 1 + 12 = 495.
    _, _, _, files = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    plan = json.loads((root / "support-plan.json").read_text())
    assert plan["prerequisites"][0]["status"] == "runtime_memory_resolved"
    assert plan["prerequisites"][0]["detail"] == (
        "Observed cache capacity and grouped geometry are bound to this deployment and runtime envelope."
    )
    assert plan["resources"]["request_peak_cache_bytes"] == 495 * 13_516_800
    assert plan["resources"]["total_kv_size_bytes"] == 13_696 * 13_516_800


@pytest.mark.parametrize("claim", [False, True], ids=["grouped", "linear"])
@pytest.mark.parametrize("block", [16, 256])
def test_generated_configs_replay_a_linear_runtime_profile_with_the_measured_block_size(tmp_path, capsys, block, claim):
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config import CorePredictionConfig, CoreRecommendationConfig
    from aisim.support.validation import _prediction_config

    _, _, request, files = _imported(
        tmp_path,
        capsys,
        capacity_multiplier=10,
        block_tokens=(block, block),
        resource_overrides={"cache_layout": "linear"} if claim else None,
    )
    assert request.profile_deployment().resources.cache_layout == ("linear" if claim else "grouped")
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    prediction = CorePredictionConfig.from_yaml(root / "predict/pilot.yaml")
    recommendation = CoreRecommendationConfig.from_yaml(root / "recommend/pilot.yaml")
    replay = CorePredictionConfig.model_validate(_prediction_config(request, root, tmp_path / "trace.jsonl"))
    # A grouped profile keeps its configuration: replay allocates from its measured groups.
    for config in (prediction, recommendation, replay):
        assert config.engine.workers.aggregated.kv_cache.block_size == (block if claim else None)
    for config in (prediction, replay):
        args = prediction_to_replay_spec(config).backend_deployment.agg_engine_args
        # 64 tokens is the vLLM default of replay.
        assert args["block_size"] == args["timing_model"]["config"]["kv_block_size"] == (block if claim else 64)


def test_role_config_of_a_linear_runtime_profile_has_the_measured_block_size(tmp_path, capsys):
    import yaml

    _, _, request, files = _imported(
        tmp_path,
        capsys,
        capacity_multiplier=10,
        worker_type="prefill",
        block_tokens=(256, 256),
        resource_overrides={"cache_layout": "linear"},
    )
    assert request.profile_deployment().resources.cache_layout == "linear"
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    worker = yaml.safe_load((root / "worker.yaml").read_text())["engine"]["workers"]["prefill"]
    assert worker["kv_cache"]["block_size"] == 256


@pytest.mark.parametrize("extra_tokens", [-1, 0, 1], ids=["one-below", "exact-fit", "one-above"])
def test_plan_accepts_an_exact_fit_of_observed_capacity_for_a_linear_profile(tmp_path, capsys, extra_tokens):
    # Twice the probe's blocks give 24064 bytes: 94 blocks of 16 tokens, so 1504 tokens at 16 bytes per token.
    _, _, request, files = _imported(
        tmp_path,
        capsys,
        capacity_multiplier=2,
        context_length=1504 + extra_tokens,
        resource_overrides=_LINEAR_CLAIM,
    )
    resources = request.profile_deployment().resources
    assert resources.cache_layout == "linear" and resources.runtime_memory.kv_cache_bytes == 24064
    root = tmp_path / "collection"
    command = ["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]
    if extra_tokens > 0:
        with pytest.raises(SystemExit) as error:
            cli.main(command)
        assert error.value.code == 2
        assert (
            "observed FPM resources leave insufficient rank-local KV capacity for the runtime context"
            in capsys.readouterr().err
        )
    else:
        # vLLM starts when one full-context request fills the observed capacity exactly.
        assert cli.main(command) == 0
        assert json.loads((root / "support-plan.json").read_text())["resources"]["total_kv_size_tokens"] == 1504


@pytest.mark.parametrize("memory_source", ["runtime", "declared"])
def test_grouped_peak_refusal_names_the_memory_source(tmp_path, capsys, memory_source):
    # Twice the probe's blocks give 24064 bytes, but a 1505-token request needs 95 blocks of 128 bytes in each of
    # the two groups: 24320 bytes.
    _, _, request, files = _imported(tmp_path, capsys, capacity_multiplier=2, context_length=1505)
    config = Path(files["request"])
    if memory_source == "declared":
        payload = request.model_dump(mode="json", exclude_none=True)
        resources = payload["fpm_profile"]["deployments"][0]["resources"]
        del resources["runtime_memory"]
        resources.update(weights_bytes=0, activations_bytes=0, runtime_overhead_bytes=0, comm_overhead_bytes=0)
        # Declared memory gets its KV budget from the GPU capacity, which these pages exceed.
        for group in resources["cache_groups"]:
            group["page_size_bytes"] = 2**40
        config = tmp_path / "declared.yaml"
        _write(config, payload)
    assert SupportRequest.from_yaml(config).profile_deployment().resources.memory_source == memory_source
    with pytest.raises(SystemExit) as error:
        cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(tmp_path / "collection")])
    assert error.value.code == 2
    word = "observed" if memory_source == "runtime" else "declared"
    assert (
        f"{word} FPM resources leave insufficient rank-local bytes for grouped cache peak allocation"
        in capsys.readouterr().err
    )


def _capacity_campaign(tmp_path, capsys, resource_overrides=None):
    """A 1500-token draft whose probe measured 378 pages of 128 bytes: 48384 bytes, shared by two groups."""
    checkpoint, _, request, _ = _imported(
        tmp_path, capsys, capacity_multiplier=4, context_length=1500, resource_overrides=resource_overrides
    )
    return checkpoint, request


def _capacity_override(checkpoint, request, capacity):
    """Register a capacity edit of the draft in its checkpoint, where it becomes a labeled user override."""
    payload = request.model_dump(mode="json", exclude_none=True)
    payload["fpm_profile"]["deployments"][0]["resources"]["runtime_memory"]["kv_cache_bytes"] = capacity
    state = _load(checkpoint)
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": payload}}},
        expected_revision=state.revision,
        accept=[],
    )
    return SupportRequest.model_validate(state.configurations["tp2"].draft_request)


def _plan_override(tmp_path, request):
    config = tmp_path / "override.yaml"
    _write(config, request.model_dump(mode="json", exclude_none=True))
    return ["onboard", "plan", "--config", str(config), "--output-dir", str(tmp_path / "collection")]


def test_measured_capacity_is_whole_linear_cache_blocks(tmp_path, capsys):
    from aisim.support.config_profile import linear_block_bytes
    from aisim.support.runtime import runtime_probe_manifest

    _, request = _capacity_campaign(tmp_path, capsys, _LINEAR_CLAIM)
    observed = runtime_probe_manifest(request)["observed_resources"]
    # 16 tokens fill one 128-byte page of each of the two groups, at 16 bytes per token.
    assert linear_block_bytes(observed) == 256
    assert observed["runtime_memory"]["kv_cache_bytes"] == 189 * 256
    assert request.profile_deployment().resources.runtime_memory.kv_cache_bytes == 189 * 256


@pytest.mark.parametrize("capacity", [24063, 24000])
def test_linear_capacity_override_must_be_whole_measured_blocks(tmp_path, capsys, capacity):
    from aisim.support.runtime import runtime_probe_manifest, verify_runtime_profile

    checkpoint, request = _capacity_campaign(tmp_path, capsys, _LINEAR_CLAIM)
    changed = _capacity_override(checkpoint, request, capacity)
    assert runtime_probe_manifest(changed)["user_overrides"]["runtime_memory.kv_cache_bytes"]["value"] == capacity
    # The plan counts 1503 or 1500 whole tokens, but 93 whole blocks in each group hold only 1488 tokens.
    with pytest.raises(ValueError) as error:
        verify_runtime_profile(changed)
    assert str(error.value) == (
        f"the runtime_memory.kv_cache_bytes override {capacity} is not a whole multiple of 256 bytes (16 tokens). "
        "That is the smallest capacity that fills whole cache blocks in every measured group. A linear runtime "
        "profile needs whole blocks. The nearest lower capacity of whole blocks is 23808 bytes"
    )
    # The refusal does not rewrite the draft.
    assert changed.profile_deployment().resources.runtime_memory.kv_cache_bytes == capacity


@pytest.mark.parametrize("blocks", [93, 94])
def test_linear_capacity_override_of_whole_blocks_plans_whole_blocks(tmp_path, capsys, blocks):
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, request = _capacity_campaign(tmp_path, capsys, _LINEAR_CLAIM)
    changed = _capacity_override(checkpoint, request, blocks * 256)
    verify_runtime_profile(changed)
    command = _plan_override(tmp_path, changed)
    if blocks == 93:
        # 93 blocks hold 1488 tokens, fewer than the 1500-token context.
        with pytest.raises(SystemExit) as error:
            cli.main(command)
        assert error.value.code == 2
        assert (
            "observed FPM resources leave insufficient rank-local KV capacity for the runtime context"
            in capsys.readouterr().err
        )
    else:
        assert cli.main(command) == 0
        plan = json.loads((tmp_path / "collection" / "support-plan.json").read_text())
        assert plan["resources"]["total_kv_size_tokens"] == 1504


def test_grouped_capacity_override_keeps_its_whole_block_plan_check(tmp_path, capsys):
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, request = _capacity_campaign(tmp_path, capsys)
    assert request.profile_deployment().resources.cache_layout == "grouped"
    changed = _capacity_override(checkpoint, request, 24063)
    # The grouped estimate already counts whole blocks, so acceptance takes the override.
    verify_runtime_profile(changed)
    with pytest.raises(SystemExit) as error:
        cli.main(_plan_override(tmp_path, changed))
    assert error.value.code == 2
    # A 1500-token request needs 94 pages of 128 bytes in each group: 24064 bytes.
    assert (
        "observed FPM resources leave insufficient rank-local bytes for grouped cache peak allocation"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("blocks", [490, 495], ids=["between_refused", "startup_count_admitted"])
def test_plan_admits_a_glm_capacity_only_from_the_startup_count(tmp_path, capsys, blocks):
    # One request at the 1,048,576-token context holds 482 attention blocks, one tail block and one block in each of
    # the four KDA groups between block boundaries: 487 blocks. vLLM's startup check reserves 2 + c = 3 blocks in each
    # KDA group of align mode (v0.33.0 kv_cache_interface.py:1135-1141): 495 blocks. A pool of 490 blocks lies between
    # the two counts, and the plan refuses it.
    checkpoint, _, request, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    changed = _capacity_override(checkpoint, request, blocks * 13_516_800)
    command = _plan_override(tmp_path, changed)
    if blocks == 490:
        with pytest.raises(SystemExit) as error:
            cli.main(command)
        assert error.value.code == 2
        assert (
            "observed FPM resources leave insufficient rank-local bytes for grouped cache peak allocation"
            in capsys.readouterr().err
        )
    else:
        assert cli.main(command) == 0
        plan = json.loads((tmp_path / "collection" / "support-plan.json").read_text())
        assert plan["resources"]["request_peak_cache_bytes"] == 495 * 13_516_800
        assert plan["resources"]["total_kv_size_bytes"] == 495 * 13_516_800


def test_saved_490_block_plan_verifies_with_the_historical_startup_bound(tmp_path, capsys):
    from aisim.support import plan

    checkpoint, _, request, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    earlier = _capacity_override(checkpoint, request, 490 * 13_516_800)
    root = tmp_path / "collection"
    manifest, files = plan._plan_documents(earlier, root, planner=plan._PlannerVersion.BEFORE_STATE_STARTUP_BOUND)
    assert manifest["resources"]["request_peak_cache_bytes"] == 487 * 13_516_800
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    plan.check_plan(earlier, root)
    assert all((root / name).read_bytes() == data for name, data in files.items())


@pytest.mark.parametrize("smoke", [False, True])
def test_historical_grouped_plan_repairs_files_with_retained_collection(tmp_path, capsys, smoke):
    from aisim.support import plan

    from .test_support_plan import _seed_verified_plan_archive

    _, _, request, _ = _imported(tmp_path, capsys, layout="mamba_hybrid", capacity_multiplier=10)
    root = tmp_path / "collection"
    historical, documents = plan._plan_documents(request, root, planner=plan._PlannerVersion.BEFORE_STATE_STARTUP_BOUND)
    current, _ = plan._plan_documents(request, root)
    assert historical["resources"]["request_peak_cache_bytes"] != current["resources"]["request_peak_cache_bytes"]
    for relative, content in documents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    _seed_verified_plan_archive(root, request, smoke=smoke)
    pilot = root / "predict/pilot.yaml"
    original = pilot.read_bytes()
    pilot.write_bytes(original + b"# edited\n")
    with pytest.raises(ValueError, match="modified"):
        plan.create_plan(request, root, overwrite=True)
    pilot.unlink()
    plan.check_plan(request, root, allow_missing=True)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert (
        cli.main(["onboard", "plan", "-c", str(root / "request.yaml"), "--output-dir", str(root), "--overwrite"]) == 0
    )
    assert pilot.read_bytes() == original
    assert {path: path.read_bytes() for path in before} == before
    assert json.loads((root / "support-plan.json").read_text()) == historical
    plan.check_plan(request, root, for_collection=True)


def test_archived_warm_grouped_plan_and_pilot_integrity(tmp_path, monkeypatch):
    import yaml

    from aisim.support.plan import check_plan

    # b7bd9b9849589a302c4945b20847b3ea4b186d2a emitted this request, plan and six files.
    # Rebind its absolute output directory and the checksums of files containing that path.
    fixture = Path(__file__).parents[1] / "fixtures/legacy_onboarding/grouped-warm-state"
    collection = tmp_path / "collection"
    shutil.copytree(fixture, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    old = "/archived-aisim/collection"

    def relocate(value):
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, str) and (value == old or value.startswith(old + "/")):
            return str(collection) + value[len(old) :]
        return value

    manifest = collection / "support-plan.json"
    plan = relocate(json.loads(manifest.read_bytes()))
    assert plan["resources"]["request_peak_cache_bytes"] == 1_792
    for relative, digest in plan["generated_files_sha256"].items():
        path = collection / relative
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        if old.encode() in data:
            if path.suffix == ".json":
                data = (json.dumps(relocate(json.loads(data)), indent=2, sort_keys=True) + "\n").encode()
            else:
                data = yaml.safe_dump(relocate(yaml.safe_load(data)), sort_keys=False).encode()
        path.write_bytes(data)
        plan["generated_files_sha256"][relative] = hashlib.sha256(data).hexdigest()
    manifest.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    request = SupportRequest.from_yaml(collection / "request.yaml")
    check_plan(request, collection)
    pilot = collection / "predict/pilot.yaml"
    pilot.write_bytes(pilot.read_bytes() + b"# edited\n")
    with pytest.raises(ValueError, match="modified"):
        check_plan(request, collection)


def test_glm_plan_saved_with_the_earlier_peak_bound_still_verifies(tmp_path, capsys):
    from aisim.support import plan as support_plan
    from aisim.support.plan import check_plan

    # The planner before the bound counted vLLM's startup blocks stored, for a request at the 1,048,576-token context,
    # 482 attention blocks of 2,176 tokens and the blocks_per_request of each state group: 1 block of the 4-token tail
    # ring (not one per 4 tokens of the context) and 1 block of each of the four KDA groups: 487 blocks.
    _, _, _, files = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    root = tmp_path / "collection"
    commands = support_plan._commands

    def earlier_commands(*args, **kwargs):
        # That planner also wrote its commands without --fpm-system-spec.
        return commands(*args, **{**kwargs, "bind_hardware": False})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(support_plan, "_commands", earlier_commands)
        assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    path = root / "support-plan.json"
    saved = json.loads(path.read_text())
    saved["resources"]["request_peak_cache_bytes"] = 487 * 13_516_800
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    check_plan(SupportRequest.from_yaml(root / "request.yaml"), root)


def test_checkpoint_rejects_duplicate_probe_configuration_with_the_valid_value_last(tmp_path, capsys):
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, _, request, _ = _imported(tmp_path, capsys)
    draft = request.model_dump(mode="json", exclude_none=True)
    memory = draft["fpm_profile"]["deployments"][0]["resources"]["runtime_memory"]
    assert json.loads(memory["provenance"])["configuration"] == "tp2"
    memory["provenance"] = '{"configuration":"different",' + memory["provenance"].lstrip()[1:]
    with pytest.raises(ValueError, match="duplicate config JSON key: configuration"):
        verify_runtime_profile(SupportRequest.model_validate(draft))
    before = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="duplicate config JSON key: configuration"):
        save_checkpoint(
            checkpoint,
            patch={"configurations": {"tp2": {"draft_request": draft}}},
            expected_revision=_load(checkpoint).revision,
            accept=["tp2"],
        )
    assert checkpoint.read_bytes() == before


@pytest.mark.parametrize(
    "bad",
    [
        '{"schema_version":"aisimulate-onboarding-runtime-probe/v2","schema_version":"other"}',
        '{"nested":[{"version":"0.32.0","version":"0.33.0"}]}',
    ],
)
def test_structured_provenance_rejects_duplicates_before_dispatch(bad):
    from aisim import _runtime
    from aisim.support.runtime import _parse_runtime_provenance

    with pytest.raises(ValueError, match="duplicate"):
        _parse_runtime_provenance(bad)
    with pytest.raises(ValueError, match="duplicate"):
        _runtime.GroupedPdObservation("prefill", (bad, None, "auto"))
    with pytest.raises(ValueError, match="duplicate"):
        _runtime.nixl_worker_observations("[" + bad + "]")
    for text in (
        "[true]",
        "[1] trailing",
        "[1,] operator",
        "[01, null]",
        "[-01, null]",
        '{"schema_version":"aisimulate-onboarding-runtime-probe/v2","extra":1e400}',
        "[true, interrupted] notes",
        "[NaN, null]",
        "[Infinity, null]",
        "[-Infinity, null]",
        '["name"] trailing',
        '[{"runtime":',
        '{"schema_version":',
    ):
        with pytest.raises(ValueError):
            _parse_runtime_provenance(text)
        with pytest.raises(ValueError):
            _runtime.GroupedPdObservation("prefill", (text, None, "auto"))


def test_structured_receipt_accepts_representable_json_float():
    from aisim.support.runtime import _parse_runtime_provenance

    assert _parse_runtime_provenance('{"extra":1e300}') == {"extra": 1e300}


def test_checkpoint_preserves_and_replaces_a_bracketed_operator_note(tmp_path, capsys):
    checkpoint, _, _, _ = _imported(tmp_path, capsys)
    saved = json.loads(checkpoint.read_bytes())
    draft = saved["configurations"]["tp2"]["draft_request"]
    memory = draft["fpm_profile"]["deployments"][0]["resources"]["runtime_memory"]
    memory["provenance"] = "[archived] operator note"
    _write(checkpoint, saved)
    draft["workload"]["request_count"] += 1
    for note in (
        "[archived] operator note",
        "[v0.33.0] operator note",
        "[2026-12-01] operator note",
        "[on-call: GPU 0] manual capture",
        "[on-call, GPU 0] manual capture",
        "[operator (rack #2), retired] checked",
        "[v0.33.0+cuda] manual capture",
        "[#421] operator note",
        "new note",
    ):
        memory["provenance"] = note
        state, _ = save_checkpoint(
            checkpoint,
            patch={"configurations": {"tp2": {"draft_request": draft}}},
            expected_revision=_load(checkpoint).revision,
            accept=[],
        )
        persisted = SupportRequest.model_validate(state.configurations["tp2"].draft_request)
        assert persisted.profile_deployment().resources.runtime_memory.provenance == note
        assert persisted.workload.request_count == draft["workload"]["request_count"]


def test_profile_edit_preserves_measured_values_and_requires_fresh_probe_for_settings(tmp_path, capsys):
    from aisim.support.runtime import runtime_probe_manifest, verify_runtime_profile

    checkpoint, _, request, _ = _imported(tmp_path, capsys)
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    payload = request.model_dump(mode="json", exclude_none=True)
    resources = payload["fpm_profile"]["deployments"][0]["resources"]
    observed = resources["runtime_memory"]["kv_cache_bytes"]
    resources["runtime_memory"]["kv_cache_bytes"] = observed - 128
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": payload}}},
        expected_revision=state.revision,
        accept=[],
    )
    changed = SupportRequest.model_validate(state.configurations["tp2"].draft_request)
    manifest = runtime_probe_manifest(changed)
    assert manifest["observed_resources"]["runtime_memory"]["kv_cache_bytes"] == observed
    assert manifest["user_overrides"]["runtime_memory.kv_cache_bytes"]["value"] == observed - 128
    assert state.configurations["tp2"].acceptance is None
    assert state.configurations["tp2"].history[-1]["acceptance"] is not None
    verify_runtime_profile(changed)
    payload = changed.model_dump(mode="json", exclude_none=True)
    payload["collection"]["prefill_cudagraph_policy"] = "explicit"
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": payload}}},
        expected_revision=state.revision,
        accept=[],
    )
    with pytest.raises(ValueError, match="fresh probe"):
        save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])


def test_plan_carries_explicit_formal_observer_flags_and_execution_requires_acceptance(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import runtime_probe_manifest

    checkpoint, _, request, files = _imported(tmp_path, capsys, capacity_multiplier=10)
    root = tmp_path / "collection"
    assert (
        cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root), "--format", "json"]) == 0
    )
    capsys.readouterr()
    commands = json.loads((root / "commands.json").read_text())
    preview = commands["fpm_plan_local"]
    assert "--fpm-runtime-instrumentation" in preview
    assert "--fpm-runtime-launch" in preview
    assert preview[preview.index("--fpm-runtime-configuration") + 1] == "tp2"
    execute = commands["fpm_run_local"][1:]
    assert "--executor" in execute and "slurm" in execute
    with pytest.raises(SystemExit, match="2"):
        cli.main(execute)
    assert "acceptance" in capsys.readouterr().err
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    from types import SimpleNamespace

    from collector.fpm_forward import cli as collector_cli
    from collector.fpm_forward import entry

    from aisim.support import collection_readiness, fpm

    commands = []

    def resolve(command):
        commands.append(command[3:])
        return collector_cli._parser().parse_args(command[3:]), (
            SimpleNamespace(cells=(), options=SimpleNamespace(benchmark_points_dropped_json=None)),
            {},
        )

    monkeypatch.setattr(fpm, "_resolve_execution", resolve)
    monkeypatch.setattr(collection_readiness, "assess_readiness", lambda *a, **k: {"ready_for_full_collection": True})

    def fake_collect(argv):
        assert "--fpm-runtime-instrumentation" in argv
        manifest = runtime_probe_manifest(request)
        target = root / "observed"
        shutil.copytree(Path(manifest["observations_index"]).parent, target)
        (root / "fpm-checkpoint").mkdir(exist_ok=True)
        bindings = _formal_bindings(target / "observations.json")
        metadata = root / "synthetic-publication.metadata.json"
        _write(metadata, {"backend_version": request.identity.framework_version})
        bindings["database"] = {"status": "passed", "metadata": str(metadata)}
        _write(
            root / "fpm-checkpoint" / "fpm_forward.json",
            {"runtime_observations": str(target / "observations.json"), **bindings},
        )
        return 0

    monkeypatch.setattr(entry, "run_resolved", lambda *_: fake_collect(commands[-1]) or [])
    assert cli.main(execute) == 0
    comparison = json.loads((root / "runtime-compatibility.json").read_text())
    assert comparison["compatibility"]["status"] == "compatible"
    assert comparison["compatibility"]["accepted_capacity_bytes"] == 948 * 128


def _formal_bindings(index, cells=None):
    """Synthetic formal contexts bound to distinct native cell attempts.

    The launch manifest and the observation records take the formal attempt. The staged files of the launch, the model
    configuration among them, keep their bytes, as the launch records their SHA-256.
    """
    document = json.loads(index.read_text())
    entry = document["configurations"]["tp2"]
    entry["active_attempt_id"] = "formal-parent"
    attempt = entry["attempts"][0]
    attempt["attempt_id"] = "formal-parent"
    entries = {}
    for phase, result in attempt["phases"].items():
        cell_id = cells[phase] if cells else f"cell-{phase}"
        attempt_id = f"native-{phase}"
        result.update(cell_id=cell_id, collector_attempt_id=attempt_id, status="passed")
        entries[cell_id] = {"status": "passed", "attempt_id": attempt_id}
        for ref in [
            result["launch_manifest"],
            *(ref for ref in result["artifacts"] if ref["kind"] != "runtime-artifact"),
        ]:
            path = index.parent / ref["path"]
            value = json.loads(path.read_text())
            value.update(attempt_id="formal-parent", cell_id=cell_id, collector_attempt_id=attempt_id)
            _write(path, value)
            ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    return {"runtime_observation_attempt_id": "formal-parent", "cells": entries}


def _completed_runtime_collection(
    tmp_path,
    capsys,
    *,
    tp=2,
    worker_type=None,
    model=None,
    resource_overrides=None,
    block_tokens=(16, 16),
    layout="attention",
    decode_prefix_caching=True,
    warmup_iterations=None,
    glm_point_list=False,
    capacity_multiplier=10,
    write_cell=None,
    legacy_probe=False,
    monkeypatch=None,
):
    """A formal collection of the imported probe, ready for finalization. write_cell(plan, cell, directory, attempt_id)
    writes the rank artifact of a cell in place of the default native artifact."""
    from collector.fpm_forward.cli import _parser
    from collector.fpm_forward.config import FPMCollectionOptions
    from collector.fpm_forward.database import aggregate_cell, write_formal_database
    from collector.fpm_forward.entry import _load_generator_overrides
    from collector.fpm_forward.planner import build_collection_plan
    from collector.fpm_forward.runner import CHECKPOINT_SCHEMA
    from collector.fpm_forward.runtime_probe import load_collection_probe_context

    from aisim.support.runtime import runtime_probe_manifest

    from .test_onboard_finalization import _native

    imported = _accepted_legacy_probe if legacy_probe else _imported
    checkpoint, _, request, files = imported(
        tmp_path,
        capsys,
        **({"monkeypatch": monkeypatch} if legacy_probe else {}),
        capacity_multiplier=capacity_multiplier,
        tp=tp,
        worker_type=worker_type,
        model=model,
        resource_overrides=resource_overrides,
        block_tokens=block_tokens,
        layout=layout,
        decode_prefix_caching=decode_prefix_caching,
        warmup_iterations=warmup_iterations,
    )
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    capsys.readouterr()
    args = _parser().parse_args(json.loads((root / "commands.json").read_text())["fpm_plan_local"][3:])
    manifest = runtime_probe_manifest(request)
    snapshot = Path(manifest["observations_index"])
    launch = json.loads(snapshot.read_text())["configurations"]["tp2"]["launch"]
    options = FPMCollectionOptions.from_args(args)
    if glm_point_list:
        # The list that the planner generates for a GLM-5.3-Flash plan, for the accepted deployment of the request.
        from dataclasses import replace

        from collector.fpm_forward.glm53flash_points import GLM_POINTS_ORIGIN, glm_plan_manifest

        points_json, points_sha256, _ = glm_plan_manifest(options, [request.profile_deployment()])
        options = replace(
            options,
            benchmark_points_json=points_json,
            benchmark_points_sha256=points_sha256,
            benchmark_points_origin=GLM_POINTS_ORIGIN,
        )
    plan = build_collection_plan(
        backend="vllm",
        model_path=request.identity.model,
        model_architecture=request.fpm_profile.architecture,
        model_config_path=launch["model_config"]["path"],
        system=request.identity.gpu,
        selected_ops={"attention_context", "attention_generation"},
        options=options,
        fpm_profile=request.fpm_profile,
        generator_overrides=_load_generator_overrides(args),
        runtime_instrumentation=args.fpm_runtime_instrumentation,
        runtime_launch=launch,
        runtime_probe_context=load_collection_probe_context(Path(args.fpm_runtime_launch), "tp2"),
        runtime_configuration="tp2",
    )
    artifact_root = root / "fpm-artifacts" / plan.sha256[:16]
    artifact_root.mkdir(parents=True)
    _write(artifact_root / "collection-plan.json", plan.to_dict())
    observed = artifact_root / "observations"
    shutil.copytree(snapshot.parent, observed)
    bindings = _formal_bindings(
        observed / "observations.json", {cell.workload_kind: cell.cell_id for cell in plan.cells}
    )
    rows = []
    for cell in plan.cells:
        directory = artifact_root / "cells" / cell.cell_id
        raw = directory / "raw/pod-0"
        raw.mkdir(parents=True)
        _write(directory / "cell.json", cell.to_dict())
        provenance = {
            "schema_name": "aic_fpm_collector_provenance",
            "schema_version": 1,
            "cell_id": cell.cell_id,
            "plan_sha256": plan.sha256,
            "attempt_id": f"native-{cell.workload_kind}",
            # The collector reports the vLLM version that it observed, which a dataset label does not replace.
            "runtime": {
                "backend": "vllm",
                "backend_version": request.identity.runtime_framework_version or request.identity.framework_version,
            },
        }
        _write(raw / "collector-provenance.json", provenance)
        if write_cell is None:
            _write(raw / "benchmark.json", _native(cell.workload_kind))
        else:
            write_cell(plan, cell, directory, provenance["attempt_id"])
        rows.extend(aggregate_cell(plan, cell, directory, expected_attempt_id=provenance["attempt_id"]))
    parquet, metadata, skipped = write_formal_database(plan, rows, systems_root=root / "systems/data")
    assert not skipped
    (root / "fpm-checkpoint").mkdir(exist_ok=True)
    _write(
        root / "fpm-checkpoint/fpm_forward.json",
        {
            "schema": CHECKPOINT_SCHEMA,
            "plan_sha256": plan.sha256,
            **bindings,
            "runtime_observations": str(observed / "observations.json"),
            "database": {
                "status": "passed",
                "parquet": str(parquet),
                "metadata": str(metadata),
                "published_cells": len(plan.cells),
                "plan_cells": len(plan.cells),
                "missing_cells": [],
                "skipped_first_publisher_wins": [],
            },
        },
    )
    return checkpoint, request, files, root


@pytest.mark.parametrize("tamper", [None, "acceptance", "hardware", "source"])
def test_finalized_legacy_probe_verifies_after_registration(tmp_path, capsys, monkeypatch, tamper):
    from aisim.support.checkpoint import _atomic_save
    from aisim.support.finalization import finalize
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, original, _, root = _completed_runtime_collection(
        tmp_path, capsys, legacy_probe=True, monkeypatch=monkeypatch
    )
    target = tmp_path / "finalized"
    finalize(original, root, target)
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    verify_runtime_profile(resolved)
    state = _load(checkpoint)
    artifacts = {key: {"archived": True} for key in state.configurations["tp2"].artifacts}
    artifacts["resolved-request"] = {"path": str(target / "request.yaml"), "kind": "request"}
    state, _ = save_checkpoint(
        checkpoint,
        patch={
            "configurations": {
                "tp2": {"draft_request": resolved.model_dump(mode="json", exclude_none=True), "artifacts": artifacts}
            }
        },
        expected_revision=state.revision,
        accept=[],
    )
    config = state.configurations["tp2"]
    assert config.acceptance is None
    # Retained acceptance is provenance, not permission to collect the old draft.
    with pytest.raises(ValueError, match="compatible fresh probe"):
        verify_runtime_profile(original)
    if tamper is not None:
        accepted = next(item for item in config.history if item.get("acceptance"))
        if tamper == "acceptance":
            accepted["acceptance"]["sha256"] = "0" * 64
        elif tamper == "hardware":
            accepted["draft_request"]["system_spec"] += "changed: true\n"
        else:
            source = next(ref for ref in accepted["artifacts"].values() if not ref["archived"])
            (checkpoint.parent / source["path"]).write_text("changed")
        _atomic_save(state, checkpoint)
        with pytest.raises(ValueError, match="compatible fresh probe|artifact changed"):
            verify_runtime_profile(resolved)
        return
    verify_runtime_profile(resolved)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]


def test_finalize_refuses_a_linear_profile_whose_collection_groups_have_no_linear_layout(tmp_path, capsys, monkeypatch):
    from aisim.support import finalization

    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, resource_overrides=_LINEAR_CLAIM)
    assert request.profile_deployment().resources.cache_layout == "linear"
    merge = finalization._merge_resources

    def windowed(*args, **kwargs):
        resources = merge(*args, **kwargs)
        resources["cache_groups"][1]["sliding_window"] = 128
        return resources

    monkeypatch.setattr(finalization, "_merge_resources", windowed)
    target = tmp_path / "finalized"
    with pytest.raises(ValueError) as error:
        finalization.finalize(request, root, target)
    assert str(error.value) == (
        "the accepted profile is linear, but the collection's measured cache groups have no linear layout: "
        "cache group runtime_group_1 has sliding_window=128"
    )
    assert not target.exists()


def test_finalized_linear_runtime_profile_keeps_the_measured_block_size(tmp_path, capsys):
    import yaml

    from aisim.support.finalization import finalize
    from aisim.support.plan import check_plan

    _, request, _, root = _completed_runtime_collection(
        tmp_path, capsys, block_tokens=(256, 256), resource_overrides={"cache_layout": "linear"}
    )
    target = tmp_path / "finalized"
    finalize(request, root, target)
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    assert resolved.profile_deployment().resources.cache_layout == "linear"
    # The finalization manifest keeps the runtime probe evidence that gives the block size.
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((target / name).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["block_size"] == 256
    check_plan(resolved, target)


def test_finalized_grouped_vllm_0330_profile_with_prefix_caching_evidence_plans_and_recommends_with_prefix_caching(
    tmp_path, capsys
):
    import yaml

    from aisim.compiler import prediction_to_replay_spec
    from aisim.config import CorePredictionConfig
    from aisim.support.plan import prefix_caching_note
    from aisim.sweeper import SweepResult
    from aisim.sweeper.result import CandidateStatus

    # The vLLM 0.33.0 records of the hybrid probe ran with prefix caching in align mode, and the import marks
    # every cache group. Finalization keeps that evidence. Replay models grouped prefix caching for vLLM 0.33.0, so
    # the plan and the plan of the resolved profile turn prefix caching on, and `onboard finalize` prints no note.
    _, _, files, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    target = tmp_path / "finalized"
    command = ["onboard", "finalize", "--config", files["request"], "--output-dir", str(root)]
    assert cli.main([*command, "--resolved-output-dir", str(target)]) == 0
    stderr = capsys.readouterr().err
    finalized = SupportRequest.from_yaml(target / "request.yaml")
    deployment = finalized.profile_deployment()
    resources = deployment.resources
    assert deployment.backend_version == "0.33.0"
    assert (resources.cache_layout, resources.runtime_memory.enable_prefix_caching) == ("grouped", True)
    assert resources.runtime_memory.runtime_framework_version == "0.33.0"
    assert all(group.prefix_cacheable is not None for group in resources.cache_groups)
    assert prefix_caching_note(finalized) is None
    assert stderr.strip() == ""
    for plan in (root, target):
        for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
            worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
            assert worker["kv_cache"]["prefix_caching"] is True
    # The rank of the planned prediction hashes at the probe's hash block and follows the rules of vLLM 0.33.0.
    pilot = yaml.safe_load((target / "predict/pilot.yaml").read_text())
    args = prediction_to_replay_spec(CorePredictionConfig.model_validate(pilot)).backend_deployment.agg_engine_args
    assert (args["enable_prefix_caching"], args["prefix_match_unit"], args["vllm_version"]) == (True, 64, "0.33.0")
    # The synthetic timings measure 16-token prefills and decodes that read 8 or 32 tokens, so the pilot runs its
    # planned engine with a request that they cover.
    pilot = yaml.safe_load((target / "recommend/pilot.yaml").read_text())
    pilot["traffic"]["source"].update(input_tokens=16, output_tokens=4)
    path = tmp_path / "recommend-pilot.yaml"
    path.write_text(yaml.safe_dump(pilot))
    output = tmp_path / "recommendation"
    assert cli.main(["recommend", "--config", str(path), "--output-dir", str(output), "--format", "json"]) == 0
    capsys.readouterr()
    # The candidate rank carries the probe's hash block and the vLLM version, and the Rust gate admits it.
    result = SweepResult.from_json((output / "recommendation.json").read_text())
    assert result.candidates
    assert all(candidate.status is CandidateStatus.FEASIBLE for candidate in result.candidates)


def test_a_session_planned_cold_before_vllm_0330_rules_still_finalizes(tmp_path, capsys):
    import yaml

    from aisim.support import plan as support_plan

    def prefix_caching(plan, name):
        worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
        return worker["kv_cache"]["prefix_caching"]

    _, request, files, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    # The earlier planner used another cache peak, wrote cold pilots and did not name the hardware definition in its
    # commands. Its other collection inputs were identical.
    earlier = support_plan._PlannerVersion.BEFORE_GROUPED_PREFIX_CACHING
    _, cold = support_plan._plan_documents(request, root, planner=earlier)
    _, warm = support_plan._plan_documents(request, root)
    assert cold.keys() == warm.keys()
    changed = sorted(path for path in cold if cold[path] != warm[path])
    assert [str(path) for path in changed] == [
        "commands.json",
        "predict/pilot.yaml",
        "recommend/pilot.yaml",
        "support-plan.json",
    ]
    for path in changed:
        (root / path).write_bytes(cold[path])
    saved = (root / "support-plan.json").read_bytes()
    assert "prefix_caching_reason" not in json.loads(saved)["fpm"]
    assert not prefix_caching(root, "predict/pilot.yaml")
    target = tmp_path / "finalized"
    command = ["onboard", "finalize", "--config", files["request"], "--output-dir", str(root)]
    assert cli.main([*command, "--resolved-output-dir", str(target)]) == 0
    assert capsys.readouterr().err.strip() == ""
    # `finalize` verifies the saved cold plan and keeps its bytes. The plan of the resolved profile is a new plan,
    # which turns prefix caching on.
    assert (root / "support-plan.json").read_bytes() == saved
    assert not prefix_caching(root, "predict/pilot.yaml")
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        assert prefix_caching(target, name) is True
    support_plan.check_plan(SupportRequest.from_yaml(target / "request.yaml"), target)


def test_legacy_collection_overwrite_upgrades_validation_and_keeps_collection(tmp_path, capsys):
    import yaml
    from collector.fpm_forward.repeatability import load_repeatability_source
    from collector.fpm_forward.runner import _render_cell

    from aisim.support import plan as support_plan

    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    saved_checkpoint = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    archive = root / "fpm-artifacts" / saved_checkpoint["plan_sha256"][:16]
    collection = load_repeatability_source(archive)
    for cell in collection.cells:
        _render_cell(collection, cell, archive / "cells" / cell.cell_id, {})
    _, cold = support_plan._plan_documents(
        request, root, planner=support_plan._PlannerVersion.BEFORE_GROUPED_PREFIX_CACHING
    )
    for path, content in cold.items():
        (root / path).write_bytes(content)
    retained = {
        path: path.read_bytes()
        for base in (root / "fpm-checkpoint", root / "fpm-artifacts", root / "systems")
        for path in base.rglob("*")
        if path.is_file()
    }
    commands = (root / "commands.json").read_bytes()
    prior = json.loads((root / "support-plan.json").read_text())
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        assert (
            yaml.safe_load((root / name).read_text())["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"]
            is False
        )
    for _ in range(2):
        assert (
            cli.main(
                ["onboard", "plan", "--config", str(root / "request.yaml"), "--output-dir", str(root), "--overwrite"]
            )
            == 0
        )
        capsys.readouterr()
        for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
            assert (
                yaml.safe_load((root / name).read_text())["engine"]["workers"]["aggregated"]["kv_cache"][
                    "prefix_caching"
                ]
                is True
            )
        assert (root / "commands.json").read_bytes() == commands
        assert retained == {path: path.read_bytes() for path in retained}
        updated = json.loads((root / "support-plan.json").read_text())
        assert updated["request_id"] == prior["request_id"]
        assert updated["validation_planner"] == "current"
        assert updated["fpm"] == prior["fpm"]
        support_plan.check_plan(request, root, for_collection=True)
    manifest = root / "support-plan.json"
    saved = manifest.read_bytes()
    updated.pop("validation_planner")
    manifest.write_text(json.dumps(updated))
    with pytest.raises(ValueError, match="support-plan.json.*modified"):
        support_plan.check_plan(request, root)
    manifest.write_bytes(saved)


@pytest.mark.parametrize("label", ["0.31.0", "0.32.0", "custom-vllm"])
def test_grouped_profile_under_another_label_plans_and_finalizes_cold(tmp_path, capsys, monkeypatch, label):
    import sys

    import yaml

    from aisim.support.plan import prefix_caching_note

    module = sys.modules[__name__]
    original = module.observation_fixture

    def labeled(*args, **kwargs):
        index, launches = original(*args, **kwargs)
        identity = launches["tp2"]["identity"]
        # What `onboard probe-runtime --execute` writes for an explicit dataset label that differs from the vLLM
        # version that it observes: the label stays, and the observed version becomes runtime_framework_version.
        identity.update(framework_version=label, runtime_framework_version=identity["framework_version"])
        return index, launches

    monkeypatch.setattr(module, "observation_fixture", labeled)
    _, request, files, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    assert (request.identity.framework_version, request.identity.runtime_framework_version) == (label, "0.33.0")
    assert request.profile_deployment().backend_version == label
    # The evidence is that of vLLM 0.33.0, which has grouped rules, but replay would take the rules of the label. So
    # the plan and the plan of the resolved profile stay cold, and the note names both versions.
    assert prefix_caching_note(request) == (
        f"The evidence of this profile comes from vLLM 0.33.0, but its label is {label}, and replay takes the grouped "
        "prefix-caching rules from the label, so the plan of this profile runs without prefix caching, although its "
        "runtime memory records prefix caching on."
    )
    target = tmp_path / "finalized"
    command = ["onboard", "finalize", "--config", files["request"], "--output-dir", str(root)]
    assert cli.main([*command, "--resolved-output-dir", str(target)]) == 0
    stderr = capsys.readouterr().err
    finalized = SupportRequest.from_yaml(target / "request.yaml")
    assert finalized.profile_deployment().backend_version == label
    assert stderr.strip() == prefix_caching_note(finalized) == prefix_caching_note(request)
    for plan in (root, target):
        for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
            worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
            assert worker["kv_cache"]["prefix_caching"] is False


@pytest.mark.parametrize("label", ["0.31.0", "0.32.0"])
def test_a_reused_profile_under_another_label_plans_cold(tmp_path, capsys, monkeypatch, label):
    import sys

    import yaml

    from aisim.support.plan import prefix_caching_note

    module = sys.modules[__name__]
    original = module.observation_fixture

    def labeled(*args, **kwargs):
        index, launches = original(*args, **kwargs)
        identity = launches["tp2"]["identity"]
        identity.update(framework_version=label, runtime_framework_version=identity["framework_version"])
        return index, launches

    monkeypatch.setattr(module, "observation_fixture", labeled)
    _, _, files, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    target = tmp_path / "finalized"
    command = ["onboard", "finalize", "--config", files["request"], "--output-dir", str(root)]
    assert cli.main([*command, "--resolved-output-dir", str(target)]) == 0
    capsys.readouterr()
    finalized = SupportRequest.from_yaml(target / "request.yaml")
    assert finalized.profile_deployment().resources.runtime_memory.runtime_framework_version == "0.33.0"
    # The documented reuse of an observed profile builds a new request around the profile file. That request holds no
    # observed version, but the profile holds the version of its evidence, which differs from the label, so the plan
    # stays cold.
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(finalized.fpm_profile.model_dump(mode="json")))
    identity = finalized.identity
    reused = tmp_path / "reuse-request.yaml"
    init = [
        "onboard",
        "init",
        *("--model", identity.model, "--model-revision", identity.model_revision),
        *("--model-kind", identity.model_kind, "--gpu", identity.gpu, "--interconnect", identity.interconnect),
        *("--fpm-profile", str(profile), "--tensor-parallel", str(finalized.search.tensor_parallel)),
        *("--input-tokens", "16", "--output-tokens", "4", "--output", str(reused)),
    ]
    assert cli.main(init) == 0
    capsys.readouterr()
    request = SupportRequest.from_yaml(reused)
    assert (request.identity.framework_version, request.identity.runtime_framework_version) == (label, None)
    plan = tmp_path / "reuse-plan"
    assert cli.main(["onboard", "plan", "--config", str(reused), "--output-dir", str(plan)]) == 0
    stderr = capsys.readouterr().err
    assert stderr.strip() == prefix_caching_note(request)
    assert prefix_caching_note(request) == (
        f"The evidence of this profile comes from vLLM 0.33.0, but its label is {label}, and replay takes the grouped "
        "prefix-caching rules from the label, so the plan of this profile runs without prefix caching, although its "
        "runtime memory records prefix caching on."
    )
    for name in ("predict/pilot.yaml", "recommend/pilot.yaml"):
        worker = yaml.safe_load((plan / name).read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["prefix_caching"] is False


@pytest.mark.parametrize(
    "corruption",
    ["missing-observed-resources", "probe-not-a-dict", "observed-resources-not-a-dict", "missing-cache-groups"],
)
def test_plan_refuses_finalized_probe_evidence_without_observed_cache_groups(tmp_path, capsys, corruption):
    from aisim.support.finalization import finalize

    _, request, _, root = _completed_runtime_collection(
        tmp_path, capsys, block_tokens=(256, 256), resource_overrides={"cache_layout": "linear"}
    )
    finalize(request, root, tmp_path / "finalized")
    payload = SupportRequest.from_yaml(tmp_path / "finalized/request.yaml").model_dump(mode="json", exclude_none=True)
    # A hand edit of the finalized request: its finalization manifest is the runtime memory provenance.
    runtime = payload["fpm_profile"]["deployments"][0]["resources"]["runtime_memory"]
    manifest = json.loads(runtime["provenance"])
    probe = manifest["runtime_probe"]
    if corruption == "missing-observed-resources":
        del probe["observed_resources"]
    elif corruption == "probe-not-a-dict":
        manifest["runtime_probe"] = "x"
    elif corruption == "observed-resources-not-a-dict":
        probe["observed_resources"] = ["x"]
    else:
        del probe["observed_resources"]["cache_groups"]
    runtime["provenance"] = json.dumps(manifest)
    config = tmp_path / "edited.yaml"
    _write(config, payload)
    with pytest.raises(SystemExit) as error:
        cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(tmp_path / "plan")])
    assert error.value.code == 2
    assert (
        "invalid onboarding runtime probe provenance: the probe evidence has no observed_resources with cache_groups"
        in capsys.readouterr().err
    )


_DIFFERS = "finalized runtime probe provenance differs from the profile: its observed cache_groups "
_GROUPS_DIFFER = _DIFFERS + "differ from measured_cache_groups in the profile provenance"


def _set_block_sizes(groups, block_tokens, *, scale_pages=False):
    for group, tokens in zip(groups, block_tokens, strict=True):
        if scale_pages:
            group["page_size_bytes"] = group["page_size_bytes"] * tokens // group["block_size_tokens"]
        group["block_size_tokens"] = tokens


@pytest.mark.parametrize(
    "edit,error",
    [
        ("none", None),
        ("every-group", _GROUPS_DIFFER),
        ("one-group", _GROUPS_DIFFER),
        ("every-group-with-scaled-pages", _GROUPS_DIFFER),
        ("profile-kv-bytes", _DIFFERS + "give kv_bytes_per_token=1, and the profile has kv_bytes_per_token=2"),
        ("evidence-and-measured-groups", _DIFFERS + "have no linear layout, and the profile is linear"),
    ],
    ids=[
        "unedited",
        "every-group",
        "one-group",
        "every-group-with-scaled-pages",
        "profile-kv-bytes",
        "evidence-and-measured-groups",
    ],
)
def test_plan_checks_finalized_probe_evidence_against_the_profile(tmp_path, capsys, edit, error):
    import yaml

    from aisim.support.finalization import finalize

    _, request, _, root = _completed_runtime_collection(
        tmp_path, capsys, block_tokens=(256, 256), resource_overrides={"cache_layout": "linear"}
    )
    finalize(request, root, tmp_path / "finalized")
    payload = SupportRequest.from_yaml(tmp_path / "finalized/request.yaml").model_dump(mode="json", exclude_none=True)
    # Hand edits of the finalized request. The profile says linear, 1 byte per token, and 256-token measured groups.
    resources = payload["fpm_profile"]["deployments"][0]["resources"]
    manifest = json.loads(resources["runtime_memory"]["provenance"])
    groups = manifest["runtime_probe"]["observed_resources"]["cache_groups"]
    if edit == "every-group":
        _set_block_sizes(groups, (16, 16))
    elif edit == "one-group":
        _set_block_sizes(groups, (16, 256))
    elif edit == "every-group-with-scaled-pages":
        # The evidence then still gives the profile's 1 byte per token.
        _set_block_sizes(groups, (16, 16), scale_pages=True)
    elif edit == "profile-kv-bytes":
        resources["kv_bytes_per_token"] = 2
    elif edit == "evidence-and-measured-groups":
        # Both copies of the groups agree, but groups with different block sizes have no linear layout.
        _set_block_sizes(groups, (16, 256))
        provenance = json.loads(payload["fpm_profile"]["provenance"])
        provenance["measured_cache_groups"] = copy.deepcopy(groups)
        payload["fpm_profile"]["provenance"] = json.dumps(provenance)
    resources["runtime_memory"]["provenance"] = json.dumps(manifest)
    config = tmp_path / "edited.yaml"
    _write(config, payload)
    command = ["onboard", "plan", "--config", str(config), "--output-dir", str(tmp_path / "plan")]
    if error is None:
        assert cli.main(command) == 0
        worker = yaml.safe_load((tmp_path / "plan/predict/pilot.yaml").read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["block_size"] == 256
        return
    with pytest.raises(SystemExit) as failure:
        cli.main(command)
    assert failure.value.code == 2
    assert error in capsys.readouterr().err


_NO_PROBE_EVIDENCE = (
    "the profile provenance records measured_cache_groups, but the request has no runtime probe evidence"
)


@pytest.mark.parametrize("remove", [False, True], ids=["unedited", "runtime-probe-removed"])
def test_plan_refuses_a_finalized_linear_profile_without_its_runtime_probe(tmp_path, capsys, remove):
    import yaml

    from aisim.support.finalization import finalize
    from aisim.support.plan import _probe_observed_resources

    _, request, _, root = _completed_runtime_collection(
        tmp_path, capsys, block_tokens=(256, 256), resource_overrides={"cache_layout": "linear"}
    )
    finalize(request, root, tmp_path / "finalized")
    payload = SupportRequest.from_yaml(tmp_path / "finalized/request.yaml").model_dump(mode="json", exclude_none=True)
    # Finalization records the measured groups of a linear profile from the probe in the profile provenance.
    assert "measured_cache_groups" in json.loads(payload["fpm_profile"]["provenance"])
    if remove:
        # A hand edit removes the probe evidence from the finalization manifest.
        runtime = payload["fpm_profile"]["deployments"][0]["resources"]["runtime_memory"]
        manifest = json.loads(runtime["provenance"])
        del manifest["runtime_probe"]
        runtime["provenance"] = json.dumps(manifest)
    config = tmp_path / "edited.yaml"
    _write(config, payload)
    command = ["onboard", "plan", "--config", str(config), "--output-dir", str(tmp_path / "plan")]
    if not remove:
        assert cli.main(command) == 0
        worker = yaml.safe_load((tmp_path / "plan/predict/pilot.yaml").read_text())["engine"]["workers"]["aggregated"]
        assert worker["kv_cache"]["block_size"] == 256
        return
    with pytest.raises(ValueError) as error:
        _probe_observed_resources(SupportRequest.from_yaml(config))
    assert str(error.value) == _NO_PROBE_EVIDENCE
    with pytest.raises(SystemExit) as failure:
        cli.main(command)
    assert failure.value.code == 2
    assert _NO_PROBE_EVIDENCE in capsys.readouterr().err


def test_plan_refuses_a_linear_draft_from_the_probe_without_its_runtime_memory(tmp_path, capsys):
    from aisim.support.finalization import finalization_manifest
    from aisim.support.plan import _probe_observed_resources
    from aisim.support.runtime import runtime_probe_manifest

    _, _, request, _ = _imported(tmp_path, capsys, resource_overrides=_LINEAR_CLAIM)
    payload = request.model_dump(mode="json", exclude_none=True)
    # A hand edit removes the runtime memory of the draft, and with it the probe evidence. The profile provenance
    # still records the measured groups of the probe.
    del payload["fpm_profile"]["deployments"][0]["resources"]["runtime_memory"]
    edited = SupportRequest.model_validate(payload)
    assert edited.profile_deployment().resources.cache_layout == "linear"
    assert "measured_cache_groups" in json.loads(edited.fpm_profile.provenance)
    assert runtime_probe_manifest(edited) is None and finalization_manifest(edited) is None
    with pytest.raises(ValueError) as error:
        _probe_observed_resources(edited)
    assert str(error.value) == _NO_PROBE_EVIDENCE
    config = tmp_path / "edited.yaml"
    _write(config, payload)
    with pytest.raises(SystemExit) as failure:
        cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(tmp_path / "plan")])
    assert failure.value.code == 2
    assert _NO_PROBE_EVIDENCE in capsys.readouterr().err


@pytest.mark.parametrize(
    "provenance", [None, "Declared synthetic rank-local bounds."], ids=["onboard-init", "free-text"]
)
def test_plan_of_a_linear_profile_without_measured_cache_groups_has_no_block_size(tmp_path, provenance):
    import yaml

    from aisim.support.plan import _probe_observed_resources

    from .test_onboard_finalization import _prepare_collection

    # onboard init declares kv_bytes_per_token from the model config. The linear profile has no probe evidence and
    # records no measured_cache_groups, so its configs keep the default block size, as on main.
    request, _ = _prepare_collection(tmp_path)
    payload = request.model_dump(mode="json", exclude_none=True)
    if provenance is not None:
        payload["fpm_profile"]["provenance"] = provenance
    request = SupportRequest.model_validate(payload)
    assert request.profile_deployment().resources.cache_layout == "linear"
    assert "measured_cache_groups" not in request.fpm_profile.provenance
    assert _probe_observed_resources(request) is None
    config = tmp_path / "declared.yaml"
    _write(config, payload)
    assert cli.main(["onboard", "plan", "--config", str(config), "--output-dir", str(tmp_path / "plan")]) == 0
    worker = yaml.safe_load((tmp_path / "plan/predict/pilot.yaml").read_text())["engine"]["workers"]["aggregated"]
    assert "block_size" not in worker.get("kv_cache", {})


def test_formal_finalize_validates_new_observations_and_preserves_verified_timing_pair(tmp_path, capsys):
    from aisim.support.finalization import finalization_manifest

    checkpoint, request, files, root = _completed_runtime_collection(tmp_path, capsys)
    target = tmp_path / "finalized"
    assert (
        cli.main(
            [
                "onboard",
                "finalize",
                "--config",
                files["request"],
                "--output-dir",
                str(root),
                "--resolved-output-dir",
                str(target),
            ]
        )
        == 0
    )
    capsys.readouterr()
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    evidence = finalization_manifest(resolved)
    assert evidence["runtime_compatibility"]["status"] == "compatible"
    assert len(evidence["formal_data"]) == 2
    assert list((target / "systems/data").rglob("fpm_forward_perf.parquet"))
    assert _load(checkpoint).configurations["tp2"].acceptance is not None
    # Finalization produces another draft. Replacing the imported request keeps
    # the accepted probe in history and does not treat the new profile as accepted.
    state = _load(checkpoint)
    artifacts = {key: {"archived": True} for key in state.configurations["tp2"].artifacts}
    artifacts["final-request"] = {"path": str(target / "request.yaml"), "kind": "request"}
    state, _ = save_checkpoint(
        checkpoint,
        patch={
            "configurations": {
                "tp2": {"draft_request": resolved.model_dump(mode="json", exclude_none=True), "artifacts": artifacts}
            }
        },
        expected_revision=state.revision,
        accept=[],
    )
    assert state.configurations["tp2"].acceptance is None
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]


@pytest.mark.parametrize("recorded_layout", [False, True])
@pytest.mark.parametrize("placement", ["matching", "different", "tampered"])
def test_finalize_checks_sha_bound_formal_placement_before_export(tmp_path, capsys, recorded_layout, placement):
    _, _, files, root = _completed_runtime_collection(tmp_path, capsys)
    checkpoint = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    index = Path(checkpoint["runtime_observations"])
    document = json.loads(index.read_text())
    attempt = document["configurations"]["tp2"]["attempts"][0]
    layout = {"nodes": 1, "gpus_per_node": 2} if placement == "matching" else {"nodes": 2, "gpus_per_node": 1}
    for phase in attempt["phases"].values():
        ref = phase["launch_manifest"]
        path = index.parent / ref["path"]
        context = json.loads(path.read_text())
        context.pop("node_layout", None)
        if recorded_layout:
            context["node_layout"] = layout
        _write(path, context)
        ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = path.with_name("k8s_deploy.yaml")
        _write(manifest, {"kind": "Pod", "metadata": {"name": "formal-cell"}})
        ref = {
            "kind": "runtime-artifact",
            "path": str(manifest.relative_to(index.parent)),
            "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
        phase["artifacts"].append(ref)
        if placement != "matching":
            _write(manifest, {"kind": "LeaderWorkerSet", "spec": {"replicas": 1, "leaderWorkerTemplate": {"size": 2}}})
            if placement != "tampered":
                ref["sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    _write(index, document)
    target = tmp_path / "finalized"
    command = [
        "onboard",
        "finalize",
        "--config",
        files["request"],
        "--output-dir",
        str(root),
        "--resolved-output-dir",
        str(target),
    ]
    if placement == "matching":
        assert cli.main(command) == 0
        assert list((target / "systems/data").rglob("fpm_forward_perf.parquet"))
    else:
        with pytest.raises(SystemExit) as failure:
            cli.main(command)
        assert failure.value.code == 2
        error = capsys.readouterr().err
        assert "node layout differs" in error if placement == "different" else "incomplete" in error
        assert not target.exists()


def test_formal_collection_and_finalization_keep_the_request_warmup_iterations(tmp_path, capsys):
    from aisim.support.finalization import finalize

    # The plan takes its count from the collector command, and the plan builder compares it with the probe launch.
    # Finalization compares the saved options with the options of the reviewed request, so the count reaches both.
    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, warmup_iterations=0)
    saved = json.loads(next((root / "fpm-artifacts").glob("*/collection-plan.json")).read_text())
    assert saved["options"]["global_warmup_iterations"] == 0
    target = tmp_path / "finalized"
    finalize(request, root, target)
    assert SupportRequest.from_yaml(target / "request.yaml").collection.warmup_iterations == 0


@pytest.mark.parametrize("matches", [True, False], ids=["generated", "differs"])
def test_finalization_generates_the_glm_point_list_for_the_accepted_deployment(tmp_path, capsys, monkeypatch, matches):
    from collector.fpm_forward import glm53flash_points

    from aisim.support.finalization import finalize

    # The accepted deployment of the probe holds runtime memory with a hash block and Mamba groups of that block. The
    # helper freezes the list that glm_plan_manifest gives for it into the options of the collection, with the origin of
    # a generated list.
    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid", glm_point_list=True)
    generate, calls = glm53flash_points.glm_plan_manifest, []

    def record(options, deployments):
        calls.append((options, deployments))
        canonical, digest, dropped = generate(options, deployments)
        return canonical, digest if matches else "0" * 64, dropped

    # The saved plan cannot carry another list for the "differs" case, because the plan hash covers its list. The
    # generator gives another digest instead.
    monkeypatch.setattr(glm53flash_points, "glm_plan_manifest", record)
    target = tmp_path / "finalized"
    if matches:
        finalize(request, root, target)
        resolved = SupportRequest.from_yaml(target / "request.yaml")
        assert resolved.profile_deployment().resources.memory_source == "runtime"
    else:
        with pytest.raises(ValueError) as error:
            finalize(request, root, target)
        assert str(error.value) == (
            "saved GLM-5.3-Flash point list differs from the list generated for the reviewed settings"
        )
        assert not target.exists()
    # Finalization generates the list from the reviewed settings and the accepted deployment, with no replaced
    # resources, and does not read it from the plan.
    assert [(options.benchmark_points_json, deployments) for options, deployments in calls] == [
        (None, [request.profile_deployment()])
    ]


def _glm_producer_collection(tmp_path, capsys, *, receipts=True):
    """A formal GLM-5.3-Flash collection of the imported TP 4 probe whose cells hold producer artifacts.

    Each cell holds a rank artifact in the shape that the producer writes, for the frozen point list of the plan, the
    receipt of that list and, with receipts, the producer receipt.
    """
    from collector.fpm_forward import runner
    from collector.fpm_forward.native_artifact import write_producer_receipt

    from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS

    from .collector.test_fpm_glm53flash_native_collection import (
        _glm_producer_shape,
        glm_native_payload,
        write_glm_rank,
    )

    shape = _glm_producer_shape(tmp_path / "shape")

    def write_cell(plan, cell, directory, attempt_id):
        specs = []
        for point in json.loads(plan.options.benchmark_points_json)[cell.workload_kind]:
            if cell.workload_kind == "decode":
                specs.append({**point, "total_prefill_tokens": 0, "sample_reasons": ["explicit", "kvwarm_real_kv"]})
            else:
                seeded = ["prefill_real_seed"] if point["total_kv_read_tokens"] else []
                specs.append({**point, "sample_reasons": ["explicit", *seeded]})
        payload = glm_native_payload(cell.workload_kind, points=specs)
        payload["execution_identity"] = dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True))
        shape(cell.workload_kind, payload)
        payload["timing"]["benchmark_elapsed_seconds"] = payload["timing"]["measured_iteration_seconds"] + 1.0
        pod = directory / "raw/pod-0"
        write_glm_rank(pod, payload)
        # The receipt of the frozen point file, as the launch writes it beside the Collector provenance.
        points_receipt = {
            "plan_sha256": plan.sha256,
            "cell_id": cell.cell_id,
            "attempt_id": attempt_id,
            "sha256": runner._cell_points(plan, cell, smoke=False)[1],
            "phase": "after",
        }
        (pod / runner.POINTS_RECEIPT_FILENAME).write_text(json.dumps(points_receipt))
        if receipts:
            write_producer_receipt(cell, directory, plan_sha256=plan.sha256, attempt_id=attempt_id)

    return _completed_runtime_collection(
        tmp_path,
        capsys,
        tp=4,
        model=str(tmp_path / "model-checkpoint"),
        layout="glm_tp4",
        warmup_iterations=0,
        capacity_multiplier=1,
        write_cell=write_cell,
    )


def test_glm_producer_campaign_finalizes_and_validates(tmp_path, capsys):
    from aisim.support import validation_workflow
    from aisim.support.finalization import finalization_manifest, finalize
    from aisim.support.plan import check_plan
    from aisim.support.runtime import verify_runtime_profile
    from aisim_core.sdk.fpm_identity import LEGACY_EXECUTION_IDENTITY

    _, request, _, root = _glm_producer_collection(tmp_path, capsys)
    plan = json.loads(next((root / "fpm-artifacts").glob("*/collection-plan.json")).read_text())
    assert sorted(cell["workload_kind"] for cell in plan["cells"]) == ["decode", "prefill"]
    # The cells carry the execution identity of the model, not the legacy one.
    assert all(tuple(cell["execution_identity"].values()) != LEGACY_EXECUTION_IDENTITY for cell in plan["cells"])
    sidecar = json.loads(next((root / "systems/data").rglob("fpm_forward_perf.metadata.json")).read_text())
    assert (sidecar["schema_version"], sidecar["measurement_policy"]) == (7, "vllm_native_fpm_prefix_seed_median_v1")
    assert (sidecar["warmup_repeats"], sidecar["measurement_repeats"]) == (5, 10)
    assert len(list(root.rglob("producer-receipt.json"))) == 2
    cells, _, _, formal = validation_workflow._collection_source(request, root)
    assert len(cells.cells) == len(formal) == 2
    target = tmp_path / "finalized"
    finalize(request, root, target)
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    assert finalization_manifest(resolved)["runtime_compatibility"]["status"] == "compatible"
    verify_runtime_profile(resolved)
    check_plan(resolved, target)


def test_glm_campaign_with_wrong_median_repeats_cannot_be_finalized(tmp_path, capsys):
    from aisim.support import validation_workflow
    from aisim.support.finalization import finalize

    _, request, _, root = _glm_producer_collection(tmp_path, capsys)
    metadata = next((root / "systems/data").rglob("fpm_forward_perf.metadata.json"))
    sidecar = json.loads(metadata.read_text())
    sidecar["measurement_repeats"] = 9
    _write(metadata, sidecar)

    target = tmp_path / "finalized"
    with pytest.raises(ValueError, match="median sidecar measurement_repeats must be the integer 10"):
        finalize(request, root, target)
    assert not target.exists()
    with pytest.raises(ValueError, match="median sidecar measurement_repeats must be the integer 10"):
        validation_workflow._collection_source(request, root)


@pytest.mark.parametrize("historical", [False, True], ids=["frozen-producer", "before-frozen-digests"])
def test_glm_publication_policy_uses_frozen_cells_and_checkpoint_rows(tmp_path, capsys, monkeypatch, historical):
    from functools import partial

    from collector.fpm_forward import database
    from collector.fpm_forward.planner import GlmProducerDigests
    from collector.fpm_forward.repeatability import load_repeatability_source

    from aisim.support import validation_workflow
    from aisim.support.finalization import finalize

    # Publish the pair under the former single-sample label. Only the historical plan omitted producer digests.
    with monkeypatch.context() as old_writer:
        if historical:
            read_digests = GlmProducerDigests.from_runtime
            old_writer.setattr(
                GlmProducerDigests,
                "from_runtime",
                staticmethod(lambda directory=None: read_digests(directory) if directory else None),
            )
        old_writer.setattr(database, "aggregate_cell", partial(database.aggregate_cell, median_policy=False))
        _, request, _, root = _glm_producer_collection(tmp_path, capsys, receipts=False)
    plan = load_repeatability_source(next((root / "fpm-artifacts").iterdir()))
    path = next((root / "fpm-checkpoint").rglob("fpm_forward.json"))
    checkpoint = json.loads(path.read_bytes())
    publication = checkpoint["database"]
    parquet, metadata = Path(publication["parquet"]), Path(publication["metadata"])
    sealed = parquet.read_bytes(), metadata.read_bytes()
    assert json.loads(sealed[1])["measurement_policy"] == database.SINGLE_SAMPLE_MEASUREMENT_POLICY
    if historical:
        # The collecting runner sealed the canonical rows independently of the database sidecar.
        pair = database.validate_formal_database_commit(parquet, metadata, plan)
        publication["cell_rows"] = pair["cell_rows"]
        _write(path, checkpoint)
        validation_workflow._collection_source(request, root)
        finalize(request, root, tmp_path / "historical")
        del publication["cell_rows"]
        _write(path, checkpoint)
        error = "rows differ"
    else:
        error = "measurement_policy differs from the GLM producer cell"
        with pytest.raises(ValueError, match=error):
            database.validate_formal_database_commit(parquet, metadata, plan)
    with pytest.raises(ValueError, match=error):
        finalize(request, root, tmp_path / "refused")
    with pytest.raises(ValueError, match=error):
        validation_workflow._collection_source(request, root)
    assert not (tmp_path / "refused").exists()
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_glm_publication_reads_the_hash_block_of_the_accepted_deployment(tmp_path, capsys, phase):
    from aisim.support import validation_workflow
    from aisim.support.finalization import finalize

    _, request, _, root = _glm_producer_collection(tmp_path, capsys)
    assert request.profile_deployment().resources.runtime_memory.hash_block_size_tokens == 2176
    artifacts = {
        path: json.loads(path.read_bytes()) for path in root.glob("fpm-artifacts/*/cells/*/raw/*/benchmark.json")
    }
    ((artifact, payload),) = ((path, data) for path, data in artifacts.items() if data["config"]["mode"] == phase)
    payload["serving_config"].update(block_size=1088, hash_block_size=1088)
    _write(artifact, payload)
    with pytest.raises(
        ValueError, match="hash_block_size differs from the accepted deployment: expected 2176, found 1088"
    ):
        finalize(request, root, tmp_path / "refused")
    with pytest.raises(
        ValueError, match="hash_block_size differs from the accepted deployment: expected 2176, found 1088"
    ):
        validation_workflow._collection_source(request, root)


@pytest.mark.parametrize("receipts", [True, False], ids=["receipts", "no-receipts"])
def test_glm_producer_campaign_finalizes_after_a_change_of_a_producer_file_only_with_receipts(
    tmp_path, capsys, monkeypatch, receipts
):
    from collector.fpm_forward import native_artifact

    from aisim.support.finalization import finalize

    _, request, _, root = _glm_producer_collection(tmp_path, capsys, receipts=receipts)
    changed = tmp_path / "changed-producer"
    shutil.copytree(native_artifact._GLM_RUNTIME, changed)
    with (changed / "glm53flash_prefix_scheduler.py").open("a") as handle:
        handle.write("# one more line\n")
    monkeypatch.setattr(native_artifact, "_GLM_RUNTIME", changed)
    native_artifact._glm_producer_record.cache_clear()
    try:
        if receipts:
            finalize(request, root, tmp_path / "finalized")
        else:
            with pytest.raises(ValueError, match="lacks valid producer.overlay_sha256"):
                finalize(request, root, tmp_path / "finalized")
    finally:
        monkeypatch.undo()
        native_artifact._glm_producer_record.cache_clear()


def test_finalized_request_with_another_warmup_count_needs_a_fresh_probe(tmp_path, capsys):
    from aisim.support.finalization import finalize
    from aisim.support.runtime import verify_runtime_profile

    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, warmup_iterations=0)
    target = tmp_path / "finalized"
    finalize(request, root, target)
    finalized = SupportRequest.from_yaml(target / "request.yaml")
    assert verify_runtime_profile(finalized) is None
    for other in (5, None):
        with pytest.raises(
            ValueError, match="finalized runtime settings changed; a compatible fresh probe is required"
        ):
            verify_runtime_profile(_with_warmup_iterations(finalized, other))


_DROPPED_POINTS = (
    '{"decode":{"cache_capacity":0,"candidates":97,"token_budget":16},'
    '"prefill":{"cache_capacity":0,"candidates":496,"mamba_align_split":0}}'
)


def test_onboarding_shows_the_dropped_points_of_a_generated_list(tmp_path, capsys, monkeypatch):
    from types import SimpleNamespace

    from aisim.support import fpm

    line = "Point list: candidates and dropped points by phase and rule: "
    generated = SimpleNamespace(options=SimpleNamespace(benchmark_points_dropped_json=_DROPPED_POINTS))
    fpm._report_dropped_points(generated)
    captured = capsys.readouterr()
    assert captured.err == line + _DROPPED_POINTS + "\n"
    assert captured.out == ""
    fpm._report_dropped_points(SimpleNamespace(options=SimpleNamespace(benchmark_points_dropped_json=None)))
    assert capsys.readouterr() == ("", "")

    checkpoint, _, _, files = _imported(tmp_path, capsys, capacity_multiplier=10)
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    capsys.readouterr()
    commands = json.loads((root / "commands.json").read_text())
    preview = commands["fpm_run_local"][1:]
    preview.remove("--execute")
    resolved = []

    def resolve(command):
        resolved.append(command)
        return None, (generated, {})

    monkeypatch.setattr(fpm, "_resolve_execution", resolve)
    assert cli.main(preview) == 0
    captured = capsys.readouterr()
    assert line + _DROPPED_POINTS in captured.err.splitlines()
    assert len(resolved) == 1
    assert captured.out == shlex.join(resolved[0]) + "\n"


def test_glm_preview_shows_the_dropped_points_of_the_planned_list(tmp_path, capsys, monkeypatch):
    from aisim.support import fpm

    # The model is the local checkpoint folder of the fixture, so the planner reads no remote repository.
    checkpoint, _, _, files = _imported(
        tmp_path, capsys, tp=4, layout="glm_tp4", model=str(tmp_path / "model-checkpoint"), warmup_iterations=0
    )
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    capsys.readouterr()
    preview = json.loads((root / "commands.json").read_text())["fpm_run_local"][1:]
    preview.remove("--execute")
    real_resolve = fpm._resolve_execution
    plans = []

    def resolve(command):
        args, resolved = real_resolve(command)
        plans.append(resolved[0])
        return args, resolved

    monkeypatch.setattr(fpm, "_resolve_execution", resolve)
    assert cli.main(preview) == 0
    captured = capsys.readouterr()
    prefix = "Point list: candidates and dropped points by phase and rule: "
    lines = [line for line in captured.err.splitlines() if line.startswith(prefix)]
    assert len(lines) == 1
    assert len(plans) == 1
    dropped = plans[0].to_dict()["point_generation"]["dropped_points"]
    assert set(dropped) == {"prefill", "decode"}
    assert json.loads(lines[0].removeprefix(prefix)) == dropped


@pytest.mark.parametrize("worker_type", ["prefill", "decode", "aggregated"])
def test_serving_role_round_trip_import_collection_and_finalization(tmp_path, capsys, worker_type):
    import pyarrow.parquet as pq
    from collector.fpm_forward.repeatability import load_repeatability_source

    from aisim.support.finalization import finalization_manifest, finalize
    from aisim.support.plan import check_plan
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, request, _, root = _completed_runtime_collection(tmp_path, capsys, worker_type=worker_type)
    assert request.worker_type == request.profile_deployment().worker_type == worker_type
    assert report(_load(checkpoint), checkpoint)["configurations"]["tp2"]["profile_accepted"]
    plan_path = next((root / "fpm-artifacts").glob("*/collection-plan.json"))
    frozen = load_repeatability_source(plan_path.parent)
    assert frozen.options.worker_type == worker_type
    assert {cell.workload_kind for cell in frozen.cells} == set(request.collection_phases)
    target = tmp_path / "finalized"
    finalize(request, root, target)
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    assert resolved.worker_type == resolved.profile_deployment().worker_type == worker_type
    assert resolved.collection.cudagraph_mode == request.collection.cudagraph_mode
    assert (
        resolved.profile_deployment().resources.runtime_memory.kv_cache_bytes
        == request.profile_deployment().resources.runtime_memory.kv_cache_bytes
    )
    evidence = finalization_manifest(resolved)
    assert evidence["runtime_compatibility"]["status"] == "compatible"
    assert len(evidence["formal_data"]) == 2
    parquet = next((target / "systems/data").rglob("fpm_forward_perf.parquet"))
    assert set(pq.read_table(parquet).column("workload_kind").to_pylist()) == set(request.collection_phases)
    verify_runtime_profile(resolved)
    check_plan(resolved, target)


def _run_decode_with_prefix_caching(index):
    """Give the decode phase of an observation index the records of a run with prefix caching on.

    With prefix caching on, vLLM 0.33.0 resolves the Mamba cache mode to align and the Mamba block to the attention
    block (models/config.py:763-779, platforms/interface.py:1114-1115). The engine core then gives the scheduler the
    LCM and the GCD of the group blocks as its block and hash block sizes (v1/core/kv_cache_utils.py:860-891). The
    prefill records of the same run hold these values, so each decode record takes the cache and the cache settings of
    the prefill record of its rank.
    """
    document = json.loads(index.read_text())
    phase = document["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]
    first_workers: dict = {}
    for reference in phase["artifacts"]:
        if reference.get("kind") != "observation":
            continue
        path = index.parent / reference["path"]
        assert path.parent.name == "decode"
        record = json.loads(path.read_text())
        prefill = json.loads((path.parent.parent / "prefill" / path.name).read_text())
        assert (record["kind"], record["dp_rank"], record["tp_rank"]) == (
            prefill["kind"],
            prefill["dp_rank"],
            prefill["tp_rank"],
        )
        record["cache"] = prefill["cache"]
        record["resolved_config"]["cache_config"] = prefill["resolved_config"]["cache_config"]
        _derive_observer_copies(record, first_workers)
        _write(path, record)
        reference["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)


def test_formal_collection_compares_prefix_caching_of_every_phase(tmp_path, capsys):
    from aisim.support.runtime import verify_collection_runtime

    # Both records hold the prefill phase's settings, and both first worker records belong to prefill. Decode runs
    # without prefix caching, so its Mamba groups hold max_model_len tokens per block.
    _, request, _, root = _completed_runtime_collection(
        tmp_path, capsys, layout="mamba_hybrid", decode_prefix_caching=False
    )
    checkpoint = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    index = Path(checkpoint["runtime_observations"])
    compatibility = verify_collection_runtime(request, index, collection_checkpoint=checkpoint)["compatibility"]
    assert compatibility["status"] == "compatible"
    # The probe's decode phase runs without prefix caching and hashes 4096-token blocks. A formal decode phase that ran
    # with prefix caching on is refused too, although its records agree with each other.
    _run_decode_with_prefix_caching(index)
    with pytest.raises(ValueError, match="decode: runtime prefix-caching settings differ from the accepted probe"):
        verify_collection_runtime(request, index, collection_checkpoint=checkpoint)


def _formal_phase_bindings(tmp_path, capsys, *, decode_prefix_caching=False):
    """A completed formal campaign of the mamba_hybrid probe, its observation index and a binding builder."""
    from collector.fpm_forward.cli import _parser
    from collector.fpm_forward.entry import _load_generator_overrides
    from collector.fpm_forward.repeatability import load_repeatability_source

    # By default decode runs without prefix caching: its Mamba groups hold max_model_len tokens per block in none
    # mode, while the accepted record holds the prefill phase's align mode and 64-token blocks.
    _, request, _, root = _completed_runtime_collection(
        tmp_path, capsys, layout="mamba_hybrid", decode_prefix_caching=decode_prefix_caching
    )
    checkpoint_path = root / "fpm-checkpoint/fpm_forward.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    campaign = root / "fpm-artifacts" / checkpoint["plan_sha256"][:16]
    args = _parser().parse_args(json.loads((root / "commands.json").read_text())["fpm_plan_local"][3:])
    _write(campaign / "generator-overrides.json", _load_generator_overrides(args))
    plan = load_repeatability_source(campaign)
    index = Path(checkpoint["runtime_observations"])

    def bindings():
        # One binding per phase of the formal campaign, as collection readiness selects them.
        return [
            {
                "phase": cell.workload_kind,
                "plan": {"path": str(campaign / "collection-plan.json"), "sha256": plan.sha256},
                "checkpoint": {
                    "path": str(checkpoint_path),
                    "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                },
                "observations": {"path": str(index), "sha256": hashlib.sha256(index.read_bytes()).hexdigest()},
                "attempt_id": checkpoint["runtime_observation_attempt_id"],
                "collector_attempt_id": checkpoint["cells"][cell.cell_id]["attempt_id"],
            }
            for cell in plan.cells
        ]

    return request, index, bindings


def _resolve_decode_prefix_match_unit(index, tokens):
    """Give every decode process of an observation index a prefix-match unit of ``tokens``.

    With prefix caching on, the vLLM 0.33.0 engine core then hashes in that many tokens
    (v1/core/kv_cache_utils.py:890-898). No block size follows the unit, so only the resolved setting and both copies
    of the scheduler's hash block size change.
    """
    document = json.loads(index.read_text())
    phase = document["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]
    for reference in phase["artifacts"]:
        if reference.get("kind") != "observation":
            continue
        path = index.parent / reference["path"]
        record = json.loads(path.read_text())
        record["resolved_config"]["cache_config"]["prefix_match_unit"] = tokens
        if record["kind"] == "scheduler":
            record["cache"]["hash_block_size"] = record["cache"]["prefix_caching"]["hash_block_size"] = tokens
        _write(path, record)
        reference["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)


@pytest.mark.parametrize(
    "decode_prefix_caching,change,error",
    [
        # Both runs hash 64-token blocks in decode with prefix caching on. The formal decode processes resolve a
        # 32-token prefix-match unit, which changes their hash block size and no cache group, so only the
        # prefix-caching settings of the phase differ from the accepted probe.
        (True, "prefix_match_unit", "decode: runtime prefix-caching settings differ from the accepted probe"),
        # The probe's decode phase runs without prefix caching. A formal decode phase that ran with prefix caching on
        # holds align-mode Mamba groups of 64-token blocks. vLLM changes these groups together with the prefix-caching
        # mode, and the binding compares the raw groups of the phase first, so the cache geometry check refuses it.
        (False, "prefix_caching_mode", "decode: runtime cache group geometry differs from the accepted probe"),
    ],
    ids=["prefix_match_unit", "prefix_caching_mode"],
)
def test_formal_phase_binding_compares_prefix_caching_per_phase(tmp_path, capsys, decode_prefix_caching, change, error):
    from aisim.support.runtime import verify_collection_runtime_bindings

    request, index, bindings = _formal_phase_bindings(tmp_path, capsys, decode_prefix_caching=decode_prefix_caching)
    result = verify_collection_runtime_bindings(request, bindings())
    assert result["status"] == "complete"
    assert result["phases"]["decode"]["provenance"]["prefix_caching"]["decode"] == (
        {"enable_prefix_caching": True, "mamba_cache_mode": "align", "hash_block_size_tokens": 64}
        if decode_prefix_caching
        else {"enable_prefix_caching": False, "mamba_cache_mode": "none", "hash_block_size_tokens": 4096}
    )
    if change == "prefix_match_unit":
        _resolve_decode_prefix_match_unit(index, 32)
    else:
        _run_decode_with_prefix_caching(index)
    with pytest.raises(ValueError, match=error):
        verify_collection_runtime_bindings(request, bindings())


def _write_transfer_bytes_for_every_cache_shape(monkeypatch):
    """Keep only the phase condition of the transfer writer, so that the import writes values for mamba_hybrid records.

    The formal campaigns of these tests hold mamba_hybrid records, which are outside the measured cache shape.
    """
    from collector.fpm_forward import runtime_observations

    def refusal(cache, runtime_version):
        if cache["prefix_caching"]["enable_prefix_caching"]:
            return None
        return runtime_observations._TRANSFER_PHASE_REFUSAL

    monkeypatch.setattr(runtime_observations, "_transfer_shape_refusal", refusal)


def test_formal_phase_binding_leaves_the_transfer_bytes_to_the_phases_with_prefix_caching(
    tmp_path, capsys, monkeypatch
):
    from aisim.support.runtime import verify_collection_runtime_bindings

    # The accepted probe takes its transfer bytes from the prefill phase. The decode phase runs without prefix
    # caching, so its own import holds none, and the binding still matches the accepted probe.
    _write_transfer_bytes_for_every_cache_shape(monkeypatch)
    request, _, bindings = _formal_phase_bindings(tmp_path, capsys)
    accepted = [group.transfer_bytes_per_block for group in request.profile_deployment().resources.cache_groups]
    assert None not in accepted
    result = verify_collection_runtime_bindings(request, bindings())
    assert result["status"] == "complete"
    phases = {
        phase: [group.get("transfer_bytes_per_block") for group in item["resources"]["cache_groups"]]
        for phase, item in result["phases"].items()
    }
    assert phases == {"prefill": accepted, "decode": [None, None, None]}
    assert [group["transfer_bytes_per_block"] for group in result["resources"]["cache_groups"]] == accepted


def test_formal_observations_of_the_whole_role_compare_the_transfer_bytes(tmp_path, capsys):
    from aisim.support.runtime import runtime_probe_manifest, verify_collection_runtime

    # The formal observations copy the accepted probe evidence. One Mamba group then lies 4,096 bytes further in
    # every worker record: the cache groups stay the same, and only the transfer bytes of the import differ.
    checkpoint, _, request, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    formal = tmp_path / "formal"
    shutil.copytree(Path(runtime_probe_manifest(request)["observations_index"]).parent, formal)
    assert verify_collection_runtime(request, formal / "observations.json")["compatibility"]["status"] == "compatible"
    _mutate(formal / "observations.json", _shift_group(3))
    with pytest.raises(ValueError, match="formal runtime cache layout or settings differ from the accepted probe"):
        verify_collection_runtime(request, formal / "observations.json")


def test_formal_observations_of_a_session_saved_without_the_transfer_bytes_compare_as_saved(
    tmp_path, capsys, monkeypatch
):
    from aisim.support.runtime import runtime_probe_manifest, verify_collection_runtime

    # The session was imported and accepted before the import wrote transfer bytes, so its saved profile holds none.
    # The comparison of the whole role compares the saved fields only, as it did then: formal observations that move
    # one Mamba group by 4,096 bytes, with the same cache groups, stay compatible.
    _save_without_transfer_bytes(monkeypatch)
    checkpoint, _, request, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    monkeypatch.undo()
    assert "transfer_bytes_per_block" not in _saved_group_keys(request)
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    formal = tmp_path / "formal"
    shutil.copytree(Path(runtime_probe_manifest(request)["observations_index"]).parent, formal)
    _mutate(formal / "observations.json", _shift_group(3))
    result = verify_collection_runtime(request, formal / "observations.json")
    assert result["compatibility"]["status"] == "compatible"


def _bump_transfer_bytes(monkeypatch):
    """Add the value of the record key test_transfer_bump to every transfer value that the import computes.

    No synthetic formal collection holds the measured cache shape, so a test marks the records whose own transfer
    bytes differ.
    """
    from collector.fpm_forward import runtime_observations

    table, values = runtime_observations._nixl_region_table, runtime_observations._region_table_bytes
    monkeypatch.setattr(
        runtime_observations,
        "_nixl_region_table",
        lambda cache: {**table(cache), "test_transfer_bump": cache.get("test_transfer_bump", 0)},
    )
    monkeypatch.setattr(
        runtime_observations,
        "_region_table_bytes",
        lambda region_table: [value + region_table["test_transfer_bump"] for value in values(region_table)],
    )


def test_formal_phase_binding_compares_the_transfer_bytes_of_a_phase_with_prefix_caching(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import verify_collection_runtime_bindings

    # Both phases run with prefix caching, so the import of each bound phase holds transfer bytes. The formal decode
    # records then give other values, which the comparison of the bound phase reports.
    _write_transfer_bytes_for_every_cache_shape(monkeypatch)
    _bump_transfer_bytes(monkeypatch)
    request, index, bindings = _formal_phase_bindings(tmp_path, capsys, decode_prefix_caching=True)
    assert None not in [group.transfer_bytes_per_block for group in request.profile_deployment().resources.cache_groups]
    assert verify_collection_runtime_bindings(request, bindings())["status"] == "complete"

    def bump(record):
        if record["kind"] == "worker" and record["phase"] == "decode":
            record["cache"]["test_transfer_bump"] = 4096

    _mutate(index, bump)
    with pytest.raises(ValueError, match="decode: runtime cache layout or settings differ from the accepted probe"):
        verify_collection_runtime_bindings(request, bindings())


def test_formal_phase_binding_compares_a_phase_with_prefix_caching_that_holds_no_transfer_bytes(
    tmp_path, capsys, monkeypatch
):
    from aisim.support.runtime import verify_collection_runtime_bindings

    # Both phases run with prefix caching. In the formal decode phase TP rank 1 gives other values than TP rank 0, so
    # the import of that phase holds no value. It ran with prefix caching, so its comparison keeps the field.
    _write_transfer_bytes_for_every_cache_shape(monkeypatch)
    _bump_transfer_bytes(monkeypatch)
    request, index, bindings = _formal_phase_bindings(tmp_path, capsys, decode_prefix_caching=True)
    assert verify_collection_runtime_bindings(request, bindings())["status"] == "complete"

    def bump(record):
        if record["kind"] == "worker" and record["phase"] == "decode" and record["tp_rank"] == 1:
            record["cache"]["test_transfer_bump"] = 4096

    _mutate(index, bump)
    with pytest.raises(ValueError, match="decode: runtime cache layout or settings differ from the accepted probe"):
        verify_collection_runtime_bindings(request, bindings())


def test_formal_phase_binding_of_a_session_saved_without_the_transfer_bytes_compares_as_saved(
    tmp_path, capsys, monkeypatch
):
    from aisim.support.runtime import verify_collection_runtime_bindings

    # The session was imported before the import wrote transfer bytes. Both phases run with prefix caching, and the
    # formal decode phase gives other values. The saved resources hold no value, so the comparison leaves it out.
    _save_without_transfer_bytes(monkeypatch)
    request, index, bindings = _formal_phase_bindings(tmp_path, capsys, decode_prefix_caching=True)
    monkeypatch.undo()
    assert "transfer_bytes_per_block" not in _saved_group_keys(request)
    _write_transfer_bytes_for_every_cache_shape(monkeypatch)
    _bump_transfer_bytes(monkeypatch)

    def bump(record):
        if record["kind"] == "worker" and record["phase"] == "decode":
            record["cache"]["test_transfer_bump"] = 4096

    _mutate(index, bump)
    assert verify_collection_runtime_bindings(request, bindings())["status"] == "complete"


def test_reversed_phase_bindings_merge_into_the_record_of_the_first_collection_phase(tmp_path, capsys):
    from aisim.support.runtime import verify_collection_runtime_bindings

    request, _, bindings = _formal_phase_bindings(tmp_path, capsys)
    # The record holds the role's first collection phase, prefill, in whatever order the caller binds.
    resources = verify_collection_runtime_bindings(request, bindings()[::-1])["resources"]
    runtime = resources["runtime_memory"]
    assert (runtime["enable_prefix_caching"], runtime["mamba_cache_mode"], runtime["hash_block_size_tokens"]) == (
        True,
        "align",
        64,
    )
    assert [group["block_size_tokens"] for group in resources["cache_groups"]] == [64, 64, 64]
    assert resources == verify_collection_runtime_bindings(request, bindings())["resources"]


def _record_decode_state_block_size(index, tokens):
    """Give every Mamba group in the decode records of an observation index a block of ``tokens`` tokens.

    The decode phase must run with prefix caching on. Every record of the phase changes together: the resolved
    mamba_block_size, the block of each Mamba group that vLLM 0.33.0 builds from it (mamba/abstract.py:72-80), the
    kernel block of its views and of the runner (v1/worker/utils.py:614-625, :677-679), and the scheduler's block and
    hash block sizes (v1/core/kv_cache_utils.py:860-891).
    Each Mamba view keeps one kernel block per pool block, so the phase still validates on its own.
    """
    document = json.loads(index.read_text())
    phase = document["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]
    first_workers: dict = {}
    for reference in phase["artifacts"]:
        path = index.parent / reference["path"]
        record = json.loads(path.read_text())
        cache = record["cache"]
        groups = cache["groups"]
        mamba = [position for position, group in enumerate(groups) if group["spec_type"].endswith(".MambaSpec")]
        assert mamba
        for position in mamba:
            groups[position]["block_size_tokens"] = tokens
            if record["kind"] == "worker":
                cache["model_runner"]["kernel_block_sizes"][position] = tokens
                for name in groups[position]["layer_names"]:
                    for view in cache["layer_tensors"][name]:
                        view["kernel_block_size_tokens"] = tokens
        record["resolved_config"]["cache_config"]["mamba_block_size"] = tokens
        if record["kind"] == "scheduler":
            # The fixture sets no prefix-match unit, and every one of its groups takes part in prefix caching. With
            # prefix caching on in align mode, the scheduler block is the LCM of the group blocks and the hash block
            # is their GCD.
            evidence = cache["prefix_caching"]
            assert evidence["enable_prefix_caching"] and evidence["mamba_cache_mode"] == "align"
            assert record["resolved_config"]["cache_config"]["prefix_match_unit"] is None
            blocks = [group["block_size_tokens"] for group in groups]
            cache["block_size"] = evidence["block_size"] = math.lcm(*blocks)
            cache["hash_block_size"] = evidence["hash_block_size"] = math.gcd(*blocks)
        _derive_observer_copies(record, first_workers)
        _write(path, record)
        reference["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)


def test_formal_phase_binding_compares_the_raw_block_size_of_a_state_group(tmp_path, capsys):
    from aisim.support.runtime import verify_collection_runtime_bindings

    # Decode runs with prefix caching on, so the accepted probe's decode Mamba groups hold the 64-token block of align
    # mode. The formal decode Mamba groups hold 2048-token blocks, which breaks only vLLM's align rule that the Mamba
    # block size equals the block size (vLLM 0.33.0 platforms/interface.py:1114-1115). The import does not check that
    # rule.
    request, index, bindings = _formal_phase_bindings(tmp_path, capsys, decode_prefix_caching=True)
    # The whole-record comparison leaves out the block sizes of state groups, so the raw groups of the bound phase
    # are the only check of the decode Mamba block.
    _record_decode_state_block_size(index, 2048)
    with pytest.raises(ValueError, match="decode: runtime cache group geometry differs from the accepted probe"):
        verify_collection_runtime_bindings(request, bindings())


def test_formal_collection_compares_the_cache_geometry_of_every_phase(tmp_path, capsys):
    from aisim.support.runtime import verify_collection_runtime

    # Decode runs with prefix caching on, so the accepted probe's decode Mamba groups hold 64-token blocks. The first
    # worker records and the resource records belong to prefill, so only a per-phase comparison sees the decode block.
    # The formal decode Mamba groups hold 2048-token blocks: the scheduler still hashes in their GCD with the
    # attention block, 64 tokens, so the prefix-caching settings of the phase stay equal. The records break only
    # vLLM's align rule that the Mamba block size equals the block size (vLLM 0.33.0 platforms/interface.py:1114-1115),
    # which the import does not check.
    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    checkpoint = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    index = Path(checkpoint["runtime_observations"])
    _record_decode_state_block_size(index, 2048)
    with pytest.raises(ValueError, match="decode: runtime cache group geometry differs from the accepted probe"):
        verify_collection_runtime(request, index, collection_checkpoint=checkpoint)


@pytest.mark.parametrize("decode_block", [None, 2048])
def test_finalization_compares_the_cache_geometry_of_every_formal_phase(tmp_path, capsys, decode_block):
    from aisim.support.finalization import finalization_manifest, finalize
    from aisim.support.runtime import verify_runtime_profile

    # Without an edit, decode runs without prefix caching, so its Mamba blocks differ from those of prefill in the
    # probe and in the formal run alike, and finalization accepts the role. The edited case runs decode with prefix
    # caching on, where 2048-token Mamba blocks keep the scheduler's 64-token hash block and break only vLLM's align
    # rule (vLLM 0.33.0 platforms/interface.py:1114-1115), which the import does not check.
    _, request, _, root = _completed_runtime_collection(
        tmp_path, capsys, layout="mamba_hybrid", decode_prefix_caching=decode_block is not None
    )
    target = tmp_path / "finalized"
    if decode_block is None:
        finalize(request, root, target)
        resolved = SupportRequest.from_yaml(target / "request.yaml")
        assert finalization_manifest(resolved)["runtime_compatibility"]["status"] == "compatible"
        # Re-verification of the finalized profile runs the formal comparison again.
        verify_runtime_profile(resolved)
        return
    checkpoint = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    _record_decode_state_block_size(Path(checkpoint["runtime_observations"]), decode_block)
    # Finalization verifies the formal observations against the accepted probe before it writes anything.
    with pytest.raises(ValueError, match="decode: runtime cache group geometry differs from the accepted probe"):
        finalize(request, root, target)
    assert not target.exists()


def _reviewed_capacity_revision(tmp_path, capsys, resource_overrides=None, *, formal_status=None):
    checkpoint, original, files, root = _completed_runtime_collection(
        tmp_path, capsys, resource_overrides=resource_overrides
    )
    collection = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    index = Path(collection["runtime_observations"])
    document = json.loads(index.read_text())
    if formal_status is not None:
        document["configurations"]["tp2"]["attempts"][0]["status"] = formal_status
    for phase in document["configurations"]["tp2"]["attempts"][0]["phases"].values():
        for ref in phase["artifacts"]:
            path = index.parent / ref["path"]
            record = json.loads(path.read_text())
            if record["kind"] == "scheduler":
                record["cache"]["initial_free_blocks"] -= 1
                record["cache"]["reserved_blocks"] += 1
                record["cache"]["permanent_reserved_block_ids"].append(2)
                _write(path, record)
                ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    assert _import(checkpoint, index, tmp_path / "revised", configurations=["tp2"]) == 0
    revised = Path(json.loads(capsys.readouterr().out)["configurations"]["tp2"]["request"])
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    return checkpoint, original, files, root, revised


def test_guided_collection_accepts_reviewed_formal_observation_cohort(tmp_path, capsys):
    from aisim.support.fpm import _resolve_execution

    _, _, _, _, revised = _reviewed_capacity_revision(tmp_path, capsys, formal_status="captured")
    root = tmp_path / "revised-collection"
    assert cli.main(["onboard", "plan", "--config", str(revised), "--output-dir", str(root)]) == 0
    capsys.readouterr()
    commands = json.loads((root / "commands.json").read_text())
    _, (low_level, _) = _resolve_execution(commands["fpm_plan_local"])
    assert len(low_level.cells) == 2
    guided_preview = [argument for argument in commands["fpm_run_local"][1:] if argument != "--execute"]
    assert cli.main(guided_preview) == 0
    assert "--plan-only" in capsys.readouterr().out


@pytest.mark.parametrize("claim", [False, True])
def test_finalization_reuses_original_collection_with_accepted_observed_capacity_revision(tmp_path, capsys, claim):
    from aisim.support.finalization import finalization_manifest, finalize
    from aisim.support.plan import check_plan, request_id
    from aisim.support.runtime import verify_runtime_profile

    checkpoint, original, files, root, memory_config = _reviewed_capacity_revision(
        tmp_path, capsys, resource_overrides=_LINEAR_CLAIM if claim else None
    )
    revised = SupportRequest.from_yaml(memory_config)
    # The capacity revision imports the formal observations with the same checkpoint claim, so its layout matches.
    layout = "linear" if claim else "grouped"
    assert original.profile_deployment().resources.cache_layout == layout
    assert revised.profile_deployment().resources.cache_layout == layout
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    accepted = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="smaller than the accepted bound"):
        finalize(original, root, tmp_path / "unreviewed")
    with pytest.raises(ValueError, match="different request identity"):
        check_plan(revised, root)
    target = tmp_path / "resolved-revision"
    assert (
        cli.main(
            [
                "onboard",
                "finalize",
                "--config",
                files["request"],
                "--output-dir",
                str(root),
                "--memory-config",
                str(memory_config),
                "--resolved-output-dir",
                str(target),
            ]
        )
        == 0
    )
    capsys.readouterr()
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    assert resolved.profile_deployment().resources.cache_layout == layout
    manifest = finalization_manifest(resolved)
    assert manifest["source_request_id"] == request_id(original)
    assert manifest["memory_revision"]["request_id"] == request_id(revised)
    assert resolved.profile_deployment().resources.runtime_memory.kv_cache_bytes == (
        revised.profile_deployment().resources.runtime_memory.kv_cache_bytes
    )
    assert before == {path: path.read_bytes() for path in before}
    assert checkpoint.read_bytes() == accepted
    check_plan(resolved, target)
    verify_runtime_profile(resolved)
    state = _load(checkpoint)
    artifacts = {key: {"archived": True} for key in state.configurations["tp2"].artifacts}
    artifacts["resolved-request"] = {"path": str(target / "request.yaml"), "kind": "request"}
    state, _ = save_checkpoint(
        checkpoint,
        patch={
            "configurations": {
                "tp2": {
                    "draft_request": resolved.model_dump(mode="json", exclude_none=True),
                    "artifacts": artifacts,
                }
            }
        },
        expected_revision=state.revision,
        accept=[],
    )
    assert state.configurations["tp2"].acceptance is None
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    memory_config.write_text(memory_config.read_text() + "\n")
    with pytest.raises(ValueError, match="memory revision.*changed"):
        verify_runtime_profile(resolved)


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("runtime", "non-capacity"),
        ("layout", "non-capacity"),
        ("workload", "non-capacity"),
        ("capacity_increase", "must lower"),
        ("capacity_override", "without capacity overrides"),
        ("forged_observation", "saved observed resources differ"),
        ("missing_attempts", "complete formal collection attempt bindings"),
        ("wrong_attempt", "different collection attempt"),
    ],
)
def test_capacity_revision_rejects_unrelated_changes_and_unverified_evidence(tmp_path, capsys, change, diagnostic):
    from aisim.support.runtime import verify_collection_runtime

    _, original, _, root, memory_config = _reviewed_capacity_revision(tmp_path, capsys)
    revised = SupportRequest.from_yaml(memory_config)
    resources = revised.profile_deployment().resources
    evidence = json.loads(resources.runtime_memory.provenance)
    checkpoint = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    index = Path(checkpoint["runtime_observations"])
    if change == "runtime":
        revised.collection.gpu_memory_utilization = 0.8
    elif change == "layout":
        resources.cache_groups[0].page_size_bytes += 128
    elif change == "workload":
        revised.workload.request_count += 1
    elif change == "capacity_increase":
        resources.runtime_memory.kv_cache_bytes = (
            original.profile_deployment().resources.runtime_memory.kv_cache_bytes + 128
        )
    elif change == "capacity_override":
        resources.runtime_memory.kv_cache_bytes -= 128
        evidence["user_overrides"] = {
            "runtime_memory.kv_cache_bytes": {"value": resources.runtime_memory.kv_cache_bytes}
        }
    elif change == "forged_observation":
        evidence["observed_resources"]["runtime_memory"]["kv_cache_bytes"] -= 128
    elif change == "missing_attempts":
        checkpoint = None
    elif change == "wrong_attempt":
        checkpoint["runtime_observation_attempt_id"] = "unrelated"
    resources.runtime_memory.provenance = json.dumps(evidence)
    with pytest.raises(ValueError, match=diagnostic):
        verify_collection_runtime(original, index, collection_checkpoint=checkpoint, memory_request=revised)


def test_capacity_revision_requires_acceptance_and_exact_formal_observations(tmp_path, capsys):
    from aisim.support.finalization import finalize
    from aisim.support.runtime import verify_collection_runtime

    checkpoint, original, _, root, memory_config = _reviewed_capacity_revision(tmp_path, capsys)
    formal = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    source = Path(formal["runtime_observations"])
    unrelated = tmp_path / "other-attempt"
    shutil.copytree(source.parent, unrelated)
    index = unrelated / source.name
    document = json.loads(index.read_text())
    attempt = document["configurations"]["tp2"]["attempts"][0]
    attempt["attempt_id"] = "unrelated-parent"
    document["configurations"]["tp2"]["active_attempt_id"] = attempt["attempt_id"]
    for phase in attempt["phases"].values():
        for ref in [phase["launch_manifest"], *phase["artifacts"]]:
            path = index.parent / ref["path"]
            record = json.loads(path.read_text())
            record["attempt_id"] = attempt["attempt_id"]
            _write(path, record)
            ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    assert _import(checkpoint, index, tmp_path / "unrelated-revision", configurations=["tp2"]) == 0
    revised_path = json.loads(capsys.readouterr().out)["configurations"]["tp2"]["request"]
    revised = SupportRequest.from_yaml(revised_path)
    with pytest.raises(ValueError, match="explicit acceptance"):
        finalize(original, root, tmp_path / "unaccepted", memory_config=revised_path)
    assert not (tmp_path / "unaccepted").exists()
    with pytest.raises(ValueError, match="same complete formal collection observations"):
        verify_collection_runtime(original, source, collection_checkpoint=formal, memory_request=revised)
    # The previously reviewed request is no longer the checkpoint's accepted
    # draft, even though its immutable evidence is still available.
    with pytest.raises(ValueError, match="explicit acceptance"):
        finalize(original, root, tmp_path / "superseded", memory_config=memory_config)


def test_legacy_cell_without_selected_hash_block_still_binds_measured_glm_size(tmp_path, capsys):
    from aisim import _runtime
    from aisim.support.finalization import _merge_resources
    from aisim.support.runtime import verify_runtime_profile

    _, _, request, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    observed = verify_runtime_profile(request)["resources"]
    selected = dict(observed["runtime_memory"])
    assert selected["hash_block_size_tokens"] > 0
    archive = {}
    _merge_resources([observed], archive, source_references=True, observation_format="source_references")
    (cell,) = archive["cell_observations"]
    assert cell["runtime_memory"].pop("hash_block_size_tokens") == selected["hash_block_size_tokens"]
    evidence = (json.dumps(archive), None, "auto")
    selected.pop("provenance")
    _runtime.GroupedPdObservation("prefill", evidence, memory=json.dumps(selected))
    selected["hash_block_size_tokens"] *= 2
    with pytest.raises(ValueError, match="hash_block_size_tokens"):
        _runtime.GroupedPdObservation("prefill", evidence, memory=json.dumps(selected))


def test_runtime_import_and_compact_finalization_bind_initialized_transfer_evidence(tmp_path, capsys):
    from aisim.support.finalization import _merge_resources
    from aisim.support.runtime import runtime_probe_manifest, verify_runtime_profile

    _, _, request, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    direct = verify_runtime_profile(request)
    manifest = runtime_probe_manifest(request)
    expected = direct["provenance"]["runtime_settings"]
    settings = manifest["nixl_observation"]["runtime_settings"]
    assert settings["model_config"]["model"] == expected["model_config"]["model"]
    assert settings["cache_config"]["cache_dtype"] == expected["cache_config"]["cache_dtype"]
    from aisim import _runtime

    (Path(manifest["observations_index"]).parent / "review-notes.txt").write_text("outside the captured inventory")
    manifest["source_artifacts"].reverse()
    memory = request.profile_deployment().resources.runtime_memory
    memory.provenance = json.dumps(manifest)
    assert verify_runtime_profile(request)["status"] == "complete"
    assert _runtime.observed_model_dtype(memory.provenance)
    for schema in (None, "aisimulate-onboarding-runtime-probe/v1"):
        edited = {**manifest, "schema_version": schema}
        if schema is None:
            del edited["schema_version"]
        memory.provenance = json.dumps(edited)
        with pytest.raises(ValueError, match="bound NIXL observation"):
            verify_runtime_profile(request)
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(memory.provenance)
    for field in ("kind", "path", "sha256"):
        edited = json.loads(json.dumps(manifest))
        workers = [ref for ref in edited["source_artifacts"] if ref.get("kind") == "worker"]
        a, b = workers[:2]
        if field == "kind":
            a[field] = "scheduler"
        else:
            a[field], b[field] = b[field], a[field]
        memory.provenance = json.dumps(edited)
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(memory.provenance)
        with pytest.raises(ValueError, match="immutable source artifacts|source artifact changed"):
            verify_runtime_profile(request)
    for keep in (
        [ref for ref in manifest["source_artifacts"] if ref.get("kind") != "launch"],
        [ref for ref in manifest["source_artifacts"] if ref.get("kind") == "observations_index"],
        [*manifest["source_artifacts"], manifest["source_artifacts"][0]],
    ):
        memory.provenance = json.dumps({**manifest, "source_artifacts": keep})
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(memory.provenance)
    manifest["nixl_observation"]["runtime_settings"]["model_config"]["model"] += "/edited"
    request.profile_deployment().resources.runtime_memory.provenance = json.dumps(manifest)
    with pytest.raises(ValueError, match="saved NIXL settings differ"):
        verify_runtime_profile(request)

    del manifest["nixl_observation"]
    request.profile_deployment().resources.runtime_memory.provenance = json.dumps(manifest)
    with pytest.raises(ValueError, match="missing its NIXL observation"):
        verify_runtime_profile(request)
    manifest["schema_version"] = "aisimulate-onboarding-runtime-probe/v1"
    request.profile_deployment().resources.runtime_memory.provenance = json.dumps(manifest)
    assert verify_runtime_profile(request)["status"] == "complete"
    request.profile_deployment().resources.runtime_memory.provenance = json.dumps(
        {**manifest, "nixl_observation": None}
    )
    with pytest.raises(ValueError, match="invalid legacy NIXL observation"):
        verify_runtime_profile(request)

    observation = direct["resources"]
    evidence = json.loads(observation["runtime_memory"]["provenance"])
    workers = [item["evidence"] for item in evidence["artifacts"] if item["evidence"]["kind"] == "worker"]
    for rank in workers:
        rank["attention_backend"] = "FLASHINFER"
    workers[-1]["attention_backend"] = ["FLASH_ATTN", "FLASHINFER"]
    observation["runtime_memory"]["provenance"] = json.dumps(evidence)
    bad = json.loads(observation["runtime_memory"]["provenance"])
    bad["rank_capacities"][0]["available_cache_bytes"] *= 2
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _merge_resources(
            [{**observation, "runtime_memory": {**observation["runtime_memory"], "provenance": json.dumps(bad)}}],
            {},
            source_references=True,
        )
    # Each phase's raw KVCacheConfig describes its own initialized pool and block sizes.
    for item in evidence["artifacts"]:
        record = item["evidence"]
        cache = record["cache"]
        record["raw_cache_config"] = {
            "num_blocks": cache["num_blocks"],
            "groups": [{"block_size": group["block_size_tokens"]} for group in cache["groups"]],
        }
    observation["runtime_memory"]["provenance"] = json.dumps(evidence)
    # Finalization must check what the scheduler measured before replacing its record with a reference.
    sparse = copy.deepcopy(evidence)
    for row in sparse["rank_capacities"]:
        row.pop("kv_cache_bytes")
        row.pop("initial_free_blocks")
    capacity = observation["runtime_memory"]["kv_cache_bytes"]
    cell = {**observation, "runtime_memory": {**observation["runtime_memory"], "provenance": json.dumps(sparse)}}
    assert _merge_resources([cell], {}, source_references=True)["runtime_memory"]["kv_cache_bytes"] == capacity
    cell["runtime_memory"]["kv_cache_bytes"] += sparse["rank_capacities"][0]["page_size_bytes"]
    with pytest.raises(ValueError, match="kv_cache_bytes"):
        _merge_resources([cell], {}, source_references=True)
    sparse["artifacts"] = [item for item in sparse["artifacts"] if item["evidence"]["kind"] != "scheduler"]
    cell["runtime_memory"].update(kv_cache_bytes=capacity, provenance=json.dumps(sparse))
    with pytest.raises(ValueError, match="worker roster"):
        _merge_resources([cell], {}, source_references=True)
    for version in ("source_references", "source_references_v2"):
        saved = {}
        _merge_resources([observation], saved, source_references=True, observation_format=version)
        assert saved["observation_provenance"] == version
        for field in ("cache_groups", "block_size_tokens"):
            damaged = json.loads(json.dumps(saved))
            if field == "cache_groups":
                del damaged["cell_observations"][0][field]
            else:
                del damaged["cell_observations"][0]["cache_groups"][0][field]
            with pytest.raises(ValueError, match="worker roster"):
                _runtime.observed_model_dtype(json.dumps(damaged))
        if version == "source_references_v2":
            damaged = json.loads(json.dumps(saved))
            damaged["cell_observations"][0]["cache_groups"][0]["block_size_tokens"] *= 2
            with pytest.raises(ValueError, match="worker roster"):
                _runtime.observed_model_dtype(json.dumps(damaged))
        memory = saved["cell_observations"][0]["runtime_memory"]
        compact = json.loads(memory["provenance"])
        if version == "source_references":
            assert all(set(artifact) == {"path", "sha256"} for artifact in compact["artifacts"])
            assert "worker_observations" not in compact
            assert "worker_observation_digests" not in saved
            assert _runtime.observed_model_dtype(json.dumps(saved))
            for incomplete in ([None], [{"path": "missing-sha256"}]):
                memory["provenance"] = json.dumps({**compact, "artifacts": incomplete})
                with pytest.raises(ValueError, match="worker roster"):
                    _runtime.observed_model_dtype(json.dumps(saved))
            for index in ({"path": "observations.json"}, {"path": "", "sha256": "0" * 64}):
                memory["provenance"] = json.dumps({**compact, "observations_index": index})
                with pytest.raises(ValueError, match="worker roster"):
                    _runtime.observed_model_dtype(json.dumps(saved))
            for key in ("rank_capacities", "source", "runtime_settings"):
                memory["provenance"] = json.dumps({k: v for k, v in compact.items() if k != key})
                with pytest.raises(ValueError, match="worker roster"):
                    _runtime.observed_model_dtype(json.dumps(saved))
            memory["provenance"] = "{"
            with pytest.raises(ValueError, match="invalid structured runtime memory provenance"):
                _runtime.observed_model_dtype(json.dumps(saved))
            continue
        assert all(set(artifact) == {"kind", "path", "sha256"} for artifact in compact["artifacts"])
        assert [(r["phase"], r["tp_rank"], r["dp_rank"]) for r in compact["worker_observations"]] == [
            (r["phase"], r["tp_rank"], r["dp_rank"]) for r in workers
        ]
        assert compact["worker_observations"][-1]["backends"] == ["flash_attn", "flashinfer"]
        assert saved["worker_observation_digests"] == [
            _runtime.nixl_observation_digest(
                json.dumps(compact),
                compact["observations_index"]["sha256"],
                "{}",
                False,
                json.dumps(saved["cell_observations"][0]),
            )
        ]
        downgraded = {**saved, "observation_provenance": "source_references"}
        del downgraded["worker_observation_digests"]
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(json.dumps(downgraded))
        for section in ("instrumentation", "launch"):
            edited = json.loads(json.dumps(compact))
            if section == "instrumentation":
                files = edited[section]["files"]
                a, b = list(files)[:2]
                files[a], files[b] = files[b], files[a]
            else:
                edited[section]["model_config"]["sha256"] = "0" * 64
            memory["provenance"] = json.dumps(edited)
            with pytest.raises(ValueError, match="worker roster"):
                _runtime.observed_model_dtype(json.dumps(saved))
        injected = json.loads(json.dumps(compact))
        injected["artifacts"][0]["evidence"] = {"kind": "worker", "phase": "prefill"}
        memory["provenance"] = json.dumps(injected)
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(json.dumps(saved))
        for key in ("artifacts", "runtime_artifacts", "launch_artifacts"):
            edited = json.loads(json.dumps(compact))
            if edited[key]:
                edited[key][0]["sha256"] = "0" * 64
            else:
                edited[key].append({"path": "runtime.json", "sha256": "0" * 64})
            memory["provenance"] = json.dumps(edited)
            with pytest.raises(ValueError, match="worker roster"):
                _runtime.observed_model_dtype(json.dumps(saved))
        compact["artifacts"].reverse()
        compact["worker_observations"].reverse()
        memory["provenance"] = json.dumps(compact)
        assert _runtime.observed_model_dtype(json.dumps(saved))
        compact["worker_observations"][0]["backends"] = []
        memory["provenance"] = json.dumps(compact)
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(json.dumps(saved))


def test_large_runtime_provenance_reaches_supervised_recommendation_and_keeps_sources(tmp_path, capsys):
    from aisim.support.finalization import _merge_resources, _verify_collection, finalization_manifest
    from aisim.support.runtime import verify_runtime_profile

    # The fixture's arbitrary configuration label is independent of topology.
    checkpoint, original, files, root = _completed_runtime_collection(tmp_path, capsys, tp=8)
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    accepted = checkpoint.read_bytes()
    target = tmp_path / "resolved"
    assert (
        cli.main(
            [
                "onboard",
                "finalize",
                "--config",
                files["request"],
                "--output-dir",
                str(root),
                "--resolved-output-dir",
                str(target),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert before == {path: path.read_bytes() for path in before}
    assert checkpoint.read_bytes() == accepted
    resolved = SupportRequest.from_yaml(target / "request.yaml")
    assert resolved.profile_deployment().tp == 8
    manifest = finalization_manifest(resolved)
    assert manifest == json.loads((target / "finalization.json").read_text())
    assert manifest["observation_provenance"] == "source_references_v2"
    assert len(manifest["worker_observation_digests"]) == len(manifest["cell_observations"])
    observation = json.loads(manifest["cell_observations"][0]["runtime_memory"]["provenance"])
    assert len(observation["rank_capacities"]) == 16
    assert len(observation["artifacts"]) == 18
    assert all(set(reference) == {"kind", "path", "sha256"} for reference in observation["artifacts"])
    for reference in manifest["source_artifacts"]:
        assert hashlib.sha256(Path(reference["path"]).read_bytes()).hexdigest() == reference["sha256"]
    from aisim import _runtime

    damaged = resolved.model_copy(deep=True)
    memory = damaged.profile_deployment().resources.runtime_memory
    for keys in ({"runtime_probe"}, {"runtime_compatibility"}, {"runtime_probe", "runtime_compatibility"}):
        memory.provenance = json.dumps({k: v for k, v in manifest.items() if k not in keys})
        with pytest.raises(ValueError, match="requires its source runtime probe"):
            verify_runtime_profile(damaged)
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(memory.provenance)
    probe = {"schema_version": "aisimulate-onboarding-runtime-probe/v1"}
    probe["observations_index"] = manifest["runtime_probe"]["observations_index"]
    memory.provenance = json.dumps({**manifest, "runtime_probe": probe})
    with pytest.raises(ValueError, match="invalid onboarding runtime probe"):
        verify_runtime_profile(damaged)
    with pytest.raises(ValueError, match="worker roster"):
        _runtime.observed_model_dtype(memory.provenance)
    memory.provenance = json.dumps({**manifest, "schema_version": "aisimulate-onboarding-finalization/v999"})
    with pytest.raises(ValueError, match="finalization schema"):
        verify_runtime_profile(damaged)
    with pytest.raises(ValueError, match="finalization schema"):
        _runtime.observed_model_dtype(memory.provenance)
    memory.provenance = json.dumps({"source": "operator", "source_request_id": "job", "runtime_compatibility": None})
    assert verify_runtime_profile(damaged) is None
    assert _runtime.observed_model_dtype(memory.provenance) is None

    reordered = resolved.model_copy(deep=True)
    reordered_manifest = json.loads(json.dumps(manifest))
    reordered_manifest["source_artifacts"].reverse()
    child = reordered_manifest["cell_observations"][0]["runtime_memory"]
    compact = json.loads(child["provenance"])
    compact["artifacts"].reverse()
    child["provenance"] = json.dumps(compact)
    reordered.profile_deployment().resources.runtime_memory.provenance = json.dumps(reordered_manifest)
    assert verify_runtime_profile(reordered) is None
    # Keep the original source as the final occurrence, which an ordinary JSON reader would select.
    child["provenance"] = '{"source":"different",' + child["provenance"].lstrip()[1:]
    reordered.profile_deployment().resources.runtime_memory.provenance = json.dumps(reordered_manifest)
    with pytest.raises(ValueError, match="duplicate config JSON key: source"):
        verify_runtime_profile(reordered)

    for key, path_key in (("source_artifacts", "path"), ("formal_data", "relative_path")):
        edited = json.loads(json.dumps(manifest))
        edited[key].reverse()
        assert _runtime.observed_model_dtype(json.dumps(edited))
        a = edited[key][0]
        b = next(ref for ref in edited[key] if ref["sha256"] != a["sha256"])
        a[path_key], b[path_key] = b[path_key], a[path_key]
        with pytest.raises(ValueError, match="worker roster"):
            _runtime.observed_model_dtype(json.dumps(edited))
    output = tmp_path / "recommendation"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aisim",
            "recommend",
            "--config",
            str(target / "recommend/pilot.yaml"),
            "--output-dir",
            str(output),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr
    recommendation = json.loads((output / "recommendation.json").read_text())
    assert len(recommendation["candidates"]) == 1
    candidate = recommendation["candidates"][0]
    assert candidate["status"] == "failed"
    assert "FPM direct" in candidate["reason"] and "unsupported" in candidate["reason"]
    assert "bounded checkpoint budget" not in result.stderr
    events = [json.loads(line) for line in (output / "execution-events.jsonl").read_text().splitlines()]
    assert any(event["event"] == "candidate_completed" for event in events)
    verify_runtime_profile(resolved)
    observations, legacy_manifest, _, _ = _verify_collection(original, root)
    for form in ("source_references", "source_references_v2"):
        archive = copy.deepcopy(legacy_manifest)
        _merge_resources(observations, archive, source_references=True, observation_format=form)
        assert _runtime.observed_model_dtype(json.dumps(archive))
        inflated = copy.deepcopy(archive)
        for cell in inflated["cell_observations"]:
            cell["runtime_memory"]["kv_cache_bytes"] *= 100
        with pytest.raises(ValueError, match="kv_cache_bytes"):
            _runtime.observed_model_dtype(json.dumps(inflated))
        if form == "source_references":
            selected = resolved.profile_deployment().resources.runtime_memory.model_dump(exclude={"provenance"})
            for field in ("kv_cache_bytes", "hash_block_size_tokens"):
                if not selected.get(field):
                    continue
                omitted = copy.deepcopy(archive)
                for cell in omitted["cell_observations"]:
                    cell["runtime_memory"].pop(field, None)
                evidence = (json.dumps(omitted), None, "auto")
                _runtime.GroupedPdObservation("prefill", evidence, memory=json.dumps(selected))
                with pytest.raises(ValueError, match=field):
                    _runtime.GroupedPdObservation(
                        "prefill", evidence, memory=json.dumps({**selected, field: selected[field] * 2})
                    )
        unreadable = copy.deepcopy(archive)
        for key in ("runtime_probe", "runtime_compatibility"):
            del unreadable[key]
        unreadable["cell_observations"][0]["runtime_memory"]["provenance"] = "{"
        saved_request = resolved.model_copy(deep=True)
        saved_request.profile_deployment().resources.runtime_memory.provenance = json.dumps(unreadable)
        with pytest.raises(ValueError, match="unreadable finalized runtime cell"):
            verify_runtime_profile(saved_request)
        for field, value in (
            ("observations_index", archive["runtime_probe"]["observations_index"]),
            ("observations_sha256", "5" * 64),
        ):
            edited = copy.deepcopy(archive)
            edited["runtime_compatibility"][field] = value
            with pytest.raises(ValueError, match="worker roster"):
                _runtime.observed_model_dtype(json.dumps(edited))
    legacy = resolved.model_dump(mode="json")
    legacy["fpm_profile"]["deployments"][0]["resources"] = _merge_resources(observations, legacy_manifest)
    review = tmp_path / "resolved-checkpoint.json"
    state, _ = save_checkpoint(
        review,
        patch={
            "configurations": {
                "legacy": {"draft_request": legacy},
                "references": {"draft_request": resolved.model_dump(mode="json")},
            }
        },
        expected_revision=None,
        accept=["legacy", "references"],
    )
    assert all(config["profile_accepted"] for config in report(state, review)["configurations"].values())
    assert SupportRequest.model_validate(state.configurations["legacy"].draft_request).model_dump(mode="json") == legacy
    changed = resolved.model_dump(mode="json")
    resources = changed["fpm_profile"]["deployments"][0]["resources"]
    forged = copy.deepcopy(manifest)
    forged["source_artifacts"][0]["sha256"] = "0" * 64
    resources["runtime_memory"]["provenance"] = json.dumps(forged, sort_keys=True, separators=(",", ":"))
    with pytest.raises(ValueError, match="resources differ"):
        verify_runtime_profile(SupportRequest.model_validate(changed))
    for value in (None, "future-format", {}):
        forged["observation_provenance"] = value
        resources["runtime_memory"]["provenance"] = json.dumps(forged)
        with pytest.raises(ValueError, match="unsupported finalized observation provenance format"):
            verify_runtime_profile(SupportRequest.model_validate(changed))
    # The compact representation must still bind every immutable raw record.
    source = next(path for path in before if path.name == "worker-0-0.json")
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="changed|hash|incomplete"):
        verify_runtime_profile(resolved)
    assert all(not config["profile_accepted"] for config in report(state, review)["configurations"].values())


def test_formal_capacity_drop_and_geometry_change_are_rejected(tmp_path, capsys):
    from aisim.support.runtime import verify_collection_runtime

    _, index, request, _ = _imported(tmp_path, capsys)
    result = verify_collection_runtime(request, index)
    assert result["compatibility"]["status"] == "compatible"
    document = json.loads(index.read_text())
    for phase in document["configurations"]["tp2"]["attempts"][0]["phases"].values():
        for ref in phase["artifacts"]:
            path = index.parent / ref["path"]
            record = json.loads(path.read_text())
            if record["kind"] == "scheduler":
                record["cache"]["initial_free_blocks"] -= 1
                record["cache"]["reserved_blocks"] += 1
                record["cache"]["permanent_reserved_block_ids"].append(2)
            _write(path, record)
            ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    with pytest.raises(ValueError, match="smaller than the accepted bound"):
        verify_collection_runtime(request, index)
    for phase in document["configurations"]["tp2"]["attempts"][0]["phases"].values():
        for ref in phase["artifacts"]:
            path = index.parent / ref["path"]
            record = json.loads(path.read_text())
            cache = record["cache"]
            if record["kind"] == "scheduler":
                cache["initial_free_blocks"] += 1
                cache["reserved_blocks"] -= 1
                cache["permanent_reserved_block_ids"].remove(2)
            else:
                cache["layer_tensors"]["changed_layer"] = cache["layer_tensors"].pop("layer0")
                for allocation in cache["tensor_allocations"]:
                    allocation["shared_by"] = [
                        "changed_layer" if name == "layer0" else name for name in allocation["shared_by"]
                    ]
            for group in cache["groups"]:
                group["layer_names"] = ["changed_layer" if name == "layer0" else name for name in group["layer_names"]]
                if "layer_classes" in group and "layer0" in group["layer_classes"]:
                    group["layer_classes"]["changed_layer"] = group["layer_classes"].pop("layer0")
            _write(path, record)
            ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    with pytest.raises(ValueError, match="geometry differs"):
        verify_collection_runtime(request, index)


def test_malformed_configuration_does_not_discard_an_independent_valid_draft(tmp_path, capsys):
    checkpoint, index, _ = _campaign(tmp_path)
    document = json.loads(index.read_text())
    document["configurations"]["incomplete"] = {"attempts": "malformed"}
    _write(index, document)
    assert _import(checkpoint, index, tmp_path / "drafts") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["configurations"]["tp2"]["status"] == "complete"
    assert "list of objects" in str(result["configurations"]["incomplete"]["diagnostics"])


def test_import_optimistic_lock_keeps_concurrent_checkpoint_update(tmp_path, capsys, monkeypatch):
    import aisim.support.runtime as runtime

    checkpoint, index, _ = _campaign(tmp_path)
    actual_draft = runtime._draft

    def concurrent_edit(*args, **kwargs):
        result = actual_draft(*args, **kwargs)
        state = _load(checkpoint)
        save_checkpoint(
            checkpoint, patch={"research": {"concurrent": "preserved"}}, expected_revision=state.revision, accept=[]
        )
        return result

    monkeypatch.setattr(runtime, "_draft", concurrent_edit)
    with pytest.raises(SystemExit, match="2"):
        _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"])
    assert "checkpoint revision" in capsys.readouterr().err
    assert _load(checkpoint).research["concurrent"] == "preserved"
    assert not _load(checkpoint).configurations["tp2"].draft_request.get("fpm_profile")


def test_collection_inputs_without_probe_do_not_reverify_finalized_quality(monkeypatch):
    from aisim.support import runtime

    monkeypatch.setattr(runtime, "runtime_probe_manifest", lambda request: None)
    monkeypatch.setattr(runtime, "verify_runtime_profile", lambda request: pytest.fail("unnecessary full verification"))
    assert runtime.runtime_collection_inputs(None, None) == ([], None)


@pytest.mark.parametrize("change", [None, "image", "model_digest"])
def test_deepseek_v41_completed_probe_resumes_with_resolved_eager_policy(tmp_path, monkeypatch, change):
    from collector.fpm_forward import runner

    from aisim.support import runtime, versioning
    from aisim_core.sdk.utils import _get_model_config_path

    from .collector.test_fpm_runtime_probe import _SyntheticExecutor

    checkpoint, index, launch = _campaign(tmp_path)
    model = Path(launch["model_config"]["path"])
    config = json.loads((Path(_get_model_config_path()) / "deepseek-ai--DeepSeek-V4.1-Flash_config.json").read_text())
    _write(model, config)
    _write(Path(launch["identity"]["model"]) / "config.json", config)
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={
            "configurations": {
                "tp2": {
                    "draft_request": {"identity": {"model_kind": "moe"}, "search": {"moe_tensor_parallel": 2}},
                    "inputs": {
                        "precision": {
                            "gemm_quant_mode": "fp8_block",
                            "moe_quant_mode": "w4a8_mxfp4_mxfp8",
                            "kv_cache_dtype": "fp8",
                            "fmha_quant_mode": "fp8",
                        }
                    },
                }
            }
        },
        expected_revision=state.revision,
        accept=[],
    )
    original_draft = _load(checkpoint).configurations["tp2"].draft_request
    assert original_draft["collection"]["prefill_cudagraph_policy"] == "runtime"
    assert "enforce_eager" not in original_draft["collection"]
    executions = []
    monkeypatch.setattr(runner, "_cell_runner", lambda p, c, _m, d: _SyntheticExecutor(p, c, d, executions))
    monkeypatch.setattr(
        versioning,
        "detect_runtime_versions",
        lambda _, **__: {"backend_version": launch["identity"]["framework_version"]},
    )
    output = tmp_path / "deepseek-probe"
    command = [
        "onboard",
        "probe-runtime",
        "--checkpoint",
        str(checkpoint),
        "--configuration",
        "tp2",
        "--output-dir",
        str(output),
        "--instrumentation",
        str(index.parent / "manifest.yaml"),
        "--execute",
    ]
    assert cli.main(command) == 0
    observations = output / "observations.json"
    original = observations.read_bytes()
    recorded = json.loads(original)["configurations"]["tp2"]
    assert recorded["launch"]["collection"]["enforce_eager"] is True
    assert len(recorded["attempts"]) == 1
    assert executions == [("tp2", "prefill"), ("tp2", "decode")]
    if change == "image":
        command.extend(["--image", "fixture:changed-image"])
    elif change == "model_digest":
        _write(model, {**config, "revision_marker": "changed"})
    monkeypatch.setattr(
        versioning, "detect_runtime_versions", lambda _, **__: pytest.fail("resume must not detect again")
    )
    monkeypatch.setattr(runner, "_cell_runner", lambda *_: pytest.fail("resume must not launch a worker"))
    assert cli.main([*command, "--resume"]) == int(change is not None)
    state = _load(checkpoint).configurations["tp2"]
    result = state.history[-1]["result"]
    if change is None:
        assert result["resumed"] is True
        assert result["attempt_id"] == recorded["active_attempt_id"]
        # Import and checkpoint verification use these same reviewed launch facts.
        _, reviewed, _ = runtime.checkpoint_launch(_load(checkpoint), "tp2", checkpoint)
        assert reviewed == recorded["launch"]
    else:
        assert result["diagnostics"] == ["launch settings changed; use a fresh probe output directory"]
    assert state.draft_request == original_draft
    assert observations.read_bytes() == original


@pytest.mark.parametrize("changed_context", [False, True])
def test_completed_probe_resume_needs_no_delivery_credential_or_detection(tmp_path, monkeypatch, changed_context):
    from collector.fpm_forward import runner

    from aisim.support import versioning

    from .collector.test_fpm_runtime_probe import _SyntheticExecutor

    checkpoint, index, launch = _campaign(tmp_path)
    state = _load(checkpoint)
    monkeypatch.setenv("HF_TOKEN", "synthetic-private-resume-value")
    save_checkpoint(
        checkpoint,
        patch={
            "inputs": {
                "collection_deployment": {
                    "extra_env": [{"name": "HF_TOKEN", "value": "synthetic-private-resume-value"}]
                }
            }
        },
        expected_revision=state.revision,
        accept=[],
    )
    monkeypatch.setattr(
        versioning,
        "detect_runtime_versions",
        lambda *_, **__: {"backend_version": launch["identity"]["framework_version"]},
    )
    executions = []
    monkeypatch.setattr(runner, "_cell_runner", lambda p, c, _m, d: _SyntheticExecutor(p, c, d, executions))
    command = [
        "onboard",
        "probe-runtime",
        "--checkpoint",
        str(checkpoint),
        "--configuration",
        "tp2",
        "--output-dir",
        str(tmp_path / "fresh-probe"),
        "--instrumentation",
        str(index.parent / "manifest.yaml"),
        "--execute",
    ]
    assert cli.main(command) == 0
    assert len(executions) == 2
    output = tmp_path / "fresh-probe"
    observations = output / "observations.json"
    original = observations.read_bytes()
    # A preview freezes only its selected configurations. The recorded attempt
    # remains the authority for resuming the original configuration.
    preview = [value if value != "tp2" else "incomplete" for value in command[:-1]]
    assert cli.main(preview) == 0
    assert set(json.loads((output / "probe-plan.json").read_text())["configurations"]) == {"incomplete"}
    assert observations.read_bytes() == original
    if changed_context:
        saved = json.loads(original)
        saved["configurations"]["tp2"]["launch"]["identity"]["framework_version"] = "changed"
        _write(observations, saved)
        original = observations.read_bytes()
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: pytest.fail("resume must reuse first"))
    assert cli.main([*command, "--resume"]) == int(changed_context)
    result = _load(checkpoint).configurations["tp2"].history[-1]["result"]
    if changed_context:
        assert "saved probe launch differs from its archived phase context" in result["diagnostics"]
    else:
        assert result["resumed"] is True
    assert len(executions) == 2
    assert observations.read_bytes() == original


@pytest.mark.parametrize("label", [None, "custom-vllm"])
@pytest.mark.parametrize("resume", [False, True])
def test_pending_probe_preview_then_execute_reuses_output_directory(tmp_path, monkeypatch, label, resume):
    from collector.fpm_forward import runner

    from aisim.support import versioning

    from .collector.test_fpm_runtime_probe import _SyntheticExecutor

    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    draft = copy.deepcopy(state.configurations["tp2"].draft_request)
    draft["identity"]["framework_version"] = label
    token = 'synthetic-private-"detection"-$746'
    environment = [{"name": "HF_TOKEN", "value": token}, {"name": "HF_HOME", "value": "/runtime/hf-cache"}]
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setenv("HF_HOME", "/runtime/hf-cache")
    save_checkpoint(
        checkpoint,
        patch={
            "inputs": {"collection_deployment": {"extra_env": environment}},
            "configurations": {"tp2": {"draft_request": draft}},
        },
        expected_revision=state.revision,
        accept=[],
    )
    output = tmp_path / "pending-probe"
    command = [
        "onboard",
        "probe-runtime",
        "--checkpoint",
        str(checkpoint),
        "--configuration",
        "tp2",
        "--output-dir",
        str(output),
    ]
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: pytest.fail("preview must not detect"))
    assert cli.main(command) == 1
    assert not output.exists()
    preview = _load(checkpoint).configurations["tp2"].history[-1]
    assert preview["result"]["status"] == "pending_runtime_version"
    assert "report" not in preview
    monkeypatch.delenv("HF_TOKEN")
    assert cli.main([*command, "--execute"]) == 1
    assert len(list(output.glob("onboarding-probe-*.json"))) == 1
    assert not (output / "probe-plan.json").exists()
    failed = _load(checkpoint).configurations["tp2"].history[-1]["result"]
    assert failed["status"] == "incomplete"
    assert "HF_TOKEN requires the original value" in str(failed["diagnostics"])
    monkeypatch.setenv("HF_TOKEN", token)

    def detect(deployment, **_):
        for entry in environment:
            assert entry in deployment.extra_env
        return {"backend_version": "0.27.0"}

    monkeypatch.setattr(versioning, "detect_runtime_versions", detect)
    executions = []
    monkeypatch.setattr(runner, "_cell_runner", lambda p, c, _m, d: _SyntheticExecutor(p, c, d, executions))

    pending_checkpoint = checkpoint.read_bytes()
    assert cli.main([*command, "--execute", *(["--resume"] if resume else [])]) == 0
    assert executions == [("tp2", "prefill"), ("tp2", "decode")]
    assert (output / "probe-plan.json").exists()
    observed = json.loads((output / "observations.json").read_text())["configurations"]["tp2"]
    assert observed["launch"]["identity"]["framework_version"] == (label or "0.27.0")
    # Another configuration's preview can replace the plan before the host
    # resumes from a checkpoint that never saved the detected version.
    preview = [value if value != "tp2" else "incomplete" for value in command]
    assert cli.main([*preview, "--instrumentation", str(index.parent / "manifest.yaml")]) == 0
    assert set(json.loads((output / "probe-plan.json").read_text())["configurations"]) == {"incomplete"}
    checkpoint.write_bytes(pending_checkpoint)
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(
        versioning, "detect_runtime_versions", lambda *_, **__: pytest.fail("completed probe must be reused")
    )
    assert cli.main([*command, "--execute", "--resume"]) == 0
    assert len(executions) == 2
    for path in output.rglob("*"):
        if path.is_file():
            assert token.encode() not in path.read_bytes(), path
            assert json.dumps(token)[1:-1].encode() not in path.read_bytes(), path


@pytest.mark.parametrize("value", [None, "changed"])
def test_pending_probe_version_detection_reports_unresolved_environment(tmp_path, monkeypatch, capsys, value):
    from aisim.support import versioning

    checkpoint, _, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    draft = copy.deepcopy(state.configurations["tp2"].draft_request)
    draft["identity"]["framework_version"] = None
    save_checkpoint(
        checkpoint,
        patch={
            "inputs": {
                "collection_deployment": {
                    "extra_env": [
                        {
                            "name": "HF_TOKEN",
                            "value_from_env": "HF_TOKEN",
                            "value_sha256": hashlib.sha256(b"original").hexdigest(),
                        }
                    ]
                }
            },
            "configurations": {"tp2": {"draft_request": draft}},
        },
        expected_revision=state.revision,
        accept=[],
    )
    if value is None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("HF_TOKEN", value)
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: pytest.fail("unresolved environment"))
    output = tmp_path / "unresolved"
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--output-dir",
                str(output),
                "--execute",
            ]
        )
        == 1
    )
    result = json.loads(capsys.readouterr().out)
    assert "archived environment HF_TOKEN requires the original value" in str(result)
    assert not (output / "probe-plan.json").exists()


def test_probe_execute_names_the_missing_observer_for_a_detected_patch_release(tmp_path, monkeypatch, capsys):
    from collector.fpm_forward import runner

    from aisim.support import versioning

    checkpoint, _, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    draft = copy.deepcopy(state.configurations["tp2"].draft_request)
    draft["identity"]["framework_version"] = "0.33.1"
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": draft}}},
        expected_revision=state.revision,
        accept=[],
    )
    monkeypatch.setattr(runner, "_cell_runner", lambda *_: pytest.fail("a refused probe must not launch workers"))
    output = tmp_path / "patch-release-probe"
    command = [
        "onboard",
        "probe-runtime",
        "--checkpoint",
        str(checkpoint),
        "--configuration",
        "tp2",
        "--output-dir",
        str(output),
    ]

    # The detected version equals the requested one, so the launch identity holds no runtime version.
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: {"backend_version": "0.33.1"})
    with pytest.raises(SystemExit, match="2"):
        cli.main([*command, "--execute"])
    error = capsys.readouterr().err
    assert "no bundled runtime observer for vLLM 0.33.1; provide campaign-local --instrumentation" in error
    assert "requires target-container version detection" not in error

    # A detected version that differs from the requested one is named the same way.
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: {"backend_version": "0.33.2"})
    with pytest.raises(SystemExit, match="2"):
        cli.main([*command, "--execute"])
    error = capsys.readouterr().err
    assert "no bundled runtime observer for vLLM 0.33.2; provide campaign-local --instrumentation" in error
    assert "requires target-container version detection" not in error

    # Without --execute nothing is detected, and the preview stays pending.
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: pytest.fail("preview must not detect"))
    assert cli.main(command) == 1
    preview = _load(checkpoint).configurations["tp2"].history[-1]
    assert preview["result"]["status"] == "pending_runtime_version"


def _local_observer(source, target, version):
    """A campaign-local copy of the fixture's observer bundle, labeled with ``version``."""
    shutil.copytree(source, target)
    manifest = json.loads((target / "manifest.yaml").read_text())
    manifest["runtime"]["version"] = version
    (target / "manifest.yaml").write_text(json.dumps(manifest))
    return target / "manifest.yaml"


def _probe_with_local_observer(tmp_path, monkeypatch, *, requested, detected):
    from collector.fpm_forward import runner

    from aisim.support import versioning

    from .collector.test_fpm_runtime_probe import _SyntheticExecutor

    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    draft = copy.deepcopy(state.configurations["tp2"].draft_request)
    draft["identity"]["framework_version"] = requested
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": draft}}},
        expected_revision=state.revision,
        accept=[],
    )
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: {"backend_version": detected})
    executions = []
    monkeypatch.setattr(runner, "_cell_runner", lambda p, c, _m, d: _SyntheticExecutor(p, c, d, executions))

    def probe(version, output):
        manifest = _local_observer(index.parent, tmp_path / f"observer-{output}", version)
        status = cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--output-dir",
                str(tmp_path / output),
                "--execute",
                "--instrumentation",
                str(manifest),
            ]
        )
        return status, _load(checkpoint).configurations["tp2"].history[-1]["result"]

    return probe, executions


@pytest.mark.parametrize("bundle_version", ["0.33.0", "0.33.2", "0.33.1+cu130", "v0.33.1"])
def test_probe_execute_refuses_a_local_observer_of_another_version_than_the_detected_one(
    tmp_path, monkeypatch, bundle_version
):
    # The detected version equals the requested one, so the launch identity holds no runtime version.
    probe, executions = _probe_with_local_observer(tmp_path, monkeypatch, requested="0.33.1", detected="0.33.1")

    status, result = probe(bundle_version, "other-version")
    assert status == 1
    assert result["status"] == "failed"
    assert result["diagnostics"] == [
        f"instrumentation runtime version {bundle_version} differs from vLLM 0.33.1 detected in the target container; "
        "provide campaign-local --instrumentation for vLLM 0.33.1"
    ]
    assert executions == []

    # The remedy: a campaign-local observer of the detected version runs both phases.
    status, result = probe("0.33.1", "detected-version")
    assert status == 0
    assert result["status"] == "completed"
    assert executions == [("tp2", "prefill"), ("tp2", "decode")]


def test_probe_execute_compares_the_local_observer_with_the_detected_version_of_each_configuration(
    tmp_path, monkeypatch
):
    # One command probes two configurations with one campaign-local observer of vLLM 0.33.1. The image of tp2 reports
    # 0.33.1 and the image of incomplete reports 0.33.0, so only incomplete is refused, before any of its phases runs.
    from collector.fpm_forward import runner

    from aisim.support import versioning

    from .collector.test_fpm_runtime_probe import _SyntheticExecutor

    checkpoint, index, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    patch, images = {}, {}
    for position, (name, version) in enumerate((("tp2", "0.33.1"), ("incomplete", "0.33.0"))):
        draft = copy.deepcopy(state.configurations[name].draft_request)
        draft["identity"]["framework_version"] = version
        deployment = dict(state.configurations[name].inputs["collection_deployment"])
        deployment["image"] = f"example/runtime-{position}@sha256:" + "c" * 64
        images[deployment["image"]] = version
        patch[name] = {"draft_request": draft, "inputs": {"collection_deployment": deployment}}
    save_checkpoint(checkpoint, patch={"configurations": patch}, expected_revision=state.revision, accept=[])
    monkeypatch.setattr(
        versioning, "detect_runtime_versions", lambda deployment, **__: {"backend_version": images[deployment.image]}
    )
    executions = []
    monkeypatch.setattr(runner, "_cell_runner", lambda p, c, _m, d: _SyntheticExecutor(p, c, d, executions))
    manifest = _local_observer(index.parent, tmp_path / "observer", "0.33.1")
    command = ["onboard", "probe-runtime", "--checkpoint", str(checkpoint), "--output-dir", str(tmp_path / "out")]
    command += ["--configuration", "tp2", "--configuration", "incomplete", "--execute", "--instrumentation"]
    assert cli.main([*command, str(manifest)]) == 1
    configurations = _load(checkpoint).configurations
    assert configurations["tp2"].history[-1]["result"]["status"] == "completed"
    result = configurations["incomplete"].history[-1]["result"]
    assert result["status"] == "failed"
    assert result["diagnostics"] == [
        "instrumentation runtime version 0.33.1 differs from vLLM 0.33.0 detected in the target container; "
        "provide campaign-local --instrumentation for vLLM 0.33.0"
    ]
    assert executions == [("tp2", "prefill"), ("tp2", "decode")]


def test_probe_execute_keeps_the_pin_text_when_the_launch_holds_the_detected_version(tmp_path, monkeypatch):
    # The detected version differs from the requested one, so the launch identity holds it as its runtime version.
    probe, executions = _probe_with_local_observer(tmp_path, monkeypatch, requested="0.33.1", detected="0.33.2")

    status, result = probe("0.33.1", "requested-version")
    assert status == 1
    assert result["diagnostics"] == ["instrumentation runtime version does not match the requested pin"]
    assert executions == []

    status, result = probe("0.33.2", "detected-version")
    assert status == 0
    assert executions == [("tp2", "prefill"), ("tp2", "decode")]


def test_mixed_known_and_pending_probe_preview_records_every_configuration(tmp_path, monkeypatch):
    from collector.fpm_forward import runner

    from aisim.support import versioning

    checkpoint, _, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    patches = {}
    for name, label in (("tp2", "0.27.0"), ("incomplete", None)):
        draft = copy.deepcopy(state.configurations[name].draft_request)
        draft["identity"]["framework_version"] = label
        patches[name] = {"draft_request": draft}
    save_checkpoint(checkpoint, patch={"configurations": patches}, expected_revision=state.revision, accept=[])
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: pytest.fail("preview must not detect"))
    monkeypatch.setattr(runner, "_cell_runner", lambda *_: pytest.fail("preview must not launch workers"))
    output = tmp_path / "mixed-probe"

    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--configuration",
                "incomplete",
                "--output-dir",
                str(output),
            ]
        )
        == 1
    )
    state = _load(checkpoint)
    assert state.configurations["tp2"].history[-1]["result"]["status"] == "deferred"
    assert state.configurations["incomplete"].history[-1]["result"]["status"] == "pending_runtime_version"
    assert not output.exists()


def _save_as(monkeypatch, edit):
    """Make the head's import save its cache groups after ``edit``, for a session that an earlier tree imported."""
    from collector.fpm_forward import runtime_memory

    normalized = runtime_memory._normalized_groups

    def saved(*args, **kwargs):
        groups = normalized(*args, **kwargs)
        for group in groups:
            edit(group)
        return groups

    monkeypatch.setattr(runtime_memory, "_normalized_groups", saved)


def _save_without_evidence_version(monkeypatch):
    """Make the head's import leave out the vLLM version of the evidence, for a session imported before that field."""
    from collector.fpm_forward import runtime_observations

    configuration = runtime_observations._configuration

    def saved(*args, **kwargs):
        result = configuration(*args, **kwargs)
        result["resources"]["runtime_memory"].pop("runtime_framework_version", None)
        return result

    monkeypatch.setattr(runtime_observations, "_configuration", saved)


def _save_without_transfer_bytes(monkeypatch):
    """Make the head's import leave out the transfer bytes, for a session imported before the import wrote them."""
    from collector.fpm_forward import runtime_observations

    configuration = runtime_observations._configuration

    def saved(*args, **kwargs):
        result = configuration(*args, **kwargs)
        for group in result["resources"]["cache_groups"]:
            group.pop("transfer_bytes_per_block", None)
        return result

    monkeypatch.setattr(runtime_observations, "_configuration", saved)


def _saved_memory_keys(request):
    from aisim.support.runtime import runtime_probe_manifest

    saved = runtime_probe_manifest(request)["observed_resources"]["runtime_memory"]
    profile = request.profile_deployment().resources.model_dump(mode="json")["runtime_memory"]
    return set(saved) | set(profile)


def _without_marks(group):
    # The tree of dbee3c4b7 saved the groups of a vLLM 0.33.0 import without these two fields.
    group.pop("prefix_cacheable", None)
    group.pop("transfer_bytes_per_block", None)


def _saved_group_keys(request):
    from aisim.support.runtime import runtime_probe_manifest

    saved = runtime_probe_manifest(request)["observed_resources"]["cache_groups"]
    profile = request.profile_deployment().resources.model_dump(mode="json")["cache_groups"]
    return {key for group in [*saved, *profile] for key in group}


def test_a_saved_draft_without_the_group_marks_verifies(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import verify_runtime_profile

    _save_as(monkeypatch, _without_marks)
    _save_without_evidence_version(monkeypatch)
    checkpoint, _, request, _ = _imported(tmp_path, capsys, layout="mamba_hybrid")
    monkeypatch.undo()
    assert not {"prefix_cacheable", "transfer_bytes_per_block"} & _saved_group_keys(request)
    assert "runtime_framework_version" not in _saved_memory_keys(request)
    assert verify_runtime_profile(request) is not None
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]


def test_a_saved_draft_without_the_transfer_bytes_verifies_and_a_new_import_states_them(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import verify_runtime_profile

    _save_without_transfer_bytes(monkeypatch)
    checkpoint, index, request, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
    monkeypatch.undo()
    assert "transfer_bytes_per_block" not in _saved_group_keys(request)
    assert verify_runtime_profile(request) is not None
    state = _load(checkpoint)
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    # A new import of the same observations states the transfer bytes. The saved draft still verifies beside it.
    assert _import(checkpoint, index, tmp_path / "upgraded-drafts", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    upgraded = SupportRequest.from_yaml(result["request"])
    groups = upgraded.profile_deployment().resources.cache_groups
    assert [group.transfer_bytes_per_block for group in groups] == [9_768_960] * 4 + [21_978_496, 92_288]
    assert verify_runtime_profile(upgraded) is not None
    assert verify_runtime_profile(request) is not None


def _finalized(tmp_path, capsys, request, root):
    target = tmp_path / "finalized"
    from aisim.support.finalization import finalize

    finalize(request, root, target)
    return SupportRequest.from_yaml(target / "request.yaml")


@pytest.mark.parametrize("historical", [False, True])
def test_verified_v2_probe_keeps_measured_widths_and_reads_the_previous_projection(
    tmp_path, capsys, monkeypatch, historical
):
    from aisim.support import runtime

    original = runtime._worker_observations
    with monkeypatch.context() as writer:
        if historical:
            writer.setattr(
                runtime,
                "_worker_observations",
                lambda *args, **kwargs: original(*args, **{**kwargs, "include_transfer_widths": False}),
            )
        _, _, request, _ = _imported(tmp_path, capsys, layout="glm_tp4", tp=4)
    verified = runtime.verify_runtime_profile(request)
    manifest = runtime.runtime_probe_manifest(request)
    snapshot = manifest["nixl_observation"]
    workers = snapshot["worker_observations"]
    assert workers and any("transfer_widths" in row for row in workers) == (not historical)
    if not historical:
        measured = next(row["transfer_widths"]["measured"] for row in workers if "transfer_widths" in row)
        measured[0] += 1
        snapshot["worker_observations_sha256"] = runtime._worker_observation_digest(
            snapshot, verified["provenance"], manifest, draft=True
        )
        request.profile_deployment().resources.runtime_memory.provenance = json.dumps(manifest)
        with pytest.raises(ValueError, match="saved NIXL settings differ"):
            runtime.verify_runtime_profile(request)


def test_v2_glm_receipts_before_group_layers_preserve_measured_widths(tmp_path, capsys, monkeypatch):
    from aisim.support import runtime
    from aisim.support.finalization import _finalized_resources

    project = runtime._worker_observations

    def prior_writer(*args, **kwargs):
        workers = project(*args, **kwargs)
        for worker in workers:
            worker.pop("group_layers", None)
        return workers

    with monkeypatch.context() as writer:
        writer.setattr(runtime, "_worker_observations", prior_writer)
        checkpoint, _, draft, _ = _imported(tmp_path, capsys, tp=4, layout="glm_tp4")
        observations = [runtime.verify_runtime_profile(draft)["resources"]]
        manifest = {"observation_provenance": "source_references_v2"}
        archived, _ = _finalized_resources(draft, observations, manifest, source_references=True)

    snapshots = [runtime.runtime_probe_manifest(draft)["nixl_observation"]]
    snapshots.extend(json.loads(cell["runtime_memory"]["provenance"]) for cell in manifest["cell_observations"])
    for snapshot in snapshots:
        workers = snapshot["worker_observations"]
        assert any("transfer_widths" in worker for worker in workers)
        assert all("group_layers" not in worker for worker in workers)

    assert runtime.verify_runtime_profile(draft)["status"] == "complete"
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert cli.main(["onboard", "resume", "--checkpoint", str(checkpoint)]) == 0
    final = draft.model_copy(deep=True)
    deployment = final.profile_deployment()
    deployment.resources = type(deployment.resources).model_validate(archived)
    assert runtime._matches_finalized_resources(final, draft, observations, {}, manifest)


@pytest.mark.parametrize("omit", [None, "include_mla_region_sizes", "include_page_or_query_geometry"])
def test_draft_preserves_prior_mla_gpu_page_projection(tmp_path, capsys, monkeypatch, omit):
    from aisim.support import runtime

    with monkeypatch.context() as writer:
        if omit:
            project = runtime._worker_observations
            writer.setattr(runtime, "_worker_observations", lambda *a, **kw: project(*a, **{**kw, omit: False}))
        _, _, request, _ = _imported(tmp_path, capsys, layout="kernel_view")
    verified = runtime.verify_runtime_profile(request)
    assert verified["status"] == "complete"
    workers = runtime.runtime_probe_manifest(request)["nixl_observation"]["worker_observations"]
    assert any("gpu_mla_pages" in worker for worker in workers) == (omit != "include_page_or_query_geometry")
    assert any("block_tokens" in worker.get("gpu_mla_pages", {}) for worker in workers) == (omit is None)


@pytest.mark.parametrize("counted", [False, True])
def test_finalized_packed_mla_projection_reconstructs_the_recorded_group_count(tmp_path, capsys, counted):
    from aisim.support import runtime
    from aisim.support.finalization import _finalized_resources, _merge_resources

    _, _, request, _ = _imported(tmp_path, capsys, layout="kernel_view")
    cell = runtime.verify_runtime_profile(request)["resources"]
    evidence = json.loads(cell["runtime_memory"]["provenance"])
    # A detached serving archive can select a CUDA connector. Its indexer uses a
    # whole kernel block per row, which both generations of the compact writer recognize.
    for item in evidence["artifacts"]:
        row = item["evidence"]
        if row["kind"] == "worker":
            row["resolved_config"]["model_config"]["use_mla"] = True
            row["resolved_config"]["kv_transfer_config"] = {"kv_connector": "NixlConnector", "kv_buffer_device": "cuda"}
            cache = row["cache"]
            cache["kv_cache_layout"] = "BLHNC"
            cache["layer_tensors"]["indexer.0"][0].update(
                shape=[cache["num_blocks"], 16, 16],
                stride_bytes=[4096, 16, 1],
                kernel_block_size_tokens=64,
                kernel_block_stride=0,
            )
    cell["runtime_memory"]["provenance"] = json.dumps(evidence)
    manifest = {}
    archived = _merge_resources(
        [cell],
        manifest,
        source_references=True,
        include_page_or_query_geometry=False,
        include_packed_group_count=counted,
    )
    saved = json.loads(manifest["cell_observations"][0]["runtime_memory"]["provenance"])["worker_observations"]
    assert all("gpu_mla_pages" not in row for row in saved)
    assert {row["packed_mla_group_count"] for row in saved if "packed_mla_group_count" in row} == (
        {1} if counted else set()
    )
    assert any(row.get("packed_mla_members") for row in saved)
    restored, _ = _finalized_resources(request, [cell], {}, source_references=True, saved_manifest=manifest)
    assert restored == archived


def _use_scheduler_layout_campaign(monkeypatch):
    campaign = _campaign

    def scheduler_layout(*args, **kwargs):
        checkpoint, index, launch = campaign(*args, **kwargs)
        _mutate(
            index,
            lambda row: row["cache"].update(kv_cache_layout="HND") if row["kind"] == "scheduler" else None,
            derive=False,
        )
        return checkpoint, index, launch

    monkeypatch.setattr(sys.modules[__name__], "_campaign", scheduler_layout)


@pytest.mark.parametrize("previous_layouts", [False, True])
def test_v2_worker_projection_preserves_older_draft_and_finalized_receipts(
    tmp_path, capsys, monkeypatch, previous_layouts
):
    from aisim.support import runtime

    project = runtime._worker_observations
    with monkeypatch.context() as old:
        if previous_layouts:
            _use_scheduler_layout_campaign(old)
        old.setattr(
            runtime,
            "_worker_observations",
            lambda *a, **kw: project(
                *a, **{**kw, "old_projection": not previous_layouts, "previous_layouts": previous_layouts}
            ),
        )
        checkpoint, draft, _, root = _completed_runtime_collection(
            tmp_path, capsys, layout="attention" if previous_layouts else "mamba_hybrid"
        )
        final = _finalized(tmp_path, capsys, draft, root)
    verified = runtime.verify_runtime_profile(draft)
    assert verified["status"] == "complete"
    assert cli.main(["onboard", "resume", "--checkpoint", str(checkpoint)]) == 0
    assert runtime.verify_runtime_profile(final) is None
    manifest = runtime.runtime_probe_manifest(draft)
    snapshot = manifest["nixl_observation"]
    rows = snapshot["worker_observations"]
    if previous_layouts:
        assert all(row["gpu_cache_layout"] == "LBHNC" and row["kv_cache_layout"] is None for row in rows)
        rows[0]["kv_cache_layout"] = "LBNHC"
    else:
        assert all("recorded_backend_sets" not in row and "runtime_version" not in row for row in rows)
        rows[0]["backends"] = ["altered"]
    for rehash in (False, True):
        if rehash:
            snapshot["worker_observations_sha256"] = runtime._worker_observation_digest(
                snapshot, verified["provenance"], manifest, draft=True
            )
        draft.profile_deployment().resources.runtime_memory.provenance = json.dumps(manifest)
        with pytest.raises(ValueError, match="saved NIXL settings differ"):
            runtime.verify_runtime_profile(draft)


@pytest.mark.parametrize("registration", [None, ["LBHNC", "LBNHC", "LHBNC"]])
def test_prior_compact_pull_uses_the_registration_layout_supported_by_the_worker(registration):
    from aisim import _runtime

    def observation(phase, gpu, *, host=False, permute=False, registered=registration, tp_rank=None):
        row = {
            "tp_rank": tp_rank,
            "phase": phase,
            "backends": [],
            "gpu_cache_layout": gpu,
            "kv_cache_layout": registered,
            "host_buffer": host,
            "permit_permute": permute,
            "use_mla": False,
            "requires_hma": False,
            "runtime_version": "0.33.0",
            "transfer_mode": "pull",
        }
        return _runtime.GroupedPdObservation(
            phase, (json.dumps({"worker_observations": [row]}), None, "auto"), tp_size=2
        )

    sender = observation("prefill", "LBHNC")
    assert "kv_cache_layout" in sender.requirement(observation("decode", "LBNHC"))
    assert sender.requirement(observation("decode", "LBHNC")) is None
    assert sender.requirement(observation("decode", "LBNHC", host=True, permute=True)) is None
    assert sender.requirement(observation("decode", "LBNHC", host=None, permute=True)) is None
    assert sender.requirement(observation("decode", None)) is None
    assert sender.requirement(observation("decode", "LBNHC", host=True, permute=True, registered="LBHNC")) is None
    assert sender.requirement(observation("decode", "LBNHC", host=None, permute=True, registered="LBNHC")) is None

    def host_receiver(tp_rank=None):
        return observation("decode", "LBNHC", host=None, permute=True, registered="LBHNC", tp_rank=tp_rank)

    # A different TP rank can supply the receiver's host-permuted registration.
    assert observation("prefill", "LBNHC").requirement(host_receiver()) is None
    nhd_sender = observation("prefill", "LBNHC", tp_rank=0)
    assert nhd_sender.requirement(host_receiver(1)) is None
    assert "kv_cache_layout" in nhd_sender.requirement(host_receiver(0))
    with pytest.raises(ValueError, match="kv_cache_layout"):
        observation("decode", "LBNHC", registered="LBHNC")


def test_identified_detached_workers_retain_their_installed_version():
    from aisim import _runtime

    worker = {
        "kind": "worker",
        "phase": "prefill",
        "dp_rank": 0,
        "configuration": "tp2",
        "attempt_id": "run",
        "bundle_sha256": "b" * 64,
        "runtime": {"name": "vllm", "version": "0.33.1"},
    }
    sibling = {**worker, "tp_rank": 1}

    def project(*rows):
        return json.loads(_runtime.nixl_worker_observations(json.dumps(rows)))

    with pytest.raises(ValueError, match="vllm_version conflicts"):
        project(worker, {**sibling, "runtime": {"name": "vllm", "version": "0.33.0"}})
    rows = project(worker, {**sibling, "runtime": {"name": "vllm"}})
    assert [r["runtime_version"] for r in rows] == ["0.33.1", "0.33.1"]
    evidence = (json.dumps({"worker_observations": rows}), None, "auto")
    with pytest.raises(ValueError, match="observed vllm_version"):
        _runtime.GroupedPdObservation("prefill", evidence, ("bf16", "0.33.0", None, 2), 2)
    for r in (worker, sibling):
        del r["attempt_id"]
    assert [r["runtime_version"] for r in project(worker, sibling)] == ["0.33.1", "0.33.1"]
    sibling["runtime"] = {"name": "vllm"}
    reported, unreported = project(worker, sibling)
    assert reported["runtime_version"] == "0.33.1"
    assert "runtime_version" not in unreported


def test_a_finalized_profile_without_the_group_marks_verifies(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import verify_runtime_profile

    _save_as(monkeypatch, _without_marks)
    _save_without_evidence_version(monkeypatch)
    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    final = _finalized(tmp_path, capsys, request, root)
    monkeypatch.undo()
    assert verify_runtime_profile(final) is None


def test_an_old_collection_finalizes_without_the_group_marks(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import verify_runtime_profile

    # The draft was imported, accepted and collected by the tree of dbee3c4b7; this tree finalizes it.
    _save_as(monkeypatch, _without_marks)
    _save_without_evidence_version(monkeypatch)
    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    monkeypatch.undo()
    final = _finalized(tmp_path, capsys, request, root)
    groups = final.profile_deployment().resources.model_dump(mode="json")["cache_groups"]
    assert not {"prefix_cacheable", "transfer_bytes_per_block"} & {key for group in groups for key in group}
    assert final.profile_deployment().resources.runtime_memory.runtime_framework_version is None
    assert verify_runtime_profile(final) is None


def test_an_old_collection_finalizes_without_the_transfer_bytes(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import verify_runtime_profile

    # The session imported, accepted and collected before the import wrote transfer bytes. This tree finalizes it,
    # and its import now writes them for these records.
    _save_without_transfer_bytes(monkeypatch)
    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    monkeypatch.undo()
    _write_transfer_bytes_for_every_cache_shape(monkeypatch)
    final = _finalized(tmp_path, capsys, request, root)
    groups = final.profile_deployment().resources.model_dump(mode="json")["cache_groups"]
    assert all("transfer_bytes_per_block" not in group for group in groups)
    assert verify_runtime_profile(final) is None


def test_the_draft_and_the_finalized_profile_keep_the_evidence_version(tmp_path, capsys):
    from aisim.support.runtime import verify_runtime_profile

    _, request, _, root = _completed_runtime_collection(tmp_path, capsys, layout="mamba_hybrid")
    assert request.profile_deployment().resources.runtime_memory.runtime_framework_version == "0.33.0"
    final = _finalized(tmp_path, capsys, request, root)
    assert final.profile_deployment().resources.runtime_memory.runtime_framework_version == "0.33.0"
    assert verify_runtime_profile(final) is None


@pytest.mark.parametrize("saved_version", [None, "0.32.0"], ids=["legacy", "mismatched_evidence"])
def test_reimport_of_the_same_observations_can_be_accepted_and_reverified(tmp_path, capsys, monkeypatch, saved_version):
    from collector.fpm_forward import runtime_observations

    from aisim.support.plan import request_id
    from aisim.support.runtime import verify_runtime_profile

    # Hybrid probe imports use vLLM 0.33.0. Before this change, their saved groups lacked the marks and their
    # runtime memory lacked the evidence version. Such drafts still verify; a stated, wrong version must not.
    _save_as(monkeypatch, _without_marks)
    configuration = runtime_observations._configuration

    def saved(*args, **kwargs):
        result = configuration(*args, **kwargs)
        memory = result["resources"]["runtime_memory"]
        if saved_version is None:
            memory.pop("runtime_framework_version", None)
        else:
            memory["runtime_framework_version"] = saved_version
        return result

    monkeypatch.setattr(runtime_observations, "_configuration", saved)
    checkpoint, index, request, _ = _imported(tmp_path, capsys, layout="mamba_hybrid")
    monkeypatch.undo()
    assert not {"prefix_cacheable", "transfer_bytes_per_block"} & _saved_group_keys(request)
    state = _load(checkpoint)
    if saved_version is None:
        assert "runtime_framework_version" not in _saved_memory_keys(request)
        assert verify_runtime_profile(request) is not None
        state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
        assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    else:
        with pytest.raises(ValueError, match="saved observed resources differ from immutable runtime evidence"):
            verify_runtime_profile(request)

    # Re-import the exact same evidence through the public CLI, then accept and verify its new draft.
    before = {path: path.read_bytes() for path in index.parent.rglob("*") if path.is_file()}
    assert _import(checkpoint, index, tmp_path / "upgraded-drafts", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    upgraded = SupportRequest.from_yaml(result["request"])
    assert result["status"] == "complete"
    assert request_id(upgraded) != request_id(request)
    groups = upgraded.profile_deployment().resources.cache_groups
    assert all(group.prefix_cacheable is not None for group in groups)
    assert all(group.transfer_bytes_per_block is None for group in groups)
    assert upgraded.profile_deployment().resources.runtime_memory.runtime_framework_version == "0.33.0"
    state = _load(checkpoint)
    assert state.configurations["tp2"].acceptance is None
    state, _ = save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert report(state, checkpoint)["configurations"]["tp2"]["profile_accepted"]
    assert verify_runtime_profile(SupportRequest.model_validate(state.configurations["tp2"].draft_request)) is not None
    assert all(path.read_bytes() == contents for path, contents in before.items())
    if saved_version is None:
        assert verify_runtime_profile(request) is not None


def _flip_marker(group):
    group["prefix_cacheable"] = not group["prefix_cacheable"]


def _without_checkpoint_blocks(group):
    group.pop("prefill_checkpoint_blocks", None)


def _with_transfer_bytes(group):
    group["transfer_bytes_per_block"] = group["page_size_bytes"]


@pytest.mark.parametrize(
    "edit",
    [_flip_marker, _without_checkpoint_blocks, _with_transfer_bytes],
    ids=["wrong_marker", "missing_other_key", "transfer_bytes_without_a_measurement"],
)
def test_a_saved_draft_with_other_group_differences_is_refused(tmp_path, capsys, monkeypatch, edit):
    from aisim.support import runtime
    from aisim.support.runtime import verify_runtime_profile

    # Reproduce the earlier draft writer: it projected workers without the selected groups.
    project = runtime._worker_observations

    def old_writer(*args, cache_groups, **kwargs):
        return project(*args, **kwargs)

    monkeypatch.setattr(runtime, "_worker_observations", old_writer)
    _save_as(monkeypatch, edit)
    _, _, request, _ = _imported(tmp_path, capsys, layout="mamba_hybrid")
    monkeypatch.undo()
    with pytest.raises(ValueError, match="saved observed resources differ from immutable runtime evidence"):
        verify_runtime_profile(request)


def _shrink_formal_record(record, num=9, den=10):
    # The formal run measured a pool of 90 blocks where the probe measured 100, so its usable capacity is smaller.
    cache = record["cache"]
    cache["num_blocks"] = cache["num_blocks"] * num // den
    if record["kind"] == "worker":
        for field in ("available_cache_bytes", "allocated_cache_bytes"):
            cache[field] = cache[field] * num // den
        for storage in cache["storages"]:
            storage["size_bytes"] = storage["size_bytes"] * num // den
        for allocation in cache["tensor_allocations"]:
            allocation["size"] = allocation["size"] * num // den
            for position, name in enumerate(allocation["layers"]):
                old = allocation["offset"] + position * allocation["layer_stride"]
                for view in cache["layer_tensors"][name]:
                    view["storage_offset_bytes"] += old * num // den - old
            allocation["offset"] = allocation["offset"] * num // den
            allocation["layer_stride"] = allocation["layer_stride"] * num // den
        for views in cache["layer_tensors"].values():
            for view in views:
                view["shape"][view["block_axis"]] = view["shape"][view["block_axis"]] * num // den
    else:
        cache["initial_free_blocks"] = cache["num_blocks"] - cache["reserved_blocks"]
        cache["kv_cache_max_concurrency"] = cache["kv_cache_max_concurrency"] * num / den
        cache["kv_cache_size_tokens"] = int(
            cache["kv_cache_max_concurrency"] * record["resolved_config"]["model_config"]["max_model_len"]
        )


def _old_session_revision(tmp_path, capsys, monkeypatch):
    """A vLLM 0.33.0 session that the tree of dbee3c4b7 imported, accepted and collected, whose formal run measured
    less capacity, and the memory revision that this tree imports from the formal observations and accepts."""
    _save_as(monkeypatch, _without_marks)
    _save_without_evidence_version(monkeypatch)
    checkpoint, original, files, root = _completed_runtime_collection(
        tmp_path, capsys, layout="mamba_hybrid", decode_prefix_caching=False
    )
    monkeypatch.undo()
    collection = json.loads((root / "fpm-checkpoint/fpm_forward.json").read_text())
    index = Path(collection["runtime_observations"])
    document = json.loads(index.read_text())
    first_workers: dict = {}
    for phase in document["configurations"]["tp2"]["attempts"][0]["phases"].values():
        for ref in phase["artifacts"]:
            if ref.get("kind") == "observation":
                path = index.parent / ref["path"]
                record = json.loads(path.read_text())
                _shrink_formal_record(record)
                _derive_observer_copies(record, first_workers)
                _write(path, record)
                ref["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write(index, document)
    assert _import(checkpoint, index, tmp_path / "revised", configurations=["tp2"]) == 0
    revised = Path(json.loads(capsys.readouterr().out)["configurations"]["tp2"]["request"])
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    return original, root, collection, index, revised


def test_an_old_collection_takes_a_memory_revision_without_the_group_marks(tmp_path, capsys, monkeypatch):
    from aisim.support.finalization import finalize
    from aisim.support.runtime import runtime_probe_manifest, verify_runtime_profile

    original, root, _, _, revised = _old_session_revision(tmp_path, capsys, monkeypatch)
    assert not {"prefix_cacheable", "transfer_bytes_per_block"} & _saved_group_keys(original)
    # The new import of the formal observations states the marker.
    assert "prefix_cacheable" in _saved_group_keys(SupportRequest.from_yaml(revised))
    with pytest.raises(ValueError, match="smaller than the accepted bound"):
        finalize(original, root, tmp_path / "unreviewed")
    target = tmp_path / "resolved-revision"
    finalize(original, root, target, memory_config=revised)
    final = SupportRequest.from_yaml(target / "request.yaml")
    groups = final.profile_deployment().resources.model_dump(mode="json")["cache_groups"]
    assert not {"prefix_cacheable", "transfer_bytes_per_block"} & {key for group in groups for key in group}
    assert final.profile_deployment().resources.runtime_memory.runtime_framework_version is None
    assert final.profile_deployment().resources.runtime_memory.kv_cache_bytes < (
        original.profile_deployment().resources.runtime_memory.kv_cache_bytes
    )
    assert runtime_probe_manifest(final) is None
    assert verify_runtime_profile(final) is None


def test_an_old_collection_revision_that_changes_another_input_is_refused(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import verify_collection_runtime

    original, _, collection, index, revised = _old_session_revision(tmp_path, capsys, monkeypatch)
    request = SupportRequest.from_yaml(revised)
    request.workload.request_count += 1
    with pytest.raises(ValueError, match="memory revision changed non-capacity onboarding inputs"):
        verify_collection_runtime(original, index, collection_checkpoint=collection, memory_request=request)


def test_a_memory_revision_of_an_original_with_a_wrong_marker_is_refused(tmp_path, capsys, monkeypatch):
    from aisim.support.runtime import _verify_memory_revision

    original, _, _, _, revised = _old_session_revision(tmp_path, capsys, monkeypatch)
    request = SupportRequest.from_yaml(revised)
    # The original draft states a marker that differs from the one of the revision.
    payload = original.model_dump(mode="json", exclude_none=True)
    groups = payload["fpm_profile"]["deployments"][0]["resources"]["cache_groups"]
    marked = request.profile_deployment().resources.model_dump(mode="json")["cache_groups"]
    groups[0]["prefix_cacheable"] = not marked[0]["prefix_cacheable"]
    with pytest.raises(ValueError, match="memory revision changed non-capacity onboarding inputs"):
        _verify_memory_revision(SupportRequest.model_validate(payload), request, {})


@pytest.mark.parametrize("known_version", [True, False])
def test_first_public_probe_delivers_literal_token_without_export(tmp_path, monkeypatch, known_version):
    from collector.fpm_forward import runner

    from aisim.support import versioning

    from .collector.test_fpm_runtime_probe import _SyntheticExecutor

    checkpoint, _, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    draft = copy.deepcopy(state.configurations["tp2"].draft_request)
    if not known_version:
        draft["identity"]["framework_version"] = None
    token = "synthetic-unexported-first-probe-746"
    environment = [{"name": "HF_TOKEN", "value": token}]
    monkeypatch.delenv("HF_TOKEN", raising=False)
    save_checkpoint(
        checkpoint,
        patch={
            "inputs": {"collection_deployment": {"extra_env": environment}},
            "configurations": {"tp2": {"draft_request": draft}},
        },
        expected_revision=state.revision,
        accept=[],
    )
    delivered = []

    def detect(deployment, **_):
        assert all(entry in deployment.extra_env for entry in environment)
        return {"backend_version": "0.27.0"}

    class Executor(_SyntheticExecutor):
        def stage(self, pods, files):
            super().stage(pods, files)
            assert runner.shlex.quote(token) not in self.files["run.sh"].read_text()
            assert self._worker_environment["HF_TOKEN"] == token
            delivered.append(self.cell.workload_kind)

    monkeypatch.setattr(versioning, "detect_runtime_versions", detect)
    monkeypatch.setattr(runner, "_cell_runner", lambda p, c, m, d: Executor(p, c, d, []))
    output = tmp_path / "first-probe"
    assert (
        cli.main(
            [
                "onboard",
                "probe-runtime",
                "--checkpoint",
                str(checkpoint),
                "--configuration",
                "tp2",
                "--output-dir",
                str(output),
                "--execute",
            ]
        )
        == 0
    )
    assert delivered == ["prefill", "decode"]
    for artifact in output.rglob("*"):
        if artifact.is_file():
            assert token.encode() not in artifact.read_bytes(), artifact


@pytest.mark.parametrize("form", ["historical-reference", "historical-with-literal", "literal"])
def test_probe_backed_collect_fpm_keeps_environment_identity_through_delivery(tmp_path, capsys, monkeypatch, form):
    from collector.fpm_forward import runner
    from collector.fpm_forward.config import resolve_archived_generator_overrides

    from .collector.test_runtime_observations import _replace_launch

    name, value = "DYN_BENCH_PREFILL_CONTENT", "sharegpt"
    literal = {"name": name, "value": value}
    reference = {"name": name, "value_from_env": name, "value_sha256": hashlib.sha256(value.encode()).hexdigest()}
    original = observation_fixture
    declaration = literal if form == "literal" else reference

    def with_environment(*args, **kwargs):
        index, launches = original(*args, **kwargs)
        for key, launch in launches.items():
            launch["deployment"]["extra_env"] = [declaration]
            launches[key] = normalize_probe_launch(launch)
        _replace_launch(index, launches)
        return index, launches

    monkeypatch.setattr(sys.modules[__name__], "observation_fixture", with_environment)
    checkpoint, _, _, files = _imported(tmp_path, capsys, capacity_multiplier=10)
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root)]) == 0
    save_checkpoint(checkpoint, patch={}, expected_revision=_load(checkpoint).revision, accept=["tp2"])
    capsys.readouterr()
    command = json.loads((root / "commands.json").read_text())["fpm_run_local"][1:] + ["--smoke", "--limit", "1"]
    if form == "historical-with-literal":
        command[command.index("--extra-env") + 1] = json.dumps([literal])
    monkeypatch.setenv(name, value if form == "historical-reference" else "wrong")
    monkeypatch.setenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", str(tmp_path / "private"))

    class WorkerRendered(BaseException):
        pass

    render = runner._render_cell

    def check_delivery(plan, cell, directory, overrides, **kwargs):
        artifacts = render(plan, cell, directory, overrides, **kwargs)
        if kwargs.get("resolve_environment", True):
            startup = (directory / runner.RUNTIME_ENV_FILENAME).read_text().splitlines()
            if form == "literal":
                assert f"export {name}={value}" in startup
            else:
                assert kwargs["worker_environment"][name] == value
                assert not any(line.startswith(f"export {name}=") for line in startup)
            raise WorkerRendered
        return artifacts

    monkeypatch.setattr(runner, "_render_cell", check_delivery)
    with pytest.raises(WorkerRendered):
        cli.main(command)
    archived = json.loads(next((root / "fpm-artifacts").rglob("generator-overrides.json")).read_text())
    assert [entry for entry in archived["K8sConfig"]["extra_env"] if entry["name"] == name] == [declaration]
    if form == "historical-with-literal":
        with pytest.raises(ValueError, match="requires the original value"):
            resolve_archived_generator_overrides(archived)


def test_probe_backed_plan_command_roundtrips_private_extra_env(tmp_path, capsys, monkeypatch):
    from aisim.support import runtime

    from .collector.test_runtime_observations import _replace_launch

    original = observation_fixture
    token = "synthetic-generated-command-746"
    environment = [{"name": "HF_TOKEN", "value": token}, {"name": "VLLM_SSM_CONV_STATE_LAYOUT", "value": "DS"}]

    def with_environment(*args, **kwargs):
        index, launches = original(*args, **kwargs)
        for name, launch in launches.items():
            launch["deployment"]["extra_env"] = environment
            launches[name] = normalize_probe_launch(launch)
        _replace_launch(index, launches)
        return index, launches

    monkeypatch.setattr(sys.modules[__name__], "observation_fixture", with_environment)
    _, _, request, files = _imported(tmp_path, capsys, capacity_multiplier=10)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    root = tmp_path / "collection"
    assert (
        cli.main(["onboard", "plan", "--config", files["request"], "--output-dir", str(root), "--format", "json"]) == 0
    )
    command = json.loads((root / "commands.json").read_text())["fpm_run_local"]
    encoded = command[command.index("--extra-env") + 1]
    assert token not in encoded and "value_sha256" in encoded
    parsed = cli.build_parser().parse_args(command[1:])
    assert parsed.extra_env == json.loads(encoded)
    from aisim.support.schema import FPMDeployment

    deployment = FPMDeployment(
        **{key: getattr(parsed, key) for key in FPMDeployment.model_fields if getattr(parsed, key, None) is not None}
    )
    flags, _ = runtime.runtime_collection_inputs(request, deployment)
    assert "--fpm-runtime-launch" in flags


def test_mixed_probe_environment_keeps_supplied_literal_for_version_detection(tmp_path, monkeypatch, capsys):
    from collector.fpm_forward.config import archive_generator_overrides, resolve_archived_generator_overrides

    from aisim.support import runtime

    checkpoint, _, _ = _campaign(tmp_path)
    token = "synthetic-archived-hub-token"
    archived = archive_generator_overrides({"K8sConfig": {"extra_env": [{"name": "HF_TOKEN", "value": token}]}})[
        "K8sConfig"
    ]["extra_env"]
    archived = [item for item in archived if item["name"] == "HF_TOKEN"]
    environment = [*archived, {"name": "PYTHONPATH", "value": "/runtime/wheel"}]
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={"inputs": {"collection_deployment": {"extra_env": environment}}},
        expected_revision=state.revision,
        accept=[],
    )
    monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    private = {}
    _, launch, _ = runtime.checkpoint_launch(_load(checkpoint), "tp2", checkpoint, private_environment=private)
    assert private["tp2"] == environment
    assert all("value_from_env" in item for item in launch["deployment"]["extra_env"])
    resolved = resolve_archived_generator_overrides({"K8sConfig": {"extra_env": private["tp2"]}})
    assert {"name": "PYTHONPATH", "value": "/runtime/wheel"} in resolved["K8sConfig"]["extra_env"]


@pytest.mark.parametrize("interruption", ["before_checkpoint", "after_checkpoint"])
def test_preplan_report_checkpoint_failure_allows_retry_without_adopting_unrelated_files(
    tmp_path, monkeypatch, interruption
):
    from aisim.support import checkpoint as checkpoint_io
    from aisim.support import runtime

    checkpoint, index, _ = _campaign(tmp_path)
    output = tmp_path / "early-report"
    command = [
        "onboard",
        "probe-runtime",
        "--checkpoint",
        str(checkpoint),
        "--configuration",
        "tp2",
        "--output-dir",
        str(output),
        "--instrumentation",
        str(index.parent / "manifest.yaml"),
    ]

    def invalid(*args, **kwargs):
        raise ValueError("synthetic launch preparation failure")

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    publish = runtime._publish_staged_probe_reports
    with monkeypatch.context() as scoped:
        scoped.setattr(runtime, "checkpoint_launch", invalid)
        if interruption == "before_checkpoint":
            scoped.setattr(checkpoint_io, "_atomic_save", stop)
        else:

            def stop_after_commit(state, output):
                if list(output.parent.glob(".onboarding-probe-*.pending")):
                    stop()
                publish(state, output)

            scoped.setattr(runtime, "_publish_staged_probe_reports", stop_after_commit)
        assert cli.main(command) == 130
    assert not list(output.glob("onboarding-probe-*.json"))
    if interruption == "after_checkpoint":
        reference = _load(checkpoint).configurations["tp2"].history[-1]
        assert reference["result"]["status"] == "incomplete"
    output.mkdir(exist_ok=True)
    unrelated = output / "unrelated.txt"
    unrelated.write_text("belongs to another task")
    with pytest.raises(SystemExit):
        cli.main(command)
    assert unrelated.read_text() == "belongs to another task"
    unrelated.unlink()
    assert cli.main(command) == 0
    if interruption == "after_checkpoint":
        bound = Path(reference["report"])
        assert bound.exists() and hashlib.sha256(bound.read_bytes()).hexdigest() == reference["sha256"]


def test_concurrent_probe_report_replay_reuses_single_publication(tmp_path, monkeypatch):
    import stat
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from aisim.support import runtime

    output = tmp_path / "probes"
    path = output / ("onboarding-probe-" + "a" * 32 + ".json")
    pending = tmp_path / f".{path.name}.pending"
    content = b'{"probe":"complete"}'
    pending.write_bytes(content)
    event = dict(
        event="runtime_probe", output_dir=str(output), report=str(path), sha256=hashlib.sha256(content).hexdigest()
    )
    state = SimpleNamespace(configurations={"config": SimpleNamespace(history=[event])})
    writing, competing = Event(), Event()
    replace, flock = Path.replace, runtime.fcntl.flock

    def pause_at_rename(source, target):
        if target == path:
            writing.set()
            assert competing.wait(5)
        return replace(source, target)

    def take_lock(descriptor, flags):
        # Linux NFS requires an exclusive lock's descriptor to be open for writing.
        assert stat.S_ISREG(runtime.os.fstat(descriptor).st_mode)
        assert runtime.fcntl.fcntl(descriptor, runtime.fcntl.F_GETFL) & runtime.os.O_ACCMODE != runtime.os.O_RDONLY
        if writing.is_set():
            with pytest.raises(BlockingIOError):
                flock(descriptor, runtime.fcntl.LOCK_EX | runtime.fcntl.LOCK_NB)
            competing.set()
        return flock(descriptor, flags)

    monkeypatch.setattr(Path, "replace", pause_at_rename)
    monkeypatch.setattr(runtime.fcntl, "flock", take_lock)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runtime._publish_staged_probe_reports, state, output)
        assert writing.wait(5)
        second = pool.submit(runtime._publish_staged_probe_reports, state, output)
        first.result(timeout=10)
        second.result(timeout=10)
    assert path.read_bytes() == content
    assert list(output.iterdir()) == [path]
    assert not pending.exists()


def test_invalid_deployment_credentials_are_absent_from_errors_and_reports(tmp_path, capsys):
    from pydantic import ValidationError

    from aisim.support.schema import FPMDeployment

    secret = "synthetic-malformed-credential"
    environment = [{"name": "HF-TOKEN", "value": secret}]
    with pytest.raises(ValidationError) as error:
        FPMDeployment(extra_env=environment)
    assert secret not in str(error.value)
    checkpoint, _, _ = _campaign(tmp_path)
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={"inputs": {"collection_deployment": {"extra_env": environment}}},
        expected_revision=state.revision,
        accept=[],
    )
    output = tmp_path / "probe-errors"
    command = [
        "onboard",
        "probe-runtime",
        "--checkpoint",
        str(checkpoint),
        "--configuration",
        "tp2",
        "--output-dir",
        str(output),
    ]
    assert cli.main(command) == 1
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert secret not in json.dumps(_load(checkpoint).configurations["tp2"].history)
    reports = list(output.glob("onboarding-probe-*.json"))
    assert reports and all(secret not in path.read_text() for path in reports)
    option = [*command, "--extra-env"]
    assert cli.build_parser().parse_args([*option, "[]"]).extra_env == []
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([*option, json.dumps(environment)])
    diagnostic = capsys.readouterr().err
    assert "extra_env requires unique" in diagnostic
    assert secret not in diagnostic
