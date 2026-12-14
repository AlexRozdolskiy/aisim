# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/aic_sync/render_aic_sync_patch.py"
SPEC = importlib.util.spec_from_file_location("render_aic_sync_patch", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
SYNC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SYNC)

RETIRED_UPSTREAM_TESTS = (
    "tests/integration/test_picking.py",
    "tests/unit/cli/test_estimate_speculative.py",
    "tests/unit/cli/test_nextn_artifacts.py",
    "tests/unit/cli/test_plain_output.py",
    "tests/unit/generator/test_engine_limit_preservation.py",
    "tests/unit/generator/test_module_bridge_attention_backend.py",
    "tests/unit/generator/test_module_bridge_image_workload.py",
    "tests/unit/generator/test_module_bridge_llmd_config.py",
    "tests/unit/generator/test_module_bridge_recommend_gpus.py",
    "tests/unit/generator/test_module_bridge_system_name.py",
    "tests/unit/sdk/config_adapter/__init__.py",
    "tests/unit/sdk/config_adapter/test_dynamo.py",
    "tests/unit/sdk/config_adapter/test_inferencex.py",
    "tests/unit/sdk/config_adapter/test_schema.py",
    "tests/unit/sdk/picking/test_disagg_degradation_factors.py",
    "tests/unit/sdk/picking/test_pareto_sla_filtering.py",
    "tests/unit/sdk/picking/test_pick_optimization_type.py",
    "tests/unit/sdk/predict/test_predict.py",
    "tests/unit/sdk/predictor/test_predictor.py",
    "tests/unit/sdk/sweep/test_rate_match_parity.py",
    "tests/unit/sdk/sweep/test_sweep.py",
    "tests/unit/sdk/sweep/test_v41_default_sweep.py",
    "tests/unit/sdk/task_v2/test_blackwell_gptoss.py",
    "tests/unit/sdk/task_v2/test_g4_auto_participation.py",
    "tests/unit/sdk/task_v2/test_task_config.py",
    "tests/unit/sdk/task_v2/test_v1_compat.py",
    "tests/unit/sdk/task_v2/test_wideep_deprecation.py",
    "tests/unit/sdk/test_core_namespace.py",
    "tests/unit/sdk/test_inference_session.py",
    "tests/unit/sdk/test_speculative.py",
    "tests/unit/support_matrix/test_framework_incompatibility.py",
    "tests/unit/support_matrix/test_hardware_incompatibility.py",
    "tests/unit/support_matrix/test_hybrid_rescue.py",
    "tests/unit/support_matrix/test_large_worker_retry.py",
    "tests/unit/support_matrix/test_multimodal_encoder_coverage.py",
    "tests/unit/support_matrix/test_multimodal_workload.py",
    "tests/unit/support_matrix/test_support_matrix_order.py",
    "tests/unit/test_aisim_deprecation.py",
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(("git", "-C", str(repo), *args), text=True).strip()


def test_upstream_docs_require_manual_adaptation(tmp_path: Path) -> None:
    """An upstream doc change must not recreate the retired documentation tree."""
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "AISim test")
    _git(tmp_path, "config", "user.email", "aisim-test@nvidia.com")
    config = tomllib.loads(SYNC.LEDGER.read_text())
    for mapping in config["mirror"]:
        source = tmp_path / mapping["source"]
        source.mkdir(parents=True, exist_ok=True)
        (source / "fixture.txt").write_text("unchanged\n")
    guide = tmp_path / "docs" / "guide.md"
    guide.parent.mkdir(exist_ok=True)
    guide.write_text("before\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    guide.write_text("updated component documentation\n")
    _git(tmp_path, "add", "docs/guide.md")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "docs")
    head = _git(tmp_path, "rev-parse", "HEAD")

    with pytest.raises(SYNC.ManualChangesRequired, match="docs"):
        SYNC.render(tmp_path, base, head)
    report = tmp_path / "manual.md"
    assert SYNC.render(tmp_path, base, head, manual_report=report) == b""
    assert "docs/guide.md" in report.read_text()


def test_sync_source_validation_rejects_missing_mapped_path(tmp_path: Path) -> None:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "AISim test")
    _git(tmp_path, "config", "user.email", "aisim-test@nvidia.com")
    source = tmp_path / "aic-core" / "src" / "aiconfigurator_core"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("")
    _git(tmp_path, "add", "aic-core/src/aiconfigurator_core/__init__.py")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "fixture")
    commit = _git(tmp_path, "rev-parse", "HEAD")

    SYNC._require_source_path(tmp_path, commit, "aic-core/src/aiconfigurator_core")
    with pytest.raises(ValueError, match="does not exist"):
        SYNC._require_source_path(tmp_path, commit, "src/aisim_core")


def test_manual_changes_require_and_populate_a_report(tmp_path: Path, monkeypatch) -> None:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "AISim test")
    _git(tmp_path, "config", "user.email", "aisim-test@nvidia.com")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "value.txt").write_text("before\n")
    (tmp_path / "pyproject.toml").write_text("before\n")
    _git(tmp_path, "add", "mirror/value.txt", "pyproject.toml")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")

    (mirror / "value.txt").write_text("after\n")
    (tmp_path / "pyproject.toml").write_text("after\n")
    _git(tmp_path, "add", "mirror/value.txt", "pyproject.toml")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "target")
    target = _git(tmp_path, "rev-parse", "HEAD")

    ledger = tmp_path / "ledger.toml"
    ledger.write_text(
        """
[upstream]
last_synced = "unused"

[[mirror]]
source = "mirror"
target = "mapped"

[[manual]]
source = "pyproject.toml"
reason = "adapt the combined wheel manifest"
""".strip()
        + "\n"
    )
    monkeypatch.setattr(SYNC, "LEDGER", ledger)

    with pytest.raises(SYNC.ManualChangesRequired, match="pyproject.toml"):
        SYNC.render(tmp_path, base, target)

    report = tmp_path / "manual.md"
    patch = SYNC.render(tmp_path, base, target, manual_report=report)
    assert b"a/mapped/value.txt" in patch
    report_text = report.read_text()
    assert "`pyproject.toml`" in report_text
    assert "`M\tpyproject.toml`" in report_text
    assert "adapt the combined wheel manifest" in report_text


def test_render_prefixes_rename_metadata_with_the_mirror_target(tmp_path: Path, monkeypatch) -> None:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "AISim test")
    _git(tmp_path, "config", "user.email", "aisim-test@nvidia.com")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "old.txt").write_text("stable\n")
    _git(tmp_path, "add", "mirror/old.txt")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")

    _git(tmp_path, "mv", "mirror/old.txt", "mirror/new.txt")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "rename")
    target = _git(tmp_path, "rev-parse", "HEAD")

    ledger = tmp_path / "ledger.toml"
    ledger.write_text(
        """
[upstream]
last_synced = "unused"

[[mirror]]
source = "mirror"
target = "mapped"
""".strip()
        + "\n"
    )
    monkeypatch.setattr(SYNC, "LEDGER", ledger)

    patch = SYNC.render(tmp_path, base, target)
    assert b"rename from mapped/old.txt" in patch
    assert b"rename to mapped/new.txt" in patch

    destination = tmp_path / "destination"
    destination.mkdir()
    _git(destination, "init")
    (destination / "mapped").mkdir()
    (destination / "mapped" / "old.txt").write_text("stable\n")
    patch_path = tmp_path / "rename.patch"
    patch_path.write_bytes(patch)
    subprocess.run(
        ("git", "-C", str(destination), "apply", "--check", str(patch_path)),
        check=True,
    )


def test_repository_ledger_maps_original_packages_without_restoring_old_names(tmp_path: Path) -> None:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "AISim test")
    _git(tmp_path, "config", "user.email", "aisim-test@nvidia.com")
    ledger = tomllib.loads(SYNC.LEDGER.read_text())
    for mapping in ledger["mirror"]:
        root = tmp_path / mapping["source"]
        root.mkdir(parents=True, exist_ok=True)
        (root / "fixture.txt").write_text("base\n")
    paths = {
        "aic-core/src/aiconfigurator_core/sdk/engine.py": "python/aisim/src/aisim_core/sdk/engine.py",
        "src/aiconfigurator/generator/api.py": "python/aisim/src/aisim/generator/api.py",
    }
    # The retired command, SDK and Task bridge have no mirror.
    unmapped = (
        "src/aiconfigurator/cli/main.py",
        "src/aiconfigurator/sdk/task_v2.py",
        "src/aiconfigurator/generator/module_bridge.py",
    )
    for source in (*paths, *unmapped):
        path = tmp_path / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("before\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    for source in (*paths, *unmapped):
        (tmp_path / source).write_text("after\n")
    (tmp_path / "src/aiconfigurator/main.py").write_text("entrypoint\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "target")
    target = _git(tmp_path, "rev-parse", "HEAD")

    with pytest.raises(SYNC.ManualChangesRequired, match="src/aiconfigurator"):
        SYNC.render(tmp_path, base, target)
    report = tmp_path / "manual.md"
    patch = SYNC.render(tmp_path, base, target, manual_report=report)
    for destination in paths.values():
        assert f"+++ b/{destination}".encode() in patch
    assert b"python/aisim/src/aiconfigurator" not in patch
    assert "src/aiconfigurator/main.py" in report.read_text()
    for source in unmapped:
        assert source.removeprefix("src/aiconfigurator/").encode() not in patch
        assert source in report.read_text()


@pytest.mark.parametrize("added", [False, True], ids=["retired-edits", "retired-additions"])
@pytest.mark.parametrize("retired_kind", ["implementation", "tests", "tools"])
@pytest.mark.parametrize(
    "test_source",
    [
        "tests/unit/sdk/test_package_layering.py",
        "tests/unit/sdk/task_v2/test_coverage_candidates.py",
        "tests/unit/sdk/task_v2/test_epd_real_database.py",
        "tests/unit/sdk/task_v2/test_g2_data_gated.py",
    ],
)
def test_mixed_sync_applies_only_maintained_changes(
    tmp_path: Path, added: bool, retired_kind: str, test_source: str
) -> None:
    """Retired edits must neither block maintained updates nor recreate paths."""
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.name", "AISim test")
    _git(tmp_path, "config", "user.email", "aisim-test@nvidia.com")
    ledger = tomllib.loads(SYNC.LEDGER.read_text())
    for mapping in ledger["mirror"]:
        source = tmp_path / mapping["source"]
        source.mkdir(parents=True, exist_ok=True)
        (source / "fixture.txt").write_text("unchanged\n")
    core_target = "python/aisim/src/aisim_core/sdk/step_estimate.py"
    core_source = tmp_path / "aic-core/src/aiconfigurator_core/sdk/step_estimate.py"
    core_source.parent.mkdir(parents=True, exist_ok=True)
    core_before = (ROOT / core_target).read_bytes()
    core_source.write_bytes(core_before)
    test_target = f"python/aisim/{test_source}"
    test_before = (ROOT / test_target).read_bytes()
    (tmp_path / test_source).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / test_source).write_bytes(test_before)
    tool_source = "tools/support_matrix/support_matrix.py"
    tool_target = f"python/aisim/{tool_source}"
    if retired_kind == "tests":
        retired = RETIRED_UPSTREAM_TESTS
        if added:
            retired += (
                "tests/unit/sdk/config_adapter/new/test_new.py",
                "tests/unit/sdk/picking/new/test_new.py",
                "tests/unit/sdk/predict/new/test_new.py",
                "tests/unit/sdk/predictor/new/test_new.py",
                "tests/unit/sdk/sweep/new/test_new.py",
            )
    elif retired_kind == "tools":
        retired = (tool_source,)
    else:
        retired = (
            "src/aiconfigurator/sdk/config_adapter/new.py" if added else "src/aiconfigurator/sdk/task_v2.py",
            "src/aiconfigurator/generator/module_bridge.py",
        )
    if not added:
        for name in retired:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "class SupportMatrix:\n    def run_single_test(self):\n        return 'before'\n"
                if name == tool_source
                else "before\n"
            )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "base")
    base = _git(tmp_path, "rev-parse", "HEAD")
    core_after = core_before + b"\n# Synthetic upstream core update.\n"
    core_source.write_bytes(core_after)
    test_after = test_before + b"\n# Synthetic upstream maintained test update.\n"
    (tmp_path / test_source).write_bytes(test_after)
    for name in retired:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "class SupportMatrix:\n    def run_single_test(self):\n        return 'after'\n"
            if name == tool_source
            else "after\n"
        )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "commit.gpgsign=false", "commit", "-m", "mixed upstream update")
    head = _git(tmp_path, "rev-parse", "HEAD")

    manual_source = {"implementation": "src/aiconfigurator", "tests": "tests/", "tools": tool_source}[retired_kind]
    with pytest.raises(SYNC.ManualChangesRequired, match=manual_source):
        SYNC.render(tmp_path, base, head)
    report = tmp_path / "manual.md"
    patch = SYNC.render(tmp_path, base, head, manual_report=report)
    assert patch.count(b"diff --git ") == 2
    assert f"+++ b/{core_target}".encode() in patch
    assert f"+++ b/{test_target}".encode() in patch
    assert b"python/aisim/src/aisim/sdk/" not in patch
    assert b"module_bridge.py" not in patch
    assert tool_target.encode() not in patch
    for name in retired:
        status = "A" if added else "M"
        assert f"`{status}\t{name}`" in report.read_text()

    # The support-matrix inventory survives, but its legacy runner is gone.
    destination = tmp_path / "destination"
    destination.mkdir()
    _git(destination, "init")
    core_file = destination / core_target
    core_file.parent.mkdir(parents=True)
    core_file.write_bytes(core_before)
    test_file = destination / test_target
    test_file.parent.mkdir(parents=True)
    test_file.write_bytes(test_before)
    tool_file = destination / tool_target
    tool_file.parent.mkdir(parents=True)
    tool_before = (ROOT / tool_target).read_bytes()
    tool_file.write_bytes(tool_before)
    # Some files retain core-only tests after their legacy SDK cases retire.
    surviving_tests = {}
    for name in retired:
        target = f"python/aisim/{name}"
        if name.startswith("tests/") and (ROOT / target).is_file():
            surviving_tests[target] = (ROOT / target).read_bytes()
            retained = destination / target
            retained.parent.mkdir(parents=True, exist_ok=True)
            retained.write_bytes(surviving_tests[target])
    _git(destination, "add", ".")
    _git(destination, "config", "user.name", "AISim test")
    _git(destination, "config", "user.email", "aisim-test@nvidia.com")
    _git(destination, "-c", "commit.gpgsign=false", "commit", "-m", "destination base")
    patch_path = tmp_path / "mixed.patch"
    patch_path.write_bytes(patch)
    _git(destination, "apply", "--cached", "--check", str(patch_path))
    _git(destination, "apply", "--cached", str(patch_path))
    assert _git(destination, "diff", "--cached", "--name-only").splitlines() == sorted((core_target, test_target))
    assert subprocess.check_output(("git", "-C", str(destination), "show", f":{core_target}")) == core_after
    assert subprocess.check_output(("git", "-C", str(destination), "show", f":{test_target}")) == test_after
    assert subprocess.check_output(("git", "-C", str(destination), "show", f":{tool_target}")) == tool_before
    for target, contents in surviving_tests.items():
        assert subprocess.check_output(("git", "-C", str(destination), "show", f":{target}")) == contents
