# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the model configurations that are restored from secrets instead of being distributed."""

import base64
import io
import json
import lzma
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import private_test_configs as p

# The jobs whose restore step receives the secrets. Every other job, among them each one that builds, verifies or
# publishes a wheel, does not.
RESTORING_JOBS = {
    "ci.yml": {"application-tests", "engine-golden-regression"},
    "prediction-regression-gate.yml": {"collect"},
    "fpe-support-matrix.yml": {"generate"},
    "fpe-release-qualify.yml": {"generate"},
    "e2e-accuracy-branch.yml": {"shards", "agentx"},
    "fpm-accuracy-branch.yml": {"campaign"},
    "performance.yml": {"compare"},
    "simulation-performance.yml": {"build", "compare"},
}

FILES = {"org--Model_config.json": b'{"hidden_size": 8}\n', "org--Model_hf_quant_config.json": b"{}\n"}


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "source"
    directory.mkdir()
    for name, data in FILES.items():
        (directory / name).write_bytes(data)
    return directory


@pytest.fixture
def manifest(tmp_path, source):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"files": [{"name": name, "bytes": 0, "sha256": ""} for name in FILES]}))
    p.pack(source, path, update_manifest=True)
    return path


def _payload(members: dict[str, bytes]) -> str:
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        for name, data in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return base64.b64encode(lzma.compress(archive.getvalue())).decode()


def test_a_restore_writes_exactly_the_packed_files(tmp_path, source, manifest):
    payload = p.pack(source, manifest)
    assert payload == p.pack(source, manifest)  # equal files give an equal payload, so a re-pack is a no-op
    target = tmp_path / "target"
    target.mkdir()
    (target / "bundled_config.json").write_text("{}")
    written = p.restore(payload, target, manifest)
    assert {path.name: path.read_bytes() for path in written} == FILES
    assert p.clean(target, manifest) == sorted(written)
    assert [path.name for path in target.iterdir()] == ["bundled_config.json"]  # a clean leaves other files alone


def test_a_restore_can_leave_the_files_a_wheel_ships_as_they_are(tmp_path, source, manifest, monkeypatch):
    monkeypatch.setattr(p, "MANIFEST", manifest)
    monkeypatch.setenv(p.PAYLOAD_ENV, p.pack(source, manifest))
    shipped = tmp_path / "org--Model_config.json"
    shipped.write_bytes(b'{"hidden_size": 9}\n')  # an older wheel's own copy, not the reviewed bytes
    assert p.main(["restore", "--keep-existing", "--directory", str(tmp_path)]) == 0
    assert shipped.read_bytes() == b'{"hidden_size": 9}\n'
    others = {name: (tmp_path / name).read_bytes() for name in FILES if name != shipped.name}
    assert others == {name: data for name, data in FILES.items() if name != shipped.name}
    assert p.main(["restore", "--directory", str(tmp_path)]) == 0  # without the option the reviewed bytes win
    assert shipped.read_bytes() == FILES[shipped.name]


@pytest.mark.parametrize(
    ("members", "problem"),
    [
        ({**FILES, "org--Model_config.json": b'{"hidden_size": 9}\n'}, "differs from the reviewed file"),
        ({**FILES, "other_config.json": b"{}"}, "unexpected entry"),
        ({**FILES, "../org--Model_config.json": b"{}"}, "unexpected entry"),
        ({"org--Model_config.json": FILES["org--Model_config.json"]}, "lacks reviewed files"),
    ],
    ids=["changed", "extra", "outside", "missing"],
)
def test_a_restore_refuses_a_payload_that_is_not_the_reviewed_files(tmp_path, manifest, members, problem):
    target = tmp_path / "target"
    target.mkdir()
    with pytest.raises(p.PrivateConfigError, match=problem):
        p.restore(_payload(members), target, manifest)
    assert not list(target.iterdir())  # nothing is written unless every file is right


@pytest.mark.parametrize("payload", ["not base64!", base64.b64encode(b"not xz").decode()])
def test_a_restore_refuses_a_payload_it_cannot_read(tmp_path, manifest, payload):
    with pytest.raises(p.PrivateConfigError, match="not base64-encoded xz data"):
        p.restore(payload, tmp_path, manifest)


def test_a_pack_refuses_a_changed_file_and_a_payload_too_large_for_the_secrets(source, manifest, monkeypatch):
    monkeypatch.setattr(p, "SECRET_LIMIT", 10)
    with pytest.raises(
        p.PrivateConfigError, match=f"{len(p.PAYLOAD_ENVS)} Actions secrets hold {10 * len(p.PAYLOAD_ENVS)}"
    ):
        p.pack(source, manifest)
    monkeypatch.undo()
    (source / "org--Model_config.json").write_bytes(b"{}")
    with pytest.raises(p.PrivateConfigError, match="differs from the reviewed file"):
        p.pack(source, manifest)


def test_a_payload_larger_than_one_secret_is_restored_from_its_parts(tmp_path, source, manifest, monkeypatch):
    monkeypatch.setattr(p, "MANIFEST", manifest)
    payload = p.pack(source, manifest)
    monkeypatch.setattr(p, "SECRET_LIMIT", len(payload) // 3 + 1)
    parts = p.split(payload)
    assert list(parts) == list(p.PAYLOAD_ENVS[:3])  # in the order of the secret names, first name first
    assert all(len(part) <= p.SECRET_LIMIT for part in parts.values())
    assert p.join(parts) == payload
    assert p.join({}) == ""  # no part at all is "no secret", not an error

    # The command writes one file per secret, and a restore reads the parts from the environment.
    assert p.main(["pack", str(source), "--split", str(tmp_path / "parts")]) == 0
    assert {path.name: path.read_text() for path in (tmp_path / "parts").iterdir()} == parts
    for name, part in parts.items():
        monkeypatch.setenv(name, part + "\n")  # a secret set from a file keeps its trailing newline
    target = tmp_path / "package" / "model_configs"
    target.parent.mkdir()
    assert p.main(["restore", "--require", "--directory", str(target)]) == 0
    assert {path.name: path.read_bytes() for path in target.iterdir()} == FILES

    # A part that is missing between two others is reported by name, not as an unreadable payload.
    with pytest.raises(p.PrivateConfigError, match=f"{p.PAYLOAD_ENVS[1]} is missing or empty"):
        p.join({name: part for name, part in parts.items() if name != p.PAYLOAD_ENVS[1]})
    monkeypatch.delenv(p.PAYLOAD_ENVS[1])
    assert p.main(["restore", "--directory", str(target)]) == 1


def test_a_restore_creates_the_directory_and_a_clean_removes_it(tmp_path, source, manifest):
    # Neither a checkout nor a wheel has the directory, because neither holds a configuration.
    package = tmp_path / "aisim_core"
    package.mkdir()
    target = package / "model_configs"
    written = p.restore(p.pack(source, manifest), target, manifest)
    assert {path.name for path in written} == set(FILES)
    assert p.clean(target, manifest) == sorted(written)
    assert not target.exists()
    with pytest.raises(p.PrivateConfigError, match="has no parent package"):
        p.restore(p.pack(source, manifest), tmp_path / "missing" / "model_configs", manifest)


@pytest.mark.parametrize(("arguments", "status"), [([], 0), (["--require"], 1)])
def test_a_job_without_the_secret_restores_nothing(tmp_path, monkeypatch, arguments, status):
    for name in p.PAYLOAD_ENVS:
        monkeypatch.delenv(name, raising=False)
    github_env = tmp_path / "github-env"
    monkeypatch.setenv("GITHUB_ENV", str(github_env))
    assert p.main(["restore", "--directory", str(tmp_path), "--github-env", *arguments]) == status
    assert not github_env.exists()  # the package keeps reading its own directory


def test_a_restore_points_the_following_steps_at_the_directory(tmp_path, source, manifest, monkeypatch):
    monkeypatch.setattr(p, "MANIFEST", manifest)
    monkeypatch.setenv(p.PAYLOAD_ENV, p.pack(source, manifest))
    github_env = tmp_path / "github-env"
    monkeypatch.setenv("GITHUB_ENV", str(github_env))
    target = tmp_path / "target"
    target.mkdir()
    assert p.main(["restore", "--directory", str(target), "--github-env"]) == 0
    assert github_env.read_text() == f"{p.CONFIG_DIRECTORY_ENV}={target.resolve()}\n"


def test_the_listed_files_are_not_tracked_bundled_or_committable():
    names = set(p.load_manifest())
    assert len(names) == 130
    assert json.loads((p.ROOT / "scripts/ci/bundled_configs.json").read_text())["files"] == []
    # Git ignores the whole directory, so a restore cannot end up in a commit by accident.
    directory = p.CONFIG_DIRECTORY.relative_to(p.ROOT).as_posix()
    assert f"/{directory}/" in (p.ROOT / ".gitignore").read_text().splitlines()
    tracked = subprocess.run(
        ["git", "ls-files", "--", directory], cwd=p.ROOT, capture_output=True, text=True, check=False
    )
    assert tracked.returncode != 0 or not tracked.stdout.strip()  # a source archive has no Git metadata
    # The wheel build leaves the directory out, so a restore cannot end up in a wheel either.
    maturin = tomllib.loads((p.ROOT / "python/aisim/pyproject.toml").read_text())["tool"]["maturin"]
    assert "**/aisim_core/model_configs/**" in maturin["exclude"]


def test_only_the_restore_step_of_a_listed_job_receives_the_secret():
    receiving: dict[str, set[str]] = {}
    for path in sorted((p.ROOT / ".github/workflows").glob("*.yml")):
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            outside_steps = {key: value for key, value in job.items() if key not in ("steps", "secrets")}
            assert p.PAYLOAD_ENV not in json.dumps(outside_steps), f"{path.name}: {name} exposes it to every step"
            for step in job.get("steps", []):
                if p.PAYLOAD_ENV not in json.dumps(step):
                    continue
                where = f"{path.name}: {name}: {step.get('name')}"
                secrets = {key for key, value in step["env"].items() if "secrets." in str(value)}
                assert secrets == set(p.PAYLOAD_ENVS), f"{where} holds another secret, or not every part"
                for part in p.PAYLOAD_ENVS:
                    assert step["env"][part] == f"${{{{ secrets.{part} }}}}", where
                assert "private_test_configs.py restore" in step["run"], where
                assert "uses" not in step, where
                receiving.setdefault(path.name, set()).add(name)
    assert receiving == RESTORING_JOBS


def test_a_job_that_tests_the_checkout_requires_the_payload_in_this_repository():
    """Without a configuration such a job skips its tests, or compares nothing, and passes."""
    for name in ("ci.yml", "prediction-regression-gate.yml", "performance.yml", "simulation-performance.yml"):
        workflow = yaml.safe_load((p.ROOT / ".github/workflows" / name).read_text())
        for job in RESTORING_JOBS[name]:
            restores = [step for step in workflow["jobs"][job]["steps"] if p.PAYLOAD_ENV in json.dumps(step)]
            assert len(restores) == 1, f"{name}: {job}"
            required = "${{ github.repository == 'ai-dynamo/aisim' && '--require' || '' }}"
            assert restores[0]["env"]["REQUIRE_PAYLOAD"] == required, f"{name}: {job}"
            assert restores[0]["run"].endswith("restore --github-env ${REQUIRE_PAYLOAD}"), f"{name}: {job}"


def test_a_job_that_evaluates_an_installed_wheel_never_replaces_the_wheel_s_files():
    for name in (
        "fpe-support-matrix.yml",
        "fpe-release-qualify.yml",
        "e2e-accuracy-branch.yml",
        "fpm-accuracy-branch.yml",
    ):
        workflow = yaml.safe_load((p.ROOT / ".github/workflows" / name).read_text())
        for job in RESTORING_JOBS[name]:
            restores = [step for step in workflow["jobs"][job]["steps"] if p.PAYLOAD_ENV in json.dumps(step)]
            assert len(restores) == 1, f"{name}: {job}"
            assert "--keep-existing --directory" in restores[0]["run"], f"{name}: {job}"
            assert "--github-env" not in restores[0]["run"], f"{name}: {job}"  # the wheel reads its own directory


def _fpe_generate_steps():
    workflow = yaml.safe_load((p.ROOT / ".github/workflows/fpe-support-matrix.yml").read_text())
    return workflow["jobs"]["generate"]["steps"]


def test_fpe_secrets_are_consumed_before_the_evaluated_wheel_can_run():
    steps = _fpe_generate_steps()
    restore_index = next(i for i, step in enumerate(steps) if p.PAYLOAD_ENV in json.dumps(step))
    # Before the restore, only trusted checkout and interpreter setup may run. Even wheel installation must wait:
    # installed .pth files can execute during subsequent Python startup, before any explicit package import.
    assert all(
        step.get("uses", "").startswith(("actions/checkout@", "actions/setup-python@"))
        for step in steps[:restore_index]
    )
    restore = steps[restore_index]
    assert restore["run"] == (
        "python -I -S scripts/ci/private_test_configs.py restore --keep-existing --directory "
        '"${RUNNER_TEMP}/fpe-model-configs"'
    )
    assert "if" not in restore  # no path-discovery step may import the wheel first
    assert all(p.PAYLOAD_ENV not in json.dumps(step) for step in steps[restore_index + 1 :])
    assert "--github-env" not in restore["run"]
    locate_index = next(i for i, step in enumerate(steps) if step.get("id") == "model-configs")
    copy_index = next(i for i, step in enumerate(steps) if "shutil.copyfile" in step.get("run", ""))
    probe_index = next(i for i, step in enumerate(steps) if "run_release_fpe.py probe" in step.get("run", ""))
    assert restore_index < locate_index < copy_index < probe_index


@pytest.mark.parametrize("staged", [False, True], ids=["no-secret", "restored"])
def test_fpe_staged_configs_fill_only_missing_wheel_files(tmp_path, staged):
    step = next(step for step in _fpe_generate_steps() if "shutil.copyfile" in step.get("run", ""))
    source = tmp_path / "fpe-model-configs"
    target = tmp_path / "aisim_core" / "model_configs"
    target.mkdir(parents=True)
    existing = target / "org--Model_config.json"
    existing.write_bytes(b"wheel's own config")
    if staged:
        source.mkdir()
        for name, data in FILES.items():
            (source / name).write_bytes(data)
    result = subprocess.run(
        [shutil.which("bash"), "-e", "-c", step["run"]],
        env={
            "PATH": str(Path(sys.executable).parent),
            "RUNNER_TEMP": str(tmp_path),
            "MODEL_CONFIG_DIRECTORY": str(target),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert existing.read_bytes() == b"wheel's own config"
    if staged:
        assert (target / "org--Model_hf_quant_config.json").read_bytes() == FILES["org--Model_hf_quant_config.json"]
    else:
        assert list(target.iterdir()) == [existing]
