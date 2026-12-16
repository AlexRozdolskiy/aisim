# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "python" / "aisim"
CHECK_COPYRIGHT = ROOT / "scripts/ci/check_copyright.py"

ROOT_ONLY_GOVERNANCE_FILES = (
    "AGENTS.md",
    "CODEOWNERS",
    "CODE_OF_CONDUCT.md",
    "CONTRIBUTING.md",
    "CONTRIBUTORS.md",
    "DEVELOPMENT.md",
    "SECURITY.md",
)
PACKAGED_LEGAL_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")
PACKAGED_README_ROOT_LINKS = (
    "DEVELOPMENT.md",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
)


@pytest.fixture
def checker():
    spec = importlib.util.spec_from_file_location("check_copyright", CHECK_COPYRIGHT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name",
    [
        "app.js",
        "runtime.pyi",
        "index.html",
        "page.htm",
        "styles.css",
        "theme.scss",
        "requirements.in",
        "simulation_dynamo_requirements.in",
    ],
)
def test_header_policy_covers_scripts_web_assets_and_requirements(checker, tmp_path, name):
    path = tmp_path / name
    path.write_text("source\n")

    assert checker.is_source(path)


@pytest.mark.parametrize("name", ["image.sha256", "benchmark.log", "fixture.in"])
def test_header_policy_leaves_data_files_out_of_scope(checker, tmp_path, name):
    path = tmp_path / name
    path.write_text("sample data\n")
    assert not checker.is_source(path)


def test_source_detection_covers_extensionless_shebang_script(checker, tmp_path):
    path = tmp_path / "ibstat"
    path.write_text("#!/usr/bin/env bash\n")

    assert checker.is_source(path)


def test_hash_stamped_patch_is_not_rewritten_as_owned_source(checker, tmp_path):
    path = tmp_path / "upstream.patch"
    path.write_text("diff --git a/a b/a\n")

    assert not checker.is_source(path)


@pytest.mark.parametrize(
    "line",
    [
        "# SPDX-License-Identifier: Apache-2.0",
        "// SPDX-License-Identifier: Apache-2.0",
        "/* SPDX-License-Identifier: Apache-2.0 */",
        "/** SPDX-License-Identifier: Apache-2.0 */",
        "* SPDX-License-Identifier: Apache-2.0",
        "* SPDX-License-Identifier: Apache-2.0 */",
        "SPDX-License-Identifier: Apache-2.0",
        "<!-- SPDX-License-Identifier: Apache-2.0 -->",
    ],
)
def test_apache_spdx_identifier_accepts_complete_tag_lines(checker, line):
    assert checker.has_required_license_identifier(f"{line}\n")


@pytest.mark.parametrize(
    "line",
    [
        "{# SPDX-License-Identifier: Apache-2.0 -#}",
        "{# SPDX-License-Identifier: Apache-2.0 #}",
        "SPDX-License-Identifier: Apache-2.0 -#}",
        "SPDX-License-Identifier: MIT",
        "/* SPDX-License-Identifier: Apache-2.0",
        "/** SPDX-License-Identifier: Apache-2.0",
        "<!-- SPDX-License-Identifier: Apache-2.0",
        "SPDX-License-Identifier: Apache-2.0 */",
        "SPDX-License-Identifier: Apache-2.0 -->",
        "/* SPDX-License-Identifier: Apache-2.0 -->",
        "<!-- SPDX-License-Identifier: Apache-2.0 */",
    ],
)
def test_apache_spdx_identifier_rejects_malformed_or_wrong_expressions(checker, line):
    assert not checker.has_required_license_identifier(f"{line}\n")


COPYRIGHT = "SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
LICENSE = "SPDX-License-Identifier: Apache-2.0"


@pytest.mark.parametrize(("prefix", "name"), [("#", "file.py"), ("//", "file.rs")])
def test_modified_file_preserves_upstream_and_uses_standard_nvidia_header(checker, prefix, name):
    head = (
        f"{prefix} SPDX-FileCopyrightText: Copyright upstream contributors\n"
        f"{prefix} {COPYRIGHT}\n{prefix} {LICENSE}\n"
        f"{prefix} Modified by NVIDIA.\n"
    )
    assert checker.has_required_header(Path(name), head)
    assert not checker.has_required_header(Path(name), head.replace(": Copyright (c)", ": Modifications Copyright (c)"))


@pytest.mark.parametrize("years", ["2026", "2025-2026"])
def test_copyright_requires_complete_tag(checker, years):
    line = COPYRIGHT.replace("2025-2026", years)
    assert checker.COPYRIGHT_MARKER.search(f"# {line}\n")
    assert not checker.COPYRIGHT_MARKER.search(f"# {line} extra\n")
    assert not checker.COPYRIGHT_MARKER.search(f"# Example: {line}\n")


@pytest.mark.parametrize(
    ("name", "header"),
    [
        ("page.html", f"<!DOCTYPE html>\n<!--\n{COPYRIGHT}\n{LICENSE}\n-->"),
        ("section.htm", f"<!-- {COPYRIGHT}\n    {LICENSE} -->"),
        ("page.css", f"/* {COPYRIGHT} */\n/* {LICENSE} */"),
        ("theme.scss", f"/* {COPYRIGHT}\n * {LICENSE} */"),
    ],
)
def test_web_headers_must_be_in_leading_comments(checker, name, header):
    path = Path(name)
    assert checker.has_required_header(path, header)
    assert not checker.has_required_header(path, header.replace(COPYRIGHT, ""))
    assert not checker.has_required_header(path, header.replace(LICENSE, ""))
    assert not checker.has_required_header(path, f"{COPYRIGHT}\n{LICENSE}\n")
    assert not checker.has_required_header(path, "body {}\n" + header)
    assert not checker.has_required_header(path, header[:-1])


@pytest.mark.parametrize("name", ROOT_ONLY_GOVERNANCE_FILES)
def test_repository_governance_file_lives_only_at_root(name):
    assert (ROOT / name).is_file()
    assert not (PACKAGE_ROOT / name).exists()


@pytest.mark.parametrize("package", [PACKAGE_ROOT, ROOT / "crates" / "core"])
@pytest.mark.parametrize("name", PACKAGED_LEGAL_FILES)
def test_packaged_legal_file_matches_root(package, name):
    canonical = ROOT / name
    packaged = package / name

    assert canonical.is_file()
    assert packaged.is_file()
    assert packaged.read_bytes() == canonical.read_bytes()


@pytest.mark.parametrize("name", PACKAGED_README_ROOT_LINKS)
def test_packaged_readme_links_root_governance_to_github(name):
    readme = (PACKAGE_ROOT / "README.md").read_text()

    assert f"https://github.com/ai-dynamo/aisim/blob/main/{name}" in readme


def test_pinned_vendor_files_keep_upstream_license(checker):
    assert checker.invalid_vendored_files(ROOT) == []


@pytest.mark.parametrize("fault", ["modified_source", "missing_source", "modified_license", "missing_license"])
def test_vendor_integrity_fails_closed(checker, tmp_path, fault):
    for name in checker.VENDORED_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    name = "pages/fpm-accuracy/assets/" + ("PLOTLY-LICENSE.txt" if "license" in fault else "plotly.min.js")
    path = tmp_path / name
    if fault.startswith("modified"):
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        path.unlink()
    assert checker.invalid_vendored_files(tmp_path) == [name]
