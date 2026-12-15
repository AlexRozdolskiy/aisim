# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native imports explain missing builds while public CLI metadata stays usable."""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


def test_a_missing_compiled_extension_names_the_install_fix():
    program = "import sys; sys.modules['aisim._runtime'] = None; import aisim_core._native"
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)

    assert result.returncode != 0
    last = result.stderr.strip().splitlines()[-1]
    assert last.startswith("ImportError: AISim's compiled extension aisim._runtime cannot be imported.")
    assert "docs/getting-started/installation.md#use-current-source" in last


@pytest.mark.parametrize("argument", ["--help", "--version"])
def test_public_cli_metadata_needs_no_compiled_extension(argument):
    program = (
        "import sys; sys.modules['aisim._runtime'] = None; "
        "from aisim.supervision import main; raise SystemExit(main(sys.argv[1:]))"
    )
    result = subprocess.run([sys.executable, "-c", program, argument], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    if argument == "--help":
        assert "usage:" in result.stdout
    else:
        assert result.stdout.startswith("aisim ")
    assert "compiled extension" not in result.stderr
