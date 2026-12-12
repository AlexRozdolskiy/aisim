# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Progress callbacks for transport accounting across supported Hub versions."""

from types import SimpleNamespace

import pytest


@pytest.fixture(params=["callback", "hub-reporter"])
def report_xet_progress(request):
    """Always exercise the callbacks; also check Hub's reporter when available."""
    reporter_class = None
    if request.param == "hub-reporter":
        reporting = pytest.importorskip("huggingface_hub.utils._xet_progress_reporting")
        reporter_class = getattr(reporting, "XetDownloadProgressReporter", None)
        if reporter_class is None:
            pytest.skip("installed huggingface_hub does not provide XetDownloadProgressReporter")

    def report(tqdm_class, *, reconstructed_bytes, network_bytes):
        if reporter_class is None:
            with tqdm_class(total=reconstructed_bytes, disable=True) as progress:
                progress.update(reconstructed_bytes)
                progress.update_transfer(network_bytes)
        else:
            with reporter_class(
                reconstruction_desc="Reconstructing",
                total=reconstructed_bytes,
                log_level=100,
                name="test.xet",
                tqdm_class=tqdm_class,
            ) as reporter:
                reporter.update_progress(
                    SimpleNamespace(
                        total_bytes_completed=reconstructed_bytes,
                        total_transfer_bytes_completed=network_bytes,
                        total_bytes_completion_rate=reconstructed_bytes,
                        total_transfer_bytes_completion_rate=network_bytes,
                        total_bytes=reconstructed_bytes,
                    )
                )

    return report
