# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import aisim_core._native as _core
from aisim_core.sdk.operations.base import OpShellKit


class ContextNVSAModule(_core.ContextNVSAModule, OpShellKit):
    pass


class GenerationNVSAModule(_core.GenerationNVSAModule, OpShellKit):
    pass
