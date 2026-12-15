# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
SystemSpec — hardware system spec loaded from a per-system YAML file.

Subclasses ``dict`` so existing code that does ``spec["gpu"]["mem_bw"]`` or
``isinstance(spec, dict)`` keeps working. ``get_p2p_bandwidth`` is the only
added method, replacing ``PerfDatabase._get_p2p_bandwidth``.
"""

from __future__ import annotations

import yaml


class _HardwareLoader(yaml.SafeLoader):
    """Reject repeated explicit keys before expanding YAML merge defaults."""

    def __init__(self, stream):
        super().__init__(stream)
        self._checked_mappings = set()

    def flatten_mapping(self, node):
        # Merge sources may be visited again after their defaults are flattened.
        if id(node) in self._checked_mappings:
            return
        self._checked_mappings.add(id(node))
        seen = set()
        merge_key = object()
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:merge":
                value = merge_key
            elif key.tag == "tag:yaml.org,2002:value":
                value = "="
            else:
                value = self.construct_object(key)
            try:
                if value in seen:
                    raise ValueError(f"duplicate YAML key: {'<<' if value is merge_key else value!r}")
                seen.add(value)
            except TypeError as exc:
                raise ValueError("hardware YAML mapping keys must be scalar") from exc
        super().flatten_mapping(node)


def parse_system_spec_yaml(content: str | bytes) -> dict:
    """Read hardware YAML without silently discarding duplicate mapping keys."""
    return yaml.load(content, Loader=_HardwareLoader) or {}


class SystemSpec(dict):
    """Hardware system spec backed by the YAML dict.

    The dict is the single source of truth — there are no parallel structured
    attributes. Construct directly with ``SystemSpec(yaml_dict)``.
    """

    def get_p2p_bandwidth(self, num_gpus: int) -> float:
        """Return point-to-point bandwidth (bytes/s) based on topology.

        Three-tier selection:

        - ``num_gpus <= num_gpus_per_node``: ``intra_node_bw`` (NVLink within node)
        - ``num_gpus <= num_gpus_per_rack``: ``inter_node_bw`` (NVSwitch within rack)
        - ``num_gpus > num_gpus_per_rack``: ``inter_rack_bw`` (InfiniBand between racks),
          falling back to ``inter_node_bw`` when ``inter_rack_bw`` is unset.

        Raises ``KeyError`` for misconfigured specs that lack required keys —
        same loud-failure behavior as the original ``_get_p2p_bandwidth``.
        """
        node_spec = self["node"]
        num_gpus_per_node = node_spec["num_gpus_per_node"]
        num_gpus_per_rack = node_spec.get("num_gpus_per_rack", float("inf"))

        if num_gpus <= num_gpus_per_node:
            return node_spec["intra_node_bw"]
        if num_gpus <= num_gpus_per_rack:
            return node_spec["inter_node_bw"]
        return node_spec.get("inter_rack_bw", node_spec["inter_node_bw"])
