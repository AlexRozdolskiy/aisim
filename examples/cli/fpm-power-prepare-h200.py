# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the captured-arrival power example from the pinned profile."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import yaml

EXAMPLES = Path(__file__).resolve().parent
PROFILE_MANIFEST = (
    EXAMPLES.parents[1] / "python/aisim/src/aisim_core/systems/profiles/qwen3_32b_fpm/hf_dataset.json"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hardware", choices=("h200_sxm", "b200_sxm", "gb200"), default="h200_sxm")
    args = parser.parse_args()
    output = args.output.resolve()
    systems = output / "systems"
    manifest = json.loads(PROFILE_MANIFEST.read_text())
    profile = manifest["profiles"][f"{args.hardware}-vllm-fp8-tp2"]
    dataset = f"https://huggingface.co/datasets/{manifest['repo_id']}/resolve/{manifest['revision']}"
    for entry in profile["files"]:
        target = systems / entry["target"]
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{dataset}/{entry['path']}", timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Pinned profile checksum mismatch for {entry['path']}")
        target.write_bytes(data)
    profile_dir = systems / f"data/{args.hardware}/vllm/0.34.0"

    config = yaml.safe_load((EXAMPLES / "fpm-power-predict.yaml").read_text())
    config["engine"]["hardware"] = args.hardware
    model = config["engine"]["ais_perf_model"]
    model["systems_paths"] = [str(systems), "default"]
    model["estimator_config"]["fpm_interpolation"] = {
        "fpm_parquet_path": str(profile_dir / "fpm_forward_perf.parquet"),
    }
    gpu = args.hardware.removesuffix("_sxm")
    loads = json.loads((EXAMPLES / f"fpm-power-{gpu}-submit-ns.json").read_text())
    for concurrency, submit_times_ns in loads.items():
        name = f"{gpu}-c{concurrency}"
        trace = output / f"{name}.jsonl"
        with trace.open("w", encoding="utf-8") as stream:
            for index, submit_ns in enumerate(submit_times_ns):
                request_id = f"c{concurrency}-{index}"
                record = {
                    "request_id": request_id,
                    "session_id": request_id,
                    "timestamp": submit_ns / 1e6,
                    "input_length": 2048,
                    "output_length": 256,
                    "hash_ids": list(range(index * 128 + 1, index * 128 + 129)),
                }
                stream.write(json.dumps(record) + "\n")
        config["traffic"] = {
            "source": {"type": "trace", "format": "mooncake", "block_size": 16, "paths": [str(trace)]},
            "load": {"type": "trace_timestamps"},
        }
        (output / f"{name}.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


if __name__ == "__main__":
    main()
