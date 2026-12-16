# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dict-backed engine for smoke runs and tests; follows LMCache's chunked prefix contract."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class _Request:
    tokens: list[int]
    prompt_len: int
    length: int = 0
    keys: list[int] = field(default_factory=list)
    hit: int | None = None
    computed: int = 0
    saved: int = 0


class FakeEngine:
    logical_g2_bytes = 0
    pids = ()

    def __init__(self, chunk_size: int):
        self.setup: dict = {}
        self._chunk = chunk_size
        self._store: set[int] = set()
        self._requests: dict[str, _Request] = {}
        self._step: list[tuple[str, _Request]] = []

    def request(self, request_id: str, tokens: list[int]) -> None:
        self._requests[request_id] = _Request(tokens, len(tokens))
        self._extend(self._requests[request_id], len(tokens))

    def _extend(self, request: _Request, length: int) -> None:
        """Track generated length, but key only the prompt tokens whose identity is known."""
        request.length = length
        for end in range((len(request.keys) + 1) * self._chunk, len(request.tokens) + 1, self._chunk):
            previous = request.keys[-1] if request.keys else 0
            request.keys.append(hash((previous, tuple(request.tokens[end - self._chunk : end]))))

    def lookup(self, request_id: str, local: int, length: int) -> tuple[int, int]:
        request = self._requests[request_id]
        if request.hit is None:
            # Like LMCache, the hit found by the first lookup stands until admission.
            self._extend(request, length)
            request.hit = 0
            for key in request.keys:
                if key not in self._store:
                    break
                request.hit += self._chunk
        return self._external(request, local), request.hit

    def _external(self, request: _Request, local: int) -> int:
        # A full hit leaves the last token to compute, as vLLM needs its logits.
        return max(request.hit - local - (request.hit == request.length), 0)

    def start_load(self, step: dict) -> tuple[float, dict[str, int]]:
        self._finish(step["finished"])
        loaded = {}
        self._step = []
        for entry in step["new"] + step["resumed"]:
            request = self._requests[entry["id"]]
            request.hit = request.hit or 0
            if entry["external"] not in (0, self._external(request, entry["local"])):
                raise ValueError(f"request {entry['id']}: external {entry['external']} does not match the lookup")
            if entry["external"]:
                # Loads are chunk-aligned, so they re-read the chunk that straddles the local hit.
                loaded[entry["id"]] = request.hit - entry["local"] // self._chunk * self._chunk
            request.saved = request.hit
            request.computed = entry["local"] + entry["external"] + entry["scheduled"]
            request.hit = None
            self._step.append((entry["id"], request))
        for entry in step["running"]:
            request = self._requests[entry["id"]]
            if entry["computed"] != request.computed:
                raise ValueError(f"request {entry['id']}: computed {entry['computed']} does not continue the last step")
            request.computed += entry["scheduled"]
            self._step.append((entry["id"], request))
        self.step_transfers = bool(loaded) or any(self._save_end(request) > request.saved for _, request in self._step)
        return 0.0, loaded

    def _save_end(self, request: _Request) -> int:
        # Like LMCache, only chunks of prompt tokens are saved.
        return min(request.computed, request.prompt_len) // self._chunk * self._chunk

    def wait_for_save(self) -> tuple[float, dict[str, int]]:
        saved = {}
        for request_id, request in self._step:
            end = self._save_end(request)
            if end <= request.saved:
                continue
            self._store.update(request.keys[request.saved // self._chunk : end // self._chunk])
            saved[request_id] = end - request.saved
            request.saved = end
        return 0.0, saved

    def close(self, finished: list[str]) -> dict:
        return {"stored_chunks": len(self._store)}

    def _finish(self, finished: list[str]) -> None:
        for request_id in finished:
            del self._requests[request_id]
