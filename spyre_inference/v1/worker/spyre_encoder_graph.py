# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Upstream's vision encoder budget manager, with compiled graphs in place of CUDA graphs."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.distributed.parallel_state import get_tp_group, model_parallel_is_initialized
from vllm.logger import init_logger
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

from spyre_inference.custom_ops.utils import convert

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph

    from spyre_inference.models._vision_encoder import SpyreVisionEncoderMixin

logger = init_logger(__name__)


class SpyreEncoderGraphManager(EncoderCudaGraphManager):
    """Compiles the encoder at each token budget during warmup, then serves through it.

    Inherited from upstream: budget selection and user overrides, replay padding, and the
    per-item output split. Overridden: capture compiles the model's graphs at that budget's
    static shape, replay copies the inputs into host staging buffers, uploads them once and
    runs those graphs, and the manager counts as captured while those buffers are staged.
    Each budget is one tower compile at warmup and any other shape compiles mid-request, so
    it keeps vLLM 0.33's power-of-two budget grid. Where 0.34 replays a batch once at the
    budget that holds it all, a batch is split into the parts whose replays, timed at
    capture, cost the least, which also splits a batch 0.34 would run eagerly.
    """

    # Items per encoder call up to which the split searches every partition (3^n steps).
    EXACT_ITEMS = 8

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        dtype: torch.dtype,
        model: SpyreVisionEncoderMixin,
    ) -> None:
        cap = model.vision_max_items_per_call
        by_tokens = model.vision_items_limited_by_tokens
        if by_tokens and cap is None:
            raise ValueError(
                f"{type(model).__name__} sets vision_items_limited_by_tokens, which needs "
                "vision_max_items_per_call (e.g. SEGMENT_ITEMS for segment_buffer())."
            )
        # Upstream bounds items per call by the smallest budget for its per-item capture split,
        # which Spyre never does: an opted-in model hides the user's limit and applies it below.
        comp_config = vllm_config.compilation_config
        user_max_items = comp_config.encoder_cudagraph_max_vision_items_per_batch
        if by_tokens:
            comp_config.encoder_cudagraph_max_vision_items_per_batch = 0
        try:
            super().__init__(vllm_config, device, dtype, cast("SupportsEncoderCudaGraph", model))
        finally:
            comp_config.encoder_cudagraph_max_vision_items_per_batch = user_max_items
        # One graph set per budget: upstream's extra capture axes are not supported.
        if self._capture_axes:
            raise NotImplementedError("encoder capture_axes are not supported on Spyre.")
        # Tensor parallelism only: the encoder runs on the decoder's ranks.
        if self.use_dp:
            raise NotImplementedError(
                "mm_encoder_tp_mode='data' is not supported on Spyre; the vision "
                "encoder runs tensor-parallel with the decoder."
            )
        # Round every budget up so its patch count is a whole vision_patch_multiple.
        step = model.vision_patch_multiple // model.patches_per_token

        def aligned(budgets: list[int]) -> list[int]:
            return sorted({-(-b // step) * step if b > 0 else b for b in budgets})

        self.token_budgets = aligned(self.token_budgets)
        self.path_token_budgets = {p: aligned(b) for p, b in self.path_token_budgets.items()}
        logger.info("Vision encoder budgets: %s", self.path_token_budgets)
        # Fail at startup rather than compile mid-request when user budgets miss an item.
        largest_item = model.get_encoder_cudagraph_budget_range(vllm_config)[1]
        if self.token_budgets[-1] < largest_item:
            raise ValueError(
                f"largest encoder budget {self.token_budgets[-1]} is below the largest "
                f"item ({largest_item} tokens), which would then compile "
                "mid-request. Raise compilation_config.encoder_cudagraph_token_budgets."
            )
        if by_tokens:
            assert cap is not None
            self.max_batch_size = min(cap, user_max_items) if user_max_items > 0 else cap
            if (
                self.max_frames_per_batch
                and comp_config.encoder_cudagraph_max_frames_per_batch is None
            ):
                self.max_frames_per_batch = self.max_batch_size * self.config.max_frames_per_video
        # Otherwise respect a layout limit on items per encoder call when packing. Upstream
        # derived the frame limit from the wider item count, so it shrinks with it.
        elif cap is not None and cap < self.max_batch_size:
            self.max_batch_size = cap
            self.max_frames_per_batch = min(
                self.max_frames_per_batch, cap * self.config.max_frames_per_video
            )
        self._pack_tokens = model.vision_pack_tokens
        self._pack_budgets: dict[str, list[int]] = {}
        if self._pack_tokens is not None:
            for path, budgets in self.path_token_budgets.items():
                fit = self._path_fitting_budget(path, self._pack_tokens)
                self._pack_budgets[path] = (
                    budgets if fit is None else [b for b in budgets if b <= fit]
                )
        self._staging: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
        self._replay_cost: dict[str, dict[int, float]] = {}

    @staticmethod
    def _generate_budgets(min_budget: int, max_budget: int, cap: int | None = None) -> list[int]:
        """vLLM 0.33's power-of-two budgets from min_budget, plus max_budget. ``cap``
        (encoder_cudagraph_max_token_budget) is ignored: past it a batch would compile."""
        budgets: list[int] = []
        b = min_budget
        while b <= max_budget:
            budgets.append(b)
            b *= 2
        if not budgets or budgets[-1] < max_budget:
            budgets.append(max_budget)
        return budgets

    @classmethod
    def _item_multiple_budgets(cls, item_tokens: int, max_budget: int) -> list[int]:
        return cls._generate_budgets(item_tokens, max_budget)

    def _execute_local(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        """Each item above ``vision_pack_tokens`` runs alone."""
        pack = self._pack_tokens
        if pack is None:
            return self._execute_split(mm_kwargs)
        tokens = self._get_per_item_out_tokens(mm_kwargs)
        small = [i for i, t in enumerate(tokens) if t <= pack]
        budgets = self.path_token_budgets
        outputs: dict[int, torch.Tensor] = {}
        try:
            # Upstream reads path_token_budgets per call: the packed group sees only the
            # capped budgets, and a lone large item every budget.
            self.path_token_budgets = self._pack_budgets
            if len(small) == len(tokens):
                return self._execute_split(mm_kwargs)
            if small:
                group = self._select_items(mm_kwargs, small)[0]
                outputs.update(zip(small, self._execute_split(group), strict=True))
            self.path_token_budgets = budgets
            for i, t in enumerate(tokens):
                if t > pack:
                    (outputs[i],) = self._execute_split(self._select_items(mm_kwargs, [i])[0])
        finally:
            self.path_token_budgets = budgets
        return [outputs[i] for i in range(len(tokens))]

    def _execute_split(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor]:
        """Upstream's ``_execute_local`` per part of the cheapest partition by replay cost."""
        specs = self._get_item_specs(mm_kwargs)
        paths = list(self.path_token_budgets)
        need = [{p: spec.get_path_output_tokens(p) for p in paths} for spec in specs]
        parts = self._cheapest_parts(need)
        if parts is None or len(parts) == 1:
            return super()._execute_local(mm_kwargs)
        outputs: dict[int, torch.Tensor] = {}
        for part in parts:
            group = self._select_items(mm_kwargs, part)[0]
            outputs.update(zip(part, super()._execute_local(group), strict=True))
        return [outputs[i] for i in range(len(specs))]

    def _cheapest_parts(self, need: list[dict[str, int]]) -> list[list[int]] | None:
        """The partition with the least summed replay cost, every part within
        ``max_batch_size`` and each path's largest budget (past those upstream runs
        eagerly); ``None`` when no partition fits.

        Up to ``EXACT_ITEMS`` items it searches every partition (a DP over subsets);
        above, contiguous runs of the items sorted by size.
        """
        n = len(need)
        zero = dict.fromkeys(self.path_token_budgets, 0)
        # Every part holds the largest item: when its budget holds them all, one replay wins.
        fit = self._path_fitting_budget
        if (
            n <= 1
            or n <= self.max_batch_size
            and all(
                fit(p, sum(x[p] for x in need)) == fit(p, max(x[p] for x in need)) for p in zero
            )
        ):
            return [list(range(n))]
        if n <= self.EXACT_ITEMS:
            # cost[m]: one part holding the items of mask m; best[m]: the cheapest split of m.
            tokens = [zero] * (1 << n)
            cost: list[float | None] = [0.0] * (1 << n)
            for m in range(1, 1 << n):
                low = (m & -m).bit_length() - 1
                prev = tokens[m & (m - 1)]
                tokens[m] = {p: prev[p] + need[low][p] for p in prev}
                fits = m.bit_count() <= self.max_batch_size
                cost[m] = self._part_cost(tokens[m]) if fits else None
            best = [0.0] + [float("inf")] * ((1 << n) - 1)
            choice = [0] * (1 << n)
            for m in range(1, 1 << n):
                low, rest = m & -m, m & (m - 1)
                sub = rest
                while True:
                    part = sub | low
                    c = cost[part]
                    if c is not None and best[m ^ part] + c < best[m]:
                        best[m], choice[m] = best[m ^ part] + c, part
                    if not sub:
                        break
                    sub = (sub - 1) & rest
            m = (1 << n) - 1
            if best[m] == float("inf"):
                return None
            parts = []
            while m:
                parts.append([i for i in range(n) if choice[m] >> i & 1])
                m ^= choice[m]
            return parts
        order = sorted(range(n), key=lambda i: sum(need[i].values()))
        # best[j]: the cheapest split of order[:j]; cut[j]: where its last part starts.
        best = [0.0] + [float("inf")] * n
        cut = [0] * (n + 1)
        for j in range(1, n + 1):
            used = zero
            for i in range(j - 1, max(j - self.max_batch_size, 0) - 1, -1):
                used = {p: used[p] + need[order[i]][p] for p in used}
                c = self._part_cost(used)
                if c is None:
                    break
                if best[i] + c < best[j]:
                    best[j], cut[j] = best[i] + c, i
        if best[n] == float("inf"):
            return None
        parts = []
        while n:
            parts.append(sorted(order[cut[n] : n]))
            n = cut[n]
        return parts[::-1]

    def _part_cost(self, tokens: dict[str, int]) -> float | None:
        """Summed replay cost of one part's budgets; ``None`` past a path's largest."""
        cost = 0.0
        for path, t in tokens.items():
            budget = self._path_fitting_budget(path, t)
            if budget is None:
                return None
            if budget:
                # Uncaptured (unit tests): the budget's size; an unstaged budget can't replay.
                costs = self._replay_cost.get(path)
                cost += costs.get(budget, float("inf")) if costs else float(budget)
        return cost

    def capture(self, graph_pool: Any) -> None:
        super().capture(graph_pool)
        # The ranks replay together, so all split by rank 0's timings.
        if model_parallel_is_initialized():
            self._replay_cost = get_tp_group().broadcast_object(self._replay_cost)

    def _capture_budget_graph(
        self, token_budget: int, path: str = "default", axis_keys: tuple = ()
    ) -> None:
        """Compile the encoder at this budget, keeping its host buffers for replay."""
        values = self.model.prepare_encoder_cudagraph_capture_inputs(
            token_budget,
            self.max_batch_size,
            self.max_frames_per_batch,
            torch.device("cpu"),
            self.dtype,
            path,
        ).values
        t0 = time.time()
        with torch.inference_mode():
            self.model.encoder_cudagraph_forward(self._upload(values), path=path)
        compiled = time.time() - t0
        cost = self._time_replay(token_budget, values, path)
        logger.info(
            "Vision encoder budget %d compiled in %.1fs, replays in %.1fms.",
            token_budget,
            compiled,
            cost * 1e3,
        )
        self._replay_cost.setdefault(path, {})[token_budget] = cost
        self._staging.setdefault(path, {})[token_budget] = values

    def _time_replay(self, token_budget: int, values: dict[str, torch.Tensor], path: str) -> float:
        """The partition's cost model: the faster of two warm replays, in seconds."""
        times = []
        with torch.inference_mode():
            for _ in range(2):
                t0 = time.perf_counter()
                self.model.encoder_cudagraph_forward(self._upload(values), path=path)
                times.append(time.perf_counter() - t0)
        return min(times)

    def _run_budget_graph(
        self,
        mm_kwargs: dict[str, Any],
        token_budget: int,
        path: str = "default",
        axis_keys: tuple = (),
    ) -> torch.Tensor | None:
        """Run one packed batch through the budget's compiled graphs; ``None`` if uncompiled."""
        staging = self._staging.get(path, {}).get(token_budget)
        num_items = len(self._get_item_specs(mm_kwargs))
        if staging is None:
            self.graph_misses += num_items
            return None
        replay = self.model.prepare_encoder_cudagraph_replay_buffers(
            mm_kwargs, self.max_batch_size, self.max_frames_per_batch, path
        )
        for key, buf in staging.items():
            # The mixin validates replay buffers: every key is present and none is None.
            self.config.padding_logics[key](buf, cast(torch.Tensor, replay.values[key]))
        with torch.inference_mode():
            output = self.model.encoder_cudagraph_forward(self._upload(staging), path=path)
        self.graph_hits += num_items
        return output

    def is_captured(self) -> bool:
        # Captured once a budget is staged; upstream's check reads the CUDA graph pool,
        # which Spyre leaves None.
        return bool(self._staging)

    def clear(self) -> None:
        # The compiled graphs live on the model; only the staging buffers are dropped.
        super().clear()
        self._staging.clear()
        self._replay_cost.clear()

    def _upload(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Copy host buffers to the encoder's device."""
        return {key: convert(value, device=self.device) for key, value in values.items()}
