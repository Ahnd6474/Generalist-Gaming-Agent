"""Deterministic distributed batches bounded by padded token cost."""

from __future__ import annotations

import random


class TokenBudgetSampler:
    def __init__(
        self,
        lengths,
        max_examples=4,
        max_tokens=4096,
        world_size=1,
        rank=0,
        seed=0,
        window=256,
    ):
        self.lengths = [max(x) if isinstance(x, list) else int(x) for x in lengths]
        if not self.lengths or min(self.lengths) < 1:
            raise ValueError("Positive lengths required")
        if max_examples < 1 or max_tokens < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid token batch configuration")
        self.batch_size = max_examples
        self.max_tokens = max_tokens
        self.world_size = world_size
        self.rank = rank
        self.base_seed = seed or 0
        self.curr_seed = self.base_seed
        self.window = window
        self._cache = None
        self.padding_batches = 0

    def set_epoch(self, epoch):
        self.curr_seed = self.base_seed + epoch
        self._cache = None

    def plan(self):
        if self._cache is not None:
            return self._cache
        rng = random.Random(self.curr_seed)
        buckets = {}
        for index, length in enumerate(self.lengths):
            rounded = ((length + 63) // 64) * 64
            buckets.setdefault(rounded, []).append(index)
        batches = []
        for rounded, indices in sorted(buckets.items()):
            rng.shuffle(indices)
            count = min(self.batch_size, max(1, self.max_tokens // rounded))
            batches.extend(
                indices[i : i + count] for i in range(0, len(indices), count)
            )
        # Adjacent length-sorted batches form comparable-work DDP groups.
        groups = [
            batches[i : i + self.world_size]
            for i in range(0, len(batches), self.world_size)
        ]
        self.padding_batches = 0
        if len(groups[-1]) < self.world_size:
            self.padding_batches = self.world_size - len(groups[-1])
            groups[-1] += [list(groups[-1][-1]) for _ in range(self.padding_batches)]
        rng.shuffle(groups)
        self._cache = groups
        return groups

    def __iter__(self):
        for group in self.plan():
            yield group[self.rank]

    def __len__(self):
        return len(self.plan())


def install_token_budget_sampler():
    """Keep ms-swift DataLoaderShard and its skip/resume path; replace its sampler."""
    import os

    import torch.distributed as dist
    from swift.trainers.mixin import DataLoaderMixin

    original = DataLoaderMixin.get_train_dataloader.__globals__["BatchSamplerShard"]
    if getattr(original, "_gga_token_budget", False):
        return

    class Adapter(TokenBudgetSampler):
        _gga_token_budget = True

        def __init__(
            self,
            total_samples,
            batch_size,
            shuffle,
            drop_last,
            data_seed,
            tp_size=1,
            group_by_length=False,
            lengths=None,
        ):
            if (
                tp_size != 1
                or drop_last
                or not shuffle
                or not group_by_length
                or lengths is None
            ):
                raise ValueError(
                    "Token budget requires DP, all samples, shuffle and precomputed lengths"
                )
            super().__init__(
                lengths,
                batch_size,
                int(os.environ.get("GGA_TOKEN_BUDGET", "4096")),
                dist.get_world_size() if dist.is_initialized() else 1,
                dist.get_rank() if dist.is_initialized() else 0,
                data_seed or 0,
            )
            if len(self.lengths) != total_samples:
                raise ValueError("Length/source mismatch")

    DataLoaderMixin.get_train_dataloader.__globals__["BatchSamplerShard"] = Adapter
