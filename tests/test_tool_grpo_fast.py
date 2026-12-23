"""Same data/trajectory weights under deterministic two-rank workload balance."""

from __future__ import annotations

import multiprocessing
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.test_joint_distributed import samples as tiny_samples
from tests.test_joint_distributed import tiny
from training import ROOT
from training import tool_grpo_fast as fast
from training.distributed_context import DistributedContext, ParallelStageError
from training.joint_policy import parameter_digest
from training.tool_grpo_update import update_group_policy

PPO = {
    "clip_ratio": 0.2,
    "target_kl": 0.02,
    "epochs": 1,
    "minibatch_calls_per_rank": 256,
    "normalize_advantages": False,
    "advantage_epsilon": 1e-8,
}
KL = {"beta": 0.02, "mode": "penalty_only", "cache_memory_mib": 1}


def data(p):
    ss = []
    for i, length in enumerate([100, 90, 80, 70]):
        rows, _ = tiny_samples(p, i % 2, "normal")
        s = rows[0]
        s.id = 10 + i
        s.inputs["x"] = s.inputs["x"] + 0.03 * i
        s.inputs["input_ids"] = torch.zeros((1, length), dtype=torch.long)
        s.old_logps = (
            p.log_distribution(s).gather(-1, s.tokens[:, None]).squeeze(-1).detach()
        )
        ss.append(s)
    return ss, [1.2, -0.7, 0.4, -0.9], [1 / (4 * s.tokens.numel()) for s in ss]


def worker(rank, root, mode):
    torch.set_num_threads(1)
    p = tiny()
    ss, rr, ww = data(p)
    ids = [0, 1, 2] if rank == 0 else [3]
    extra = {}
    if mode == "supervised":
        rr = [None] * len(ss)
        for sample in ss:
            sample.old_logps = None
        p.optimizer = torch.optim.AdamW(p.model.parameters(), lr=2e-6, weight_decay=0)
        extra = {"objective": "supervised", "teacher_mask": [True] * len(ids)}
    before = parameter_digest(p.model)
    if mode == "fault" and rank == 1:
        original = p.optimizer.step

        def fail(*a, **kw):
            original(*a, **kw)
            raise RuntimeError("injected balanced rank fault")

        p.optimizer.step = fail
    ctx = DistributedContext(
        rank,
        2,
        gradient_backend="gloo",
        timeout_s=30,
        init_method=f"file://{root}/rendezvous",
    )
    result = {}
    try:
        result["report"] = fast.update_group_policy_fast(
            p,
            [ss[i] for i in ids],
            [rr[i] for i in ids],
            ctx,
            lr=5e-7,
            cfg=KL,
            ppo=PPO,
            sample_weights=[ww[i] for i in ids],
            **extra,
        )
    except ParallelStageError as exc:
        result["error"] = str(exc)
    finally:
        result.update(
            weights=p.model.state_dict(),
            before=before,
            after=parameter_digest(p.model),
            optimizer=p.optimizer.state_dict(),
            version=p.version,
        )
        torch.save(result, Path(root) / f"rank{rank}.pt")
        ctx.close()


class FastTests(unittest.TestCase):
    def test_partition_and_count_bounds(self):
        for costs in [[], [9], [9, 8, 7, 6, 5], [1000, 5, 4, 3, 2, 1]]:
            bins, loads = fast.balanced_indices(costs, 2)
            self.assertEqual(
                sorted(i for b in bins for i in b), list(range(len(costs)))
            )
            self.assertLessEqual(max(map(len, bins)) - min(map(len, bins)), 1)
            self.assertEqual(sum(loads), sum(costs))
        for bad in [[0], [-1], [True], [1.5]]:
            with self.assertRaises(ValueError):
                fast.balanced_indices(bad, 2)

    def test_delegate_preserves_loss_settings(self):
        p = SimpleNamespace()
        cfg = dict(KL)
        ss, rr, ctx = object(), object(), object()

        def update(policy, s, r, c, **kw):
            self.assertEqual((policy, s, r, c), (p, ss, rr, ctx))
            self.assertEqual(kw["cfg"], {**cfg, "cache_memory_mib": 2048})
            self.assertIs(kw["ppo"], PPO)
            self.assertEqual(kw["sample_weights"], [0.125])
            return {"updated": True}

        with patch.object(fast, "update_group_policy", update):
            result = fast.update_group_policy_fast(
                p,
                ss,
                rr,
                ctx,
                execution={"balance": False},
                cfg=cfg,
                ppo=PPO,
                sample_weights=[0.125],
                teacher_mask=[True],
            )
        self.assertTrue(result["updated"])
        self.assertEqual(cfg, KL)

    def test_config_validates_before_loading_gpus(self):
        from training.tool_grpo_fast_config import execution_options

        self.assertIsNone(execution_options(None))
        options = execution_options({"engine": "balanced"})
        self.assertEqual(
            options,
            {"balance": True, "cache_memory_mib": 2048, "max_exchange_mib": 1024},
        )
        for config in [
            {},
            {"engine": "typo"},
            {"engine": "balanced", "balance": 1},
            {"engine": "balanced", "cache_memory_mib": 0},
            {"engine": "balanced", "unknown": True},
        ]:
            with self.assertRaises(ValueError):
                execution_options(config)

    def pair(self, mode):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as root:
            mp = multiprocessing.get_context("spawn")
            ps = [mp.Process(target=worker, args=(r, root, mode)) for r in [0, 1]]
            for p in ps:
                p.start()
            for p in ps:
                p.join(45)
                if p.is_alive():
                    p.terminate()
                    p.join()
                self.assertEqual(p.exitcode, 0)
            return [
                torch.load(Path(root) / f"rank{r}.pt", weights_only=True)
                for r in [0, 1]
            ]

    def test_two_ranks_match_same_full_minibatch(self):
        rows = self.pair("normal")
        p = tiny()
        ss, rr, ww = data(p)

        # One-rank collectives expose the same objective.
        class Serial:
            rank = 0
            world_size = 1

            def gather(self, v):
                return [v]

            def stage(self, n, fn, **kw):
                return fn(), []

            def same(self, n, v):
                return v

            def gradients(self, ps):
                pass

            def broadcast_gradients(self, ps):
                pass

            def broadcast(self, v):
                return v

            def kl_stats(self, stats):
                if not stats.counts:
                    return {
                        "mean": 0.0,
                        "by_role": {},
                        "max_role_mean": 0.0,
                        "max_token": 0.0,
                        "tokens": 0,
                    }
                return stats.result()

        result = update_group_policy(
            p, ss, rr, Serial(), lr=5e-7, cfg=KL, ppo=PPO, sample_weights=ww
        )
        self.assertTrue(result["updated"])
        for row in rows:
            for name, v in p.model.state_dict().items():
                torch.testing.assert_close(
                    row["weights"][name], v, rtol=1e-12, atol=1e-12
                )
            report = row["report"]
            self.assertEqual(report["execution"]["source_counts"], [3, 1])
            self.assertEqual(report["execution"]["assigned_counts"], [2, 2])
            keys = [
                (x["source_rank"], x["source_index"])
                for b in report["execution"]["assignment"]
                for x in b
            ]
            self.assertEqual(len(set(keys)), 4)

    def test_supervised_successes_are_not_fabricated_ppo_samples(self):
        rows = self.pair("supervised")
        self.assertEqual(rows[0]["after"], rows[1]["after"])
        for row in rows:
            self.assertNotEqual(row["before"], row["after"])
            self.assertTrue(row["report"]["updated"])
            self.assertEqual(row["report"]["objective"], "supervised")
            self.assertEqual(row["report"]["reward_samples"], 0)
            self.assertEqual(row["report"]["supervised_samples"], 4)
            self.assertEqual(row["report"]["epochs_completed"], 1)
            self.assertEqual(len(row["optimizer"]["state"]), 1)

    def test_rank_fault_rolls_back_after_reassignment(self):
        for row in self.pair("fault"):
            self.assertIn("injected balanced rank fault", row["error"])
            self.assertEqual(row["before"], row["after"])
            self.assertEqual(row["optimizer"]["state"], {})


if __name__ == "__main__":
    unittest.main()
