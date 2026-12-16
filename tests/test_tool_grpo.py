"""Credit boundaries, group ties and real two-rank clipped GRPO regression."""

from __future__ import annotations

import multiprocessing
import tempfile
import unittest
from pathlib import Path

import torch

from tests.test_joint_distributed import samples, tiny
from training import ROOT
from training.distributed_context import (
    DistributedContext,
    ParallelStageError,
    optimizer_digest,
)
from training.joint_policy import parameter_digest
from training.tool_grpo_update import update_group_policy
from training.tool_ppo_credit import call_credit, group_advantages

PPO = {
    "clip_ratio": 0.2,
    "target_kl": 0.02,
    "epochs": 2,
    "minibatch_calls_per_rank": 1,
    "normalize_advantages": False,
    "advantage_epsilon": 1e-8,
}
REF = {"beta": 0.02, "mode": "penalty_only", "cache_memory_mib": 1}


def rank_worker(rank, root, mode):
    torch.set_num_threads(1)
    p = tiny()
    ss, _ = samples(p, rank, "normal")
    returns = [1.0 if rank == 0 else -1.0]
    weights = [1 / (2 * ss[0].tokens.numel())]
    if mode == "parity" and rank == 1:
        ss[0].old_logps -= 2
    if mode == "fault" and rank == 1:
        original = p.optimizer.step

        def fail(*a, **kw):
            original(*a, **kw)
            raise RuntimeError("injected GRPO optimizer fault")

        p.optimizer.step = fail
    config = dict(PPO)
    if mode == "early":
        config["target_kl"] = 1e-20
    if mode == "highref":
        p.reference.weights.copy_(
            torch.tensor([[5.0, -5.0], [-5.0, 5.0], [2.0, 2.0]], dtype=torch.float64)
        )
    initial = parameter_digest(p.model)
    opt = optimizer_digest(p.optimizer)
    ctx = DistributedContext(
        rank,
        2,
        gradient_backend="gloo",
        timeout_s=30,
        init_method="file://" + root + "/rendezvous",
    )
    result = {}
    try:
        result["update"] = update_group_policy(
            p, ss, returns, ctx, lr=2e-5, cfg=REF, ppo=config, sample_weights=weights
        )
    except ParallelStageError as exc:
        result["error"] = str(exc)
    finally:
        result.update(
            before=initial,
            after=parameter_digest(p.model),
            optimizer_before=opt,
            optimizer_after=optimizer_digest(p.optimizer),
            weights=p.model.state_dict(),
            baselines=p.baselines,
            version=p.version,
        )
        torch.save(result, Path(root) / ("rank" + str(rank) + ".pt"))
        ctx.close()


class CreditTests(unittest.TestCase):
    def test_equal_outcomes_do_not_prefer_cheaper_wait(self):
        r = group_advantages([0, 0, 0, 0], [-0.001, -0.004, -0.003, -0.002])
        self.assertFalse(r["informative"])
        self.assertEqual(r["advantages"], [0] * 4)

    def test_group_advantages_compare_four_candidates_and_center_rewards(self):
        r = group_advantages([0.1, 0.2, 0.3, 0.4], [0.099, 0.199, 0.299, 0.399])
        self.assertTrue(r["informative"])
        self.assertAlmostEqual(sum(r["advantages"]), 0)
        self.assertLess(r["advantages"][0], 0)
        self.assertGreater(r["advantages"][-1], 0)

    def test_api_cost_cannot_reverse_native_outcome_ordering(self):
        r = group_advantages([0.001, 0.002], [0.001, -0.008])
        self.assertLess(r["advantages"][0], r["advantages"][1])
        self.assertLessEqual(r["cost_cap"], 0.0001 + 1e-12)

    def test_new_read_and_deferred_yield_do_not_take_prior_control_score(self):
        def row(step, ids, source, tool, delta):
            return {
                "step": step,
                "sample_ids": ids,
                "action": {"tool": tool, "params": {}, "meta": {"source": source}},
                "execution": {"ok": True},
                "duration_s": 1,
                "elapsed_s": step,
                "score_delta": delta,
                "game_reward_valid": True,
                "trace": {
                    "events": [{"sample_id": i, "operation": "tool"} for i in ids]
                },
                "calls": [
                    {
                        "sample_id": i,
                        "role": "main",
                        "generated_token_ids": [1, 2],
                        "latency_s": 0.1,
                    }
                    for i in ids
                ],
            }

        rows = [
            row(0, [1], "delegating_agent", "press_key", 0.1),
            row(1, [2], "host_tool_duplicate_read_yield", "skip", 0.2),
            row(2, [3], "host_tool_object_yield", "skip", 0.3),
            row(3, [], "host_tool_object_action", "click", 0.4),
        ]
        ledger = call_credit(
            rows,
            {
                "gamma_per_second": 1,
                "call_cost": 0.01,
                "token_cost": 0,
                "time_cost": 0,
                "invalid_cost": 0.1,
            },
        )
        self.assertEqual(
            [r["effect_owner_sample_ids"] for r in ledger["intervals"]],
            [[1], [1], [1], [3]],
        )
        self.assertEqual(len(ledger["calls"]), 3)
        self.assertAlmostEqual(ledger["progress_sum"], 1)
        self.assertAlmostEqual(ledger["total_call_cost"], 0.03)
        self.assertAlmostEqual(ledger["calls"][1]["observed_progress_return"], 0.9)
        self.assertEqual(rows[0].get("effect_owner_sample_ids"), None)

    def test_unexecuted_call_gets_no_game_credit_or_preference_cost(self):
        row = {
            "step": 0,
            "sample_ids": [1],
            "action": {"tool": "skip", "meta": {}},
            "execution": {"ok": False},
            "duration_s": 0,
            "elapsed_s": 60,
            "score_delta": None,
            "game_reward_valid": False,
            "trace": {},
            "calls": [
                {
                    "sample_id": 1,
                    "role": "main",
                    "generated_token_ids": [1],
                    "latency_s": 2,
                }
            ],
        }
        ledger = call_credit(
            [row],
            {
                "gamma_per_second": 1,
                "call_cost": 1,
                "token_cost": 1,
                "time_cost": 1,
                "invalid_cost": 1,
            },
        )
        self.assertFalse(ledger["calls"][0]["executed_decision"])
        self.assertIsNone(ledger["calls"][0]["observed_progress_return"])
        self.assertEqual(ledger["total_call_cost"], 0)

    def test_invalid_direct_action_fallback_is_charged_to_last_call(self):
        row = {
            "step": 0,
            "sample_ids": [1],
            "action": {"tool": "skip", "meta": {"source": "delegating_fallback"}},
            "execution": {"ok": True},
            "duration_s": 1,
            "elapsed_s": 1,
            "score_delta": 0,
            "game_reward_valid": True,
            "trace": {
                "status": "fallback",
                "events": [{"sample_id": 1, "operation": "act"}],
            },
            "calls": [
                {
                    "sample_id": 1,
                    "role": "main",
                    "generated_token_ids": [1],
                    "latency_s": 0,
                }
            ],
        }
        cfg = {
            "gamma_per_second": 1,
            "call_cost": 0.01,
            "token_cost": 0,
            "time_cost": 0,
            "invalid_cost": 0.1,
        }
        ledger = call_credit([row], cfg)
        self.assertAlmostEqual(ledger["calls"][0]["own_cost"], 0.11)
        self.assertTrue(ledger["calls"][0]["eligible_for_update"])

    def test_delayed_lost_object_penalty_returns_to_original_request(self):
        cfg = {
            "gamma_per_second": 1,
            "call_cost": 0.01,
            "token_cost": 0,
            "time_cost": 0,
            "invalid_cost": 0.1,
        }
        base = {
            "execution": {"ok": True},
            "duration_s": 1,
            "elapsed_s": 1,
            "score_delta": 0,
            "game_reward_valid": True,
            "trace": {},
        }
        first = {
            **base,
            "step": 0,
            "sample_ids": [1],
            "action": {"tool": "skip", "meta": {"source": "host_tool_object_yield"}},
            "calls": [
                {
                    "sample_id": 1,
                    "role": "main",
                    "generated_token_ids": [1],
                    "latency_s": 0,
                }
            ],
        }
        lost = {
            **base,
            "step": 1,
            "sample_ids": [],
            "action": {"tool": "skip", "meta": {"source": "host_tool_object_lost"}},
            "calls": [],
        }
        ledger = call_credit([first, lost], cfg)
        self.assertEqual(len(ledger["calls"]), 1)
        self.assertAlmostEqual(ledger["calls"][0]["own_cost"], 0.11)
        self.assertAlmostEqual(ledger["calls"][0]["delayed_rejection_cost"], 0.1)
        self.assertEqual(ledger["intervals"][1]["deferred_owner_sample_ids"], [])


class ParallelGRPOTests(unittest.TestCase):
    def pair(self, mode):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as root:
            mp = multiprocessing.get_context("spawn")
            ps = [
                mp.Process(target=rank_worker, args=(rank, root, mode))
                for rank in range(2)
            ]
            for p in ps:
                p.start()
            try:
                for p in ps:
                    p.join(45)
                for p in ps:
                    self.assertEqual(p.exitcode, 0)
                return [
                    torch.load(
                        Path(root) / ("rank" + str(rank) + ".pt"), weights_only=True
                    )
                    for rank in range(2)
                ]
            finally:
                for p in ps:
                    if p.is_alive():
                        p.terminate()
                        p.join(5)

    def test_two_ranks_match_episode_balanced_serial_update(self):
        actual = self.pair("normal")
        p = tiny()
        ss = []
        rr = []
        weights = []
        for rank in range(2):
            a, _ = samples(p, rank, "normal")
            ss += a
            rr += [1 if rank == 0 else -1]
            weights += [1 / (2 * a[0].tokens.numel())]
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as root:
            ctx = DistributedContext(
                0, 1, gradient_backend="gloo", init_method="file://" + root + "/serial"
            )
            try:
                update_group_policy(
                    p,
                    ss,
                    rr,
                    ctx,
                    lr=2e-5,
                    cfg=REF,
                    ppo={**PPO, "minibatch_calls_per_rank": 2},
                    sample_weights=weights,
                )
            finally:
                ctx.close()
        for r in actual:
            self.assertNotIn("error", r)
            self.assertTrue(r["update"]["updated"])
            self.assertEqual(r["baselines"], {"main": 0.1, "coach": 0.2})
            for k, v in p.model.state_dict().items():
                self.assertTrue(
                    torch.allclose(v, r["weights"][k], atol=1e-12, rtol=1e-10)
                )
        self.assertEqual(actual[0]["after"], actual[1]["after"])
        self.assertEqual(actual[0]["optimizer_after"], actual[1]["optimizer_after"])

    def test_rollout_KL_stops_later_updates(self):
        for r in self.pair("early"):
            self.assertEqual(r["update"]["optimizer_steps"], 1)
            self.assertIsNotNone(r["update"]["early_stop"])

    def test_policy71_penalty_does_not_act_as_hard_KL_rejection(self):
        for r in self.pair("highref"):
            self.assertTrue(r["update"]["updated"])
            self.assertFalse(r["update"]["reference_hard_cap"])
            self.assertGreater(r["update"]["reference_kl_before"]["mean"], 0.02)

    def test_probability_mismatch_quarantines_both_ranks(self):
        for r in self.pair("parity"):
            self.assertFalse(r["update"]["updated"])
            self.assertEqual(r["before"], r["after"])
            self.assertEqual(r["optimizer_before"], r["optimizer_after"])

    def test_one_rank_failure_rolls_back_both_optimizers(self):
        for r in self.pair("fault"):
            self.assertIn("injected GRPO optimizer fault", r["error"])
            self.assertEqual(r["before"], r["after"])
            self.assertEqual(r["optimizer_before"], r["optimizer_after"])


if __name__ == "__main__":
    unittest.main()
