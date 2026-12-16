"""PPO math and real two-process synchronization/early-stop/rollback tests."""

from __future__ import annotations

import math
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
from training.joint_ppo import clipped_loss, update_ppo, validate_ppo

PPO = {
    "clip_ratio": 0.2,
    "target_kl": 0.02,
    "epochs": 2,
    "minibatch_calls_per_rank": 1,
    "normalize_advantages": True,
    "advantage_epsilon": 1e-8,
}
REF = {"beta": 0.02, "mode": "penalty_only", "cache_memory_mib": 1}


def child(rank, root, mode):
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    p = tiny()
    if mode == "fault":
        # Rollback must restore existing Adam moments/step, not just empty state.
        for param in p.model.parameters():
            param.grad = torch.zeros_like(param)
        p.optimizer.step()
        p.optimizer.zero_grad(set_to_none=True)
    ss, rr = samples(p, rank, "idle" if mode == "idle" else "normal")
    cfg = dict(PPO)
    if mode == "early":
        cfg["target_kl"] = 1e-20
    if mode == "highref":
        p.reference.weights.copy_(
            torch.tensor([[5.0, -5.0], [-5.0, 5.0], [2.0, 2.0]], dtype=torch.float64)
        )
    if mode == "parity" and rank == 1:
        ss[0].old_logps -= 2.0
    if mode == "stale" and rank == 1:
        ss[0].version -= 1
    if mode == "CE":
        rr = [None] * len(ss)
        for s in ss:
            s.old_logps = None
    if mode == "fault" and rank == 1:
        original = p.optimizer.step

        def fail(*args, **kwargs):
            original(*args, **kwargs)
            raise RuntimeError("injected rank1 PPO optimizer failure")

        p.optimizer.step = fail
    before = parameter_digest(p.model)
    opt = optimizer_digest(p.optimizer)
    rng = torch.get_rng_state().clone()
    ctx = DistributedContext(
        rank,
        2,
        gradient_backend="gloo",
        timeout_s=20,
        init_method=f"file://{root}/rendezvous",
    )
    result = {}
    try:
        result["update"] = update_ppo(
            p,
            ss,
            rr,
            ctx,
            lr=2e-5,
            cfg=REF,
            ppo=cfg,
            objective="supervised" if mode == "CE" else "reinforce",
        )
    except ParallelStageError as exc:
        result["error"] = str(exc)
    finally:
        result.update(
            before=before,
            after=parameter_digest(p.model),
            optimizer_before=opt,
            optimizer_after=optimizer_digest(p.optimizer),
            version=p.version,
            baselines=p.baselines,
            weights=p.model.state_dict(),
            rng_restored=torch.equal(rng, torch.get_rng_state()),
            grads_cleared=all(v.grad is None for v in p.model.parameters()),
        )
        torch.save(result, Path(root) / f"rank{rank}.pt")
        ctx.close()


class PPOTests(unittest.TestCase):
    def pair(self, mode="normal"):
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as root:
            mp = multiprocessing.get_context("spawn")
            ps = [
                mp.Process(target=child, args=(rank, root, mode)) for rank in range(2)
            ]
            for p in ps:
                p.start()
            try:
                for p in ps:
                    p.join(35)
                for p in ps:
                    self.assertEqual(p.exitcode, 0)
                return [
                    torch.load(Path(root) / f"rank{i}.pt", weights_only=True)
                    for i in range(2)
                ]
            finally:
                for p in ps:
                    if p.is_alive():
                        p.terminate()
                        p.join(5)

    def test_clipping_both_advantage_signs_suppresses_improving_tail_gradient(self):
        x = torch.tensor(
            [math.log(1.5), math.log(0.5)], dtype=torch.float64, requires_grad=True
        )
        loss, _ratio = clipped_loss(
            x, torch.zeros(2), torch.tensor([1.0, -1.0]), 2, 0.2
        )
        self.assertAlmostEqual(float(loss.detach()), -0.2, places=7)
        loss.backward()
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_clipping_preserves_gradient_when_bad_actions_get_more_likely(self):
        x = torch.tensor(
            [math.log(0.5), math.log(1.5)], dtype=torch.float64, requires_grad=True
        )
        loss, _ = clipped_loss(x, torch.zeros(2), torch.tensor([1.0, -1.0]), 2, 0.2)
        loss.backward()
        self.assertLess(float(x.grad[0]), 0)
        self.assertGreater(float(x.grad[1]), 0)

    def test_multiple_epochs_match_serial_concatenated_minibatch_and_global_baselines(
        self,
    ):
        actual = self.pair()
        p = tiny()
        ss = []
        rr = []
        for rank in range(2):
            a, b = samples(p, rank, "normal")
            ss += a
            rr += b
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as root:
            ctx = DistributedContext(
                0, 1, gradient_backend="gloo", init_method=f"file://{root}/serial"
            )
            try:
                u = update_ppo(
                    p,
                    ss,
                    rr,
                    ctx,
                    lr=2e-5,
                    cfg=REF,
                    ppo={**PPO, "minibatch_calls_per_rank": 2},
                )
            finally:
                ctx.close()
        for x in actual:
            self.assertNotIn("error", x)
            self.assertEqual(x["update"]["optimizer_steps"], 2)
            self.assertEqual(x["update"]["epochs_completed"], 2)
            self.assertEqual(x["update"]["old_policy_version"], 4)
            self.assertEqual(x["version"], 5)
            self.assertEqual(x["baselines"], p.baselines)
            self.assertTrue(x["update"]["advantage_normalized"])
            for k, v in p.model.state_dict().items():
                self.assertTrue(
                    torch.allclose(x["weights"][k], v, atol=1e-12, rtol=1e-10)
                )
            self.assertAlmostEqual(
                x["update"]["kl_after"]["mean"], u["kl_after"]["mean"], places=12
            )
            self.assertTrue(x["grads_cleared"])
        self.assertEqual(actual[0]["after"], actual[1]["after"])
        self.assertEqual(actual[0]["optimizer_after"], actual[1]["optimizer_after"])

    def test_old_policy_target_stops_later_steps_and_keeps_completed_step(self):
        for x in self.pair("early"):
            u = x["update"]
            self.assertTrue(u["updated"])
            self.assertEqual(u["optimizer_steps"], 1)
            self.assertIsNotNone(u["early_stop"])
            self.assertGreater(u["kl_after"]["mean"], PPO["advantage_epsilon"] * 0)
            self.assertNotEqual(x["before"], x["after"])
            self.assertEqual(x["version"], 5)

    def test_reference_KL_above_old_threshold_does_not_reject_PPO(self):
        for x in self.pair("highref"):
            u = x["update"]
            self.assertTrue(u["updated"])
            self.assertFalse(u["reference_hard_cap"])
            self.assertGreater(u["reference_kl_before"]["mean"], 0.02)
            self.assertLess(u["kl_after"]["mean"], 0.02)

    def test_idle_rank_still_receives_identical_updates(self):
        results = self.pair("idle")
        for x in results:
            self.assertTrue(x["update"]["updated"])
            self.assertEqual(x["update"]["samples_per_rank"], [1, 0])
        self.assertEqual(results[0]["optimizer_after"], results[1]["optimizer_after"])

    def test_auxiliary_CE_has_no_game_rewards_and_preserves_role_baseline(self):
        for x in self.pair("CE"):
            u = x["update"]
            self.assertTrue(u["updated"])
            self.assertEqual(u["objective"], "supervised")
            self.assertEqual(u["reward_samples"], 0)
            self.assertEqual(u["optimizer_steps"], 1)
            self.assertEqual(x["baselines"], {"main": 0.1, "coach": 0.2})

    def test_parity_failure_quarantines_entire_batch_without_updates(self):
        for x in self.pair("parity"):
            self.assertFalse(x["update"]["updated"])
            self.assertIn("quarantined", x["update"]["reason"])
            self.assertEqual(x["before"], x["after"])
            self.assertEqual(x["optimizer_before"], x["optimizer_after"])

    def test_stale_rank_fails_both_without_hanging(self):
        for x in self.pair("stale"):
            self.assertIn("stale", x["error"])
            self.assertEqual(x["optimizer_before"], x["optimizer_after"])

    def test_one_rank_optimizer_fault_restores_both_entire_batches(self):
        for x in self.pair("fault"):
            self.assertIn("injected rank1", x["error"])
            self.assertEqual(x["before"], x["after"])
            self.assertEqual(x["optimizer_before"], x["optimizer_after"])
            self.assertEqual(x["version"], 4)
            self.assertTrue(x["rng_restored"])
            self.assertTrue(x["grads_cleared"])

    def test_invalid_PPO_hyperparameters_are_rejected(self):
        for k, v in [
            ("clip_ratio", 1.0),
            ("target_kl", float("nan")),
            ("epochs", 0),
            ("minibatch_calls_per_rank", 0),
            ("normalize_advantages", 1),
        ]:
            with self.assertRaises(ValueError):
                validate_ppo({**PPO, k: v})


if __name__ == "__main__":
    unittest.main()
