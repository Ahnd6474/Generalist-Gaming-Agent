"""Real two-process tests: global normalization, consensus, rollback and idle ranks."""

from __future__ import annotations

import multiprocessing
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from training import ROOT
from training.distributed_context import (
    DistributedContext,
    ParallelStageError,
    optimizer_digest,
)
from training.joint_distributed import update_distributed
from training.joint_kl import update_policy_kl
from training.joint_policy import Sample, parameter_digest


class Reference:
    def __init__(self, p):
        self.p = p
        self.weights = p.model.weight.detach().clone()

    def distribution(self, s):
        return torch.nn.functional.linear(s.inputs["x"], self.weights).log_softmax(-1)

    def verify(self):
        assert not self.weights.requires_grad
        return {"frozen": True}

    def activate_default(self):
        self.p.model.eval()


def tiny():
    model = torch.nn.Linear(2, 3, bias=False, dtype=torch.float64)
    model.weight.data.copy_(
        torch.tensor([[0.2, 0.1], [0.1, 0.2], [0.0, 0.0]], dtype=torch.float64)
    )
    p = SimpleNamespace(
        torch=torch,
        model=model,
        version=4,
        baselines={"main": 0.1, "coach": 0.2},
        stats={"kl_reference": {"policy_version": 71}},
    )
    p.optimizer = torch.optim.AdamW(model.parameters(), lr=0.000321, weight_decay=0.0)
    p.reference = Reference(p)
    p.log_distribution = lambda s, training=True: model(s.inputs["x"]).log_softmax(-1)
    return p


def samples(p, rank, mode):
    if mode == "idle" and rank == 1:
        return [], []
    if rank == 0:
        x = torch.tensor([[1.0, 0.0], [0.2, 1.0]], dtype=torch.float64)
        if mode == "rankcap":
            x.zero_()
        role = "main"
        tokens = torch.tensor([0, 1])
        reward = 0.8
    else:
        x = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
        role = "main" if mode == "rankcap" else "coach"
        tokens = torch.tensor([2])
        reward = -0.2
    s = Sample(rank, p.version, role, {"x": x}, tokens, None)
    s.old_logps = p.log_distribution(s).gather(-1, tokens[:, None]).squeeze(-1).detach()
    return [s], [reward]


def child(rank, root, mode, target):
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    p = tiny()
    if mode == "reject":
        for v in p.model.parameters():
            v.grad = torch.zeros_like(v)
        p.optimizer.step()
        p.optimizer.zero_grad(set_to_none=True)
    ss, rr = samples(p, rank, mode)
    if mode == "parity" and rank == 1:
        ss[0].old_logps -= 2
    if mode == "stale" and rank == 1:
        ss[0].version -= 1
    if mode == "fault" and rank == 1:
        original = p.log_distribution

        def failing(s, training=True):
            if not training:
                raise RuntimeError("injected rank1 post-step failure")
            return original(s, training=training)

        p.log_distribution = failing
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
        cfg = {
            "beta": 0.02,
            "target_kl": target,
            "max_backtracks": 0 if mode == "rankcap" else 1,
            "backoff": 0.5,
        }
        if mode == "supervised":
            rr = [None] * len(ss)
            for s in ss:
                s.old_logps = None
        result["update"] = update_distributed(
            p,
            ss,
            rr,
            ctx,
            lr=2e-5,
            cfg=cfg,
            objective="supervised" if mode == "supervised" else "reinforce",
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
            rng_restored=torch.equal(rng, torch.get_rng_state()),
            grads_cleared=all(v.grad is None for v in p.model.parameters()),
            weights=p.model.state_dict(),
            optimizer=p.optimizer.state_dict(),
        )
        torch.save(result, Path(root) / f"rank{rank}.pt")
        ctx.close()


class ParallelTests(unittest.TestCase):
    def pair(self, mode="normal", target=0.02):
        (ROOT / ".tools").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as root:
            mp = multiprocessing.get_context("spawn")
            processes = [
                mp.Process(target=child, args=(rank, root, mode, target))
                for rank in range(2)
            ]
            for p in processes:
                p.start()
            try:
                for p in processes:
                    p.join(35)
                for p in processes:
                    self.assertEqual(p.exitcode, 0)
                return [
                    torch.load(Path(root) / f"rank{i}.pt", weights_only=True)
                    for i in range(2)
                ]
            finally:
                for p in processes:
                    if p.is_alive():
                        p.terminate()
                        p.join(5)

    def serial(self, mode):
        p = tiny()
        ss = []
        rr = []
        for rank in range(2):
            a, b = samples(p, rank, mode)
            ss += a
            rr += b
        if mode == "supervised":
            rr = [None] * len(ss)
            for s in ss:
                s.old_logps = None
        u = update_policy_kl(
            p,
            ss,
            rr,
            lr=2e-5,
            cfg={"beta": 0.02, "target_kl": 1.0, "max_backtracks": 1, "backoff": 0.5},
            objective="supervised" if mode == "supervised" else "reinforce",
        )
        return p, u

    def compare(self, mode):
        expected, u = self.serial(mode)
        results = self.pair(mode)
        for x in results:
            self.assertNotIn("error", x)
            self.assertTrue(x["update"]["updated"])
            self.assertEqual(x["version"], 5)
            for name, value in expected.model.state_dict().items():
                self.assertTrue(
                    torch.allclose(x["weights"][name], value, atol=1e-12, rtol=1e-10)
                )
            self.assertEqual(x["baselines"], expected.baselines)
            self.assertEqual(
                x["update"]["policy_response_tokens"], u["policy_response_tokens"]
            )
            self.assertAlmostEqual(x["update"]["loss"], u["loss"], places=12)
            self.assertTrue(x["grads_cleared"])
        self.assertEqual(results[0]["after"], results[1]["after"])
        self.assertEqual(results[0]["optimizer_after"], results[1]["optimizer_after"])
        return results

    def test_two_ranks_match_serial_concatenated_rollout_and_global_role_ema(self):
        x = self.compare("normal")
        self.assertEqual(x[0]["update"]["samples_per_rank"], [1, 1])
        self.assertEqual(x[0]["update"]["response_tokens"], 3)

    def test_idle_rank_has_zero_local_gradient_but_receives_global_update(self):
        x = self.compare("idle")
        self.assertEqual(x[0]["update"]["samples_per_rank"], [1, 0])

    def test_supervised_CE_matches_serial_and_does_not_change_RL_baselines(self):
        x = self.compare("supervised")
        self.assertEqual(x[0]["baselines"], {"main": 0.1, "coach": 0.2})
        self.assertEqual(x[0]["update"]["reward_samples"], 0)

    def test_one_rank_parity_failure_quarantines_entire_batch(self):
        for x in self.pair("parity"):
            self.assertNotIn("error", x)
            self.assertFalse(x["update"]["updated"])
            self.assertIn("quarantined", x["update"]["reason"])
            self.assertEqual(x["before"], x["after"])
            self.assertEqual(x["optimizer_before"], x["optimizer_after"])
            self.assertEqual(x["version"], 4)
            self.assertTrue(x["grads_cleared"])

    def test_one_rank_stale_rollout_is_rejected_everywhere_without_deadlock(self):
        for x in self.pair("stale"):
            self.assertIn("stale", x["error"])
            self.assertEqual(x["before"], x["after"])
            self.assertEqual(x["optimizer_before"], x["optimizer_after"])

    def test_all_rank_KL_rejection_restores_Adam_steps_baselines_and_rng(self):
        for x in self.pair("reject", target=1e-20):
            self.assertNotIn("error", x)
            self.assertFalse(x["update"]["updated"])
            self.assertTrue(x["update"]["rollback_verified"])
            self.assertEqual(x["before"], x["after"])
            self.assertEqual(x["optimizer_before"], x["optimizer_after"])
            self.assertEqual(x["version"], 4)
            self.assertTrue(x["rng_restored"])

    def test_post_step_fault_on_one_rank_rolls_back_both_without_hanging(self):
        for x in self.pair("fault"):
            self.assertIn("injected rank1", x["error"])
            self.assertEqual(x["before"], x["after"])
            self.assertEqual(x["optimizer_before"], x["optimizer_after"])
            self.assertEqual(x["version"], 4)
            self.assertTrue(x["rng_restored"])

    def test_local_role_KL_cannot_be_diluted_by_another_rank(self):
        _, probe = self.serial("rankcap")
        target = probe["kl_after"]["mean"] * 1.5
        for x in self.pair("rankcap", target):
            self.assertFalse(x["update"]["updated"])
            attempted = x["update"]["kl_attempts"][0]["kl"]
            self.assertLess(attempted["mean"], target)
            self.assertGreater(attempted["max_rank_role_mean"], target)
            self.assertEqual(x["before"], x["after"])


if __name__ == "__main__":
    unittest.main()
