"""Adversarial reward loops, execution ownership and hybrid objective tests."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.prepare_delta_ppo import configuration
from training.action_delta import (
    RewardIntegrityError,
    credit,
    distance,
    events,
    options,
    targets,
)


def reading(value=0, state="playing", **details):
    return {"state": state, "value": value, "metric_valid": True, "details": details}


def row(i, a, b, ids=None, tool="press_key", source="delegating_agent", trace=None):
    ids = ids if ids is not None else [i]
    return {
        "step": i,
        "elapsed_s": i * 2,
        "duration_s": 2,
        "reading_before": a,
        "reading_after": b,
        "action": {
            "tool": tool,
            "params": {"key": "ArrowRight"},
            "meta": {"source": source},
        },
        "execution": {"ok": True},
        "sample_ids": ids,
        "trace": trace or {},
    }


def call_ledger(ids):
    return {
        "calls": [
            {"sample_id": i, "eligible_for_update": True, "own_cost": 0.001}
            for i in ids
        ]
    }


def maze(pos, key=None, moves=0):
    # 2x2: top horizontal corridor, then down on right; isolated bottom-left.
    return reading(
        moves=moves,
        won=False,
        private_delta={
            "grid": [[13, 3], [15, 14]],
            "player": pos,
            "exit": [1, 1],
            "key": key,
        },
    )


class DeltaTests(unittest.TestCase):
    def test_delta_rollout_stops_on_native_terminal_during_inference(self):
        import torch

        from tests.test_aligned_rollout import FakeClock, FakeGame, ScriptAgent, config
        from training import ROOT, delta_telemetry, tool_ppo_rollout

        class NativeTerminalGame(FakeGame):
            def get_score(self):
                value = super().get_score()
                self.reading["details"] = {"lives": 8}
                if self.start_at is not None and self.now >= 3:
                    self.reading.update(state="terminal", metric_valid=True, value=10)
                    self.reading["details"] = {"lives": 0}
                    self.best_value = 10
                    return 0.1
                return value

        class Agent(ScriptAgent):
            finalization_observation = None

            def step(self, obs, tools):
                action = super().step(obs, tools)
                for c in self.backend.calls:
                    c.update(generated_token_ids=[1], latency_s=0.1)
                return action

        cfg = config()
        cfg.update(delta_ppo={}, heldout_games=["asteroid_capitalist"])
        p = SimpleNamespace(torch=torch, calls=[], samples=[], version=1417)
        definition = SimpleNamespace(
            spec=SimpleNamespace(
                id="asteroid_capitalist",
                scoring={"reference": 100, "floor": 0, "direction": "maximize"},
            ),
            reader=None,
        )
        ScriptAgent.late = 0
        with (
            tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp,
            patch.object(tool_ppo_rollout, "Game", NativeTerminalGame),
            patch.object(
                tool_ppo_rollout,
                "TrainingBrowser",
                lambda game, seed: FakeClock(FakeGame.last),
            ),
            patch.object(tool_ppo_rollout, "get_game", return_value=definition),
            patch.object(tool_ppo_rollout, "MotorDelegatingAgent", Agent),
            patch.object(delta_telemetry, "instrument_delta", side_effect=lambda x: x),
            patch.object(
                delta_telemetry,
                "DeltaTrainingBrowser",
                side_effect=lambda game, seed: FakeClock(FakeGame.last),
            ),
        ):
            out, _, _ = tool_ppo_rollout.play_aligned_episode(
                p,
                Path(tmp),
                cfg,
                game_id="asteroid_capitalist",
                seed=914001,
                label="native-terminal",
                learn=False,
            )
            rows = [
                json.loads(l)
                for l in (Path(tmp) / "native-terminal/transitions.jsonl")
                .read_text()
                .splitlines()
            ]
        self.assertEqual(len(FakeGame.last.actions), 1)
        self.assertEqual(
            rows[-1]["execution"]["error"], "episode-ended-before-execution"
        )
        self.assertTrue(out["native_terminal"])
        self.assertTrue(out["delta_ppo"]["valid"])

    def test_terminal_between_pre_read_and_dispatch_credits_old_control(self):
        import torch

        from tests.test_aligned_rollout import FakeClock, FakeGame, ScriptAgent, config
        from training import ROOT, delta_telemetry, tool_ppo_rollout

        class RaceGame(FakeGame):
            blocked = False

            def get_score(self):
                value = super().get_score()
                self.reading["details"] = {
                    "lives": 8,
                    "__delta_input_accepted": len(self.actions),
                    "__delta_input_blocked": int(self.blocked),
                }
                if self.blocked:
                    self.reading.update(state="terminal", metric_valid=True, value=10)
                    self.reading["details"]["lives"] = 0
                    self.best_value = 10
                    return 0.1
                return value

            def handle_tool(self, tool, params):
                if self.actions:
                    self.blocked = True
                    return {"ok": True, "frame": round(self.now * 20)}
                return super().handle_tool(tool, params)

        class Agent(ScriptAgent):
            finalization_observation = None

            def step(self, obs, tools):
                action = super().step(obs, tools)
                for c in self.backend.calls:
                    c.update(generated_token_ids=[1], latency_s=0.1)
                return action

        cfg = config()
        cfg.update(delta_ppo={}, heldout_games=["asteroid_capitalist"])
        p = SimpleNamespace(torch=torch, calls=[], samples=[], version=1417)
        definition = SimpleNamespace(
            spec=SimpleNamespace(
                id="asteroid_capitalist",
                scoring={"reference": 100, "floor": 0, "direction": "maximize"},
            ),
            reader=None,
        )
        ScriptAgent.late = 0
        with (
            tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp,
            patch.object(tool_ppo_rollout, "Game", RaceGame),
            patch.object(tool_ppo_rollout, "get_game", return_value=definition),
            patch.object(tool_ppo_rollout, "MotorDelegatingAgent", Agent),
            patch.object(delta_telemetry, "instrument_delta", side_effect=lambda x: x),
            patch.object(
                delta_telemetry,
                "DeltaTrainingBrowser",
                side_effect=lambda game, seed: FakeClock(FakeGame.last),
            ),
        ):
            out, _, _ = tool_ppo_rollout.play_aligned_episode(
                p,
                Path(tmp),
                cfg,
                game_id="asteroid_capitalist",
                seed=914001,
                label="race",
                learn=False,
            )
            ledger = json.loads((Path(tmp) / "race/delta-credit.json").read_text())
        self.assertTrue(out["delta_ppo"]["valid"])
        self.assertEqual(out["eligible_sample_ids"], [1])
        self.assertEqual(set(ledger["samples"]), {"1"})
        self.assertEqual(ledger["intervals"][-2]["effect_owner_sample_ids"], [1])
        self.assertFalse(ledger["intervals"][-1]["valid"])
        self.assertAlmostEqual(ledger["samples"]["1"]["partial_return"], -0.1)

    def test_abandoned_object_request_gets_no_unrelated_effect_credit(self):
        rows = [
            row(0, {}, {}, tool="skip", source="host_tool_object_yield"),
            row(1, {}, {}, ids=[], tool="skip", source="host_tool_object_lost"),
            row(2, {}, {}),
        ]
        es = [{"valid": True, "reward": v, "components": {}} for v in [0, 0, 0.5]]
        result = credit(rows, es, call_ledger([0, 2]), {})
        self.assertIsNone(result["samples"]["0"]["anchor"])
        self.assertEqual(result["samples"]["0"]["partial_return"], 0)
        self.assertEqual(result["intervals"][2]["effect_owner_sample_ids"], [2])

    def test_real_clipped_ppo_optimizer_accepts_call_specific_mixed_advantages(self):
        from tests.test_joint_distributed import samples, tiny
        from tests.test_tool_grpo import PPO, REF
        from training import ROOT
        from training.distributed_context import DistributedContext
        from training.joint_policy import parameter_digest
        from training.tool_grpo_update import update_group_policy

        p = tiny()
        ss = samples(p, 0, "normal")[0] + samples(p, 1, "normal")[0]
        ledger = {
            "samples": {
                str(s.id): {"partial_return": r, "own_cost": 0.001}
                for s, r in zip(ss, [0.2, -0.2])
            }
        }
        mixed = targets(ledger, [0.4, 0.1, 0.1, 0.1], 0, {})
        before = parameter_digest(p.model)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tools") as tmp:
            ctx = DistributedContext(
                0, 1, gradient_backend="gloo", init_method="file://" + tmp + "/delta"
            )
            try:
                result = update_group_policy(
                    p,
                    ss,
                    [mixed[str(s.id)] for s in ss],
                    ctx,
                    lr=2e-5,
                    cfg=REF,
                    ppo=PPO,
                    sample_weights=[1 / 3, 1 / 3],
                )
            finally:
                ctx.close()
        self.assertTrue(result["updated"])
        self.assertNotEqual(before, parameter_digest(p.model))
        self.assertFalse(result["reference_hard_cap"])
        self.assertEqual(result["ppo_clip_ratio"], 0.2)

    def test_native_unscored_menu_is_valid_zero_not_missing_telemetry(self):
        menu = reading(state="menu", lives=8)
        menu["metric_valid"] = False
        play = reading(lives=8)
        es = events(
            "asteroid_capitalist",
            [row(0, menu, menu), row(1, menu, play)],
            {"reference": 1000},
            {},
        )
        self.assertEqual([r["reward"] for r in es], [0, 0])

    def test_attack_and_damage_are_separate_deltas(self):
        a, b, c = reading(0, lives=8), reading(100, lives=8), reading(150, lives=7)
        es = events(
            "asteroid_capitalist", [row(0, a, b), row(1, b, c)], {"reference": 1000}, {}
        )
        self.assertAlmostEqual(es[0]["reward"], 0.1)
        self.assertAlmostEqual(es[1]["reward"], 0.025)
        self.assertAlmostEqual(es[1]["components"]["damage"], -0.025)

    def test_wait_does_not_earn_life_or_survival_bonus(self):
        a = reading(lives=8)
        es = events(
            "asteroid_capitalist", [row(0, a, a, tool="skip")], {"reference": 1000}, {}
        )
        self.assertEqual(es[0]["reward"], 0)

    def test_score_reset_life_restore_and_missing_reading_quarantine(self):
        for a, b in [
            (reading(100, lives=3), reading(0, lives=3)),
            (reading(100, lives=3), reading(100, lives=8)),
            (reading(100, lives=3), {}),
        ]:
            with self.subTest(b=b), self.assertRaises(RewardIntegrityError):
                events("asteroid_capitalist", [row(0, a, b)], {"reference": 1000}, {})

    def test_discontinuous_boundaries_quarantine(self):
        a, b = reading(lives=8), reading(100, lives=8)
        with self.assertRaises(RewardIntegrityError):
            events(
                "asteroid_capitalist",
                [row(0, a, b), row(1, a, b)],
                {"reference": 1000},
                {},
            )

    def test_maze_signed_progress_cancels_round_trip_at_timeout(self):
        a, b, c = maze([0, 0], moves=0), maze([1, 0], moves=1), maze([0, 0], moves=2)
        es = events(
            "general_maze_v1", [row(0, a, b), row(1, b, c)], {"reference": 1}, {}
        )
        self.assertGreater(es[0]["reward"], 0)
        self.assertAlmostEqual(sum(e["reward"] for e in es), 0)

    def test_maze_key_state_affects_distance_without_free_key_bonus(self):
        m = maze([1, 0], key=[0, 0])["details"]["private_delta"]
        self.assertEqual(distance(m)[0], 3)
        m["key"] = None
        self.assertEqual(distance(m)[0], 1)
        a, b = maze([1, 0], key=[0, 0]), maze([0, 0], moves=1)
        es = events("general_maze_v1", [row(0, a, b)], {"reference": 1}, {})
        self.assertAlmostEqual(es[0]["components"]["maze"], 0.2 / 8)

    def test_wall_penalty_requires_executed_direction_not_wait(self):
        a = maze([0, 0])
        wall = events("general_maze_v1", [row(0, a, a)], {"reference": 1}, {})
        wait = events(
            "general_maze_v1", [row(0, a, a, tool="skip")], {"reference": 1}, {}
        )
        self.assertAlmostEqual(wall[0]["reward"], -0.002)
        self.assertEqual(wait[0]["reward"], 0)

    def test_maze_reset_counter_and_key_restore_quarantine(self):
        for a, b in [
            (maze([0, 0], moves=10), maze([0, 0], moves=0)),
            (maze([0, 0]), maze([0, 0], key=[1, 0])),
        ]:
            with self.assertRaises(RewardIntegrityError):
                events("general_maze_v1", [row(0, a, b)], {"reference": 1}, {})

    def test_tower_wave_bonus_not_rewarded_and_pause_penalized(self):
        a = reading(0, lives=20, kill_points=0, private_delta={"paused": False})
        b = reading(50, lives=20, kill_points=0, private_delta={"paused": True})
        es = events("general_tower_v2", [row(0, a, b)], {"reference": 2000}, {})
        self.assertEqual(es[0]["components"]["score"], 0)
        self.assertAlmostEqual(es[0]["reward"], -0.025)

    def test_terminal_tail_ignored_but_restart_quarantined(self):
        a, b = reading(0, lives=1), reading(10, state="terminal", lives=0)
        first, tail = row(0, a, b), row(1, b, b)
        tail["execution"] = {"ok": False, "error": "episode-ended-before-execution"}
        self.assertFalse(
            events("asteroid_capitalist", [first, tail], {"reference": 1000}, {})[-1][
                "valid"
            ]
        )
        tail["execution"] = {"ok": True}
        with self.assertRaises(RewardIntegrityError):
            events("asteroid_capitalist", [first, tail], {"reference": 1000}, {})

    def test_read_waits_for_next_control_and_cannot_take_old_effect(self):
        rows = [
            row(0, {}, {}),
            row(1, {}, {}, tool="skip", source="host_tool_duplicate_read_yield"),
            row(2, {}, {}, ids=[]),
            row(3, {}, {}),
        ]
        es = [
            {"valid": True, "reward": v, "components": {}} for v in [0.1, 0.2, 0.3, 0.4]
        ]
        result = credit(rows, es, call_ledger([0, 1, 3]), {})
        self.assertEqual(
            [r["effect_owner_sample_ids"] for r in result["intervals"]],
            [[0], [0], [0], [1, 3]],
        )
        self.assertEqual(result["samples"]["1"]["anchor"], 3)
        self.assertAlmostEqual(result["samples"]["1"]["partial_return"], 0.4)
        self.assertAlmostEqual(result["samples"]["0"]["partial_return"], 1)

    def test_delegate_parent_retains_skill_effect_credit_across_steps(self):
        t0 = {
            "control_owner": 1,
            "events": [
                {
                    "sample_id": 0,
                    "operation": "call",
                    "frame_id": 0,
                    "parent_id": None,
                    "child_id": 1,
                },
                {"sample_id": 1, "operation": "act", "frame_id": 1, "parent_id": 0},
            ],
        }
        t1 = {
            "control_owner": 1,
            "events": [
                {"sample_id": 2, "operation": "act", "frame_id": 1, "parent_id": 0}
            ],
        }
        rows = [row(0, {}, {}, ids=[0, 1], trace=t0), row(1, {}, {}, ids=[2], trace=t1)]
        es = [{"valid": True, "reward": 0.1, "components": {}}] * 2
        result = credit(rows, es, call_ledger([0, 1, 2]), {})
        self.assertEqual(result["intervals"][1]["effect_owner_sample_ids"], [0, 2])

    def test_deferred_tracker_credit_begins_on_execution_and_tail_is_masked(self):
        rows = [
            row(0, {}, {}, tool="skip", source="host_tool_track_yield"),
            row(1, {}, {}, ids=[], source="host_tool_paddle_track"),
            row(2, {}, {}),
        ]
        ledger = call_ledger([0, 2])
        ledger["calls"][-1]["eligible_for_update"] = False
        rows[-1]["execution"] = {"ok": False}
        es = [
            {"valid": True, "reward": 0.2, "components": {}},
            {"valid": True, "reward": 0.3, "components": {}},
            {"valid": False, "reward": None, "components": {}},
        ]
        result = credit(rows, es, ledger, {})
        self.assertEqual(result["samples"]["0"]["anchor"], 1)
        self.assertNotIn("2", result["samples"])
        self.assertEqual(result["unowned_event_count"], 1)

    def test_hybrid_uses_global_and_call_specific_partial_and_cost_once(self):
        ledger = {
            "samples": {
                "1": {"partial_return": 0.2, "own_cost": 0.001},
                "2": {"partial_return": -0.2, "own_cost": 0.002},
            }
        }
        r = targets(ledger, [0.4, 0.1, 0.1, 0.1], 0, {})
        self.assertAlmostEqual(r["1"], 0.349)
        self.assertAlmostEqual(r["2"], 0.248)

    def test_cost_budget_and_no_cost_only_learning_signal(self):
        rows = [row(0, {}, {})]
        ledger = call_ledger([0])
        ledger["calls"][0]["own_cost"] = 100
        result = credit(
            rows, [{"valid": True, "reward": 0, "components": {}}], ledger, {}
        )
        self.assertAlmostEqual(result["samples"]["0"]["own_cost"], 0.01)
        self.assertEqual(result["nonzero_events"], 0)
        self.assertEqual(result["nonzero_returns"], 0)

    def test_invalid_configs_and_generated_pilot(self):
        for cfg in [
            {"gamma_per_second": 0.99},
            {"local_weight": 2},
            {"wall_penalty": float("nan")},
            {"typo": 1},
        ]:
            with self.assertRaises(ValueError):
                options(cfg)
        cfg = configuration()
        self.assertEqual(cfg["kl"]["reference_policy_version"], 71)
        self.assertFalse(set(cfg["train_seeds"]) & set(cfg["eval_seeds"]))
        self.assertNotIn("long_run", cfg)
        self.assertEqual(cfg["delta_ppo"], options({}))
        changed = copy.deepcopy(cfg)
        changed["delta_ppo"]["local_weight"] = 0.1
        self.assertEqual(options(changed["delta_ppo"])["local_weight"], 0.1)


if __name__ == "__main__":
    unittest.main()
