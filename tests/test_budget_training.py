import itertools
import unittest

from training.token_batches import TokenBudgetSampler
from training.trajectory_data import chunks, context_of


def sample(t, episode="a", stage="policy"):
    import json

    context = {
        "game": "g",
        "action_space": {"ids": [0, 1]},
        "task_type": stage,
        "state": t,
    }
    row = {
        "messages": [
            {"role": "system", "content": "policy" if stage == "policy" else "inverse"},
            {"role": "user", "content": "<image>\n" + json.dumps(context)},
            {"role": "assistant", "content": json.dumps({"action": t % 2})},
        ],
        "images": [{"path": f"{t}.png", "bytes": None}],
    }
    return row, {
        "source_path": "source",
        "episode": episode,
        "stage": stage,
        "domain": "g",
        "step": t,
        "source_row": t,
    }


class TrajectoryTest(unittest.TestCase):
    def test_every_target_and_image_stays_in_order(self):
        rows = [sample(i) for i in range(11)]
        merged = list(chunks(rows, 8))
        self.assertEqual([p["action_targets"] for _, p in merged], [8, 3])
        self.assertEqual(
            [
                m
                for row, _ in merged
                for m in row["messages"]
                if m["role"] == "assistant"
            ],
            [r["messages"][-1] for r, _ in rows],
        )
        self.assertEqual(
            [im["path"] for row, _ in merged for im in row["images"]],
            [f"{i}.png" for i in range(11)],
        )
        self.assertEqual(
            [p["chunk_steps"] for _, p in merged], [list(range(8)), [8, 9, 10]]
        )

    def test_no_episode_stage_gap_or_unknown_boundary_crossing(self):
        seq = [
            sample(0),
            sample(2),
            sample(3, episode="b"),
            sample(4, episode="b", stage="inverse"),
        ]
        x = list(chunks(seq))
        self.assertTrue(all(p["action_targets"] == 1 for _, p in x))
        a = sample(4)
        a[1]["step"] = None
        b = sample(5)
        b[1]["step"] = None
        self.assertEqual(len(list(chunks([a, b]))), 2)

    def test_policy_turn_contains_its_own_observation_before_its_target(self):
        row, _ = next(chunks([sample(i) for i in range(8)]))
        for i in range(8):
            self.assertEqual(
                context_of({"messages": [{}, row["messages"][1 + 2 * i]]})["state"], i
            )
            self.assertEqual(row["messages"][2 + 2 * i]["role"], "assistant")


class TokenBatchTest(unittest.TestCase):
    def test_all_indices_budget_equal_rank_steps_and_deterministic_resume(self):
        lengths = [90, 200, 510, 1024, 2200, 6000] * 39 + [8000]
        samplers = [TokenBudgetSampler(lengths, 4, 4096, 2, r, 17) for r in range(2)]
        first = [list(s) for s in samplers]
        self.assertEqual(len(first[0]), len(first[1]))
        self.assertEqual(
            set(itertools.chain.from_iterable(first[0] + first[1])),
            set(range(len(lengths))),
        )
        for rank in first:
            for b in rank:
                self.assertLessEqual(len(b), 4)
                self.assertTrue(
                    len(b) == 1 or max(lengths[i] for i in b) * len(b) <= 4096
                )
        count = len(samplers[0])
        for epoch in range(1, 5):
            for s in samplers:
                s.set_epoch(epoch)
            self.assertEqual(len(samplers[0]), count)
            epoch_batches = list(samplers[0]) + list(samplers[1])
            self.assertEqual(
                set(itertools.chain.from_iterable(epoch_batches)),
                set(range(len(lengths))),
            )
        a = TokenBudgetSampler(lengths, 4, 4096, 2, 0, 17)
        a.set_epoch(3)
        b = TokenBudgetSampler(lengths, 4, 4096, 2, 0, 17)
        b.set_epoch(3)
        self.assertEqual(list(a)[5:], list(b)[5:])

    def test_shuffle_changes_epoch_without_changing_length(self):
        a = TokenBudgetSampler([128] * 100, 4, 4096, 2, 0, 7)
        initial = list(a)
        a.set_epoch(1)
        self.assertNotEqual(initial, list(a))
        self.assertEqual(len(initial), len(a))


class CompactInputsTest(unittest.TestCase):
    def test_grid_codec_roundtrip_and_token_friendly_cells(self):
        from training.compact_inputs import compact_context, expand_context

        context = {
            "symbolic_grid_flat": ([1, 0, 0] * 35 + [2, 5, 0] * 14),
            "direction": 3,
            "grid_shape": [7, 7, 3],
        }
        c = compact_context(context)
        self.assertEqual(expand_context(c), context)
        self.assertEqual(sum(map(len, c["grid_cell_codes"])), 49)

    def test_prefix_does_not_depend_on_future_observations(self):
        from training.compact_inputs import pack_native, unpack_native

        early = [sample(0), sample(1)]
        first = pack_native([r for r, _ in early])
        changed = [sample(0), sample(100)]
        second = pack_native([r for r, _ in changed])
        self.assertEqual(first["messages"][:3], second["messages"][:3])
        flat = list(unpack_native(first))
        self.assertEqual(
            [context_of(x) for x in flat], [context_of(r) for r, _ in early]
        )
        self.assertEqual(
            [x["messages"][-1] for x in flat], [r["messages"][-1] for r, _ in early]
        )


class AuditCacheTest(unittest.TestCase):
    def test_same_audited_bytes_and_fingerprint_match_and_changes_reject(self):
        import hashlib
        import json
        import pathlib
        import tempfile

        from training.source_cache import audit_matches

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "data/audit/results").mkdir(parents=True)
            p = root / "data/raw.bin"
            p.write_bytes(b"old")
            st = p.stat()
            entry = {
                "id": "a",
                "path": "raw.bin",
                "sha256": hashlib.sha256(b"old").hexdigest(),
            }
            report = {
                "status": "pass",
                "path": "raw.bin",
                "sha256": entry["sha256"],
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
            }
            audit = root / "data/audit/results/a.json"
            audit.write_text(json.dumps(report))
            self.assertTrue(audit_matches(root, entry))
            p.write_bytes(b"changed")
            self.assertFalse(audit_matches(root, entry))
            report["sha256"] = "wrong"
            audit.write_text(json.dumps(report))
            self.assertFalse(audit_matches(root, entry))


class TokenBalanceTest(unittest.TestCase):
    def test_auxiliary_budget_preserves_core_and_each_source(self):
        from training.balance_tokens import choose

        kinds = ["gui"] * 10 + ["code"] * 20 + ["walkthrough"] * 20
        sources = ["gui"] * 10 + ["repo1"] * 10 + ["repo2"] * 10 + ["qa"] * 20
        costs = [100] * 10 + [10] * 40
        indices, stats = choose(kinds, sources, costs)
        self.assertTrue(set(range(10)).issubset(indices))
        self.assertEqual({sources[i] for i in indices}, {"gui", "repo1", "repo2", "qa"})
        self.assertLessEqual(stats["auxiliary_fraction"], 0.1)
        self.assertEqual(indices, choose(kinds, sources, costs)[0])


if __name__ == "__main__":
    unittest.main()
