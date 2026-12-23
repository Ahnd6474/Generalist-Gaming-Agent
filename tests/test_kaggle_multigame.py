import ast
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "kaggle" / (name + ".py")
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


data = module("multigame_data")
train = module("train_multigame")


class OfflineMultigameTest(unittest.TestCase):
    def folder(self):
        value = tempfile.TemporaryDirectory(dir=ROOT / ".tools")
        self.addCleanup(value.cleanup)
        return Path(value.name)

    def fixture(self, root, replay=False):
        root.mkdir(parents=True, exist_ok=True)
        row = {
            "id": "a",
            "game": "example",
            "role": "main",
            "split": "train",
            "native_event_verified": not replay,
            "messages": [{"role": "user", "content": "public"}],
            "target": {"op": "tool", "name": "notes", "args": {"key": "x"}},
        }
        if replay:
            row["supervision"] = {
                "kind": "public_tool_replay",
                "tool_call_verified": True,
                "source_native_event_verified": True,
                "native_game_success_claimed": False,
            }
        (root / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        train.write_json(
            root / "manifest.json",
            {
                "schema": "gga-rendered-sft-v2",
                "rows": 1,
                "files_sha256": {"train.jsonl": train.sha(root / "train.jsonl")},
            },
        )
        return row

    def test_uploaded_folder_and_zip_both_resolve(self):
        root = self.folder()
        self.fixture(root / "uploaded/data")
        self.assertEqual(
            data.input_roots([root / "uploaded"], root / "cache"),
            [(root / "uploaded/data").resolve()],
        )
        archive = root / "bundle.zip"
        with zipfile.ZipFile(archive, "w") as z:
            for p in (root / "uploaded").rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(root / "uploaded"))
        zipped = data.input_roots([archive], root / "cache")
        self.assertEqual(len(zipped), 1)
        self.assertEqual(
            train.load_data(zipped[0])[0], train.load_data(root / "uploaded/data")[0]
        )

    def test_zip_path_traversal_and_size_budget_rejected_before_writing(self):
        root = self.folder()
        archive = root / "bad.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("../escape", b"x")
        with self.assertRaisesRegex(ValueError, "unsafe"):
            data.unpack(archive, root / "cache")
        self.assertFalse((root / "escape").exists())
        with zipfile.ZipFile(root / "big.zip", "w") as z:
            z.writestr("file", b"12345")
        with self.assertRaisesRegex(ValueError, "budget"):
            data.unpack(root / "big.zip", root / "cache", max_bytes=4)

    def test_replays_are_accepted_without_false_native_success(self):
        root = self.folder()
        row = self.fixture(root, replay=True)
        loaded, _ = train.load_data(root)
        self.assertFalse(loaded[0]["native_event_verified"])
        self.assertFalse(loaded[0]["supervision"]["native_game_success_claimed"])
        row["supervision"]["tool_call_verified"] = False
        (root / "train.jsonl").write_text(json.dumps(row))
        train.write_json(
            root / "manifest.json",
            {
                "schema": "gga-rendered-sft-v2",
                "rows": 1,
                "files_sha256": {"train.jsonl": train.sha(root / "train.jsonl")},
            },
        )
        with self.assertRaisesRegex(ValueError, "unverified"):
            train.load_data(root)

    def test_balancing_visits_all_labels_and_equalizes_games(self):
        rows = [{"game": "tower"}] * 9 + [{"game": "memory"}] * 2 + [{"game": "pong"}]
        cfg = {"sampling": "game_balanced", "global_batch_size": 5, "seed": 123}
        batches = train.curriculum_batches(rows, cfg, 0)
        indices = [i for b in batches for i in b]
        self.assertEqual(set(indices), set(range(len(rows))))
        self.assertEqual(
            Counter(rows[i]["game"] for i in indices),
            {"tower": 9, "memory": 9, "pong": 9},
        )
        self.assertEqual(batches, train.curriculum_batches(rows, cfg, 0))
        self.assertNotEqual(batches, train.curriculum_batches(rows, cfg, 1))
        self.assertEqual(
            [i for b in batches for rank in range(2) for i in b[rank::2]].__len__(),
            len(indices),
        )

    def test_merge_deduplicates_and_coverage_never_claims_missing_games(self):
        root = self.folder()
        self.fixture(root / "a/data")
        self.fixture(root / "b/data")
        report = data.prepare(
            [root / "a", root / "b"],
            root / "combined",
            cache=root / "cache",
            add_replays=False,
        )
        self.assertEqual(report["rows"], 1)
        self.assertEqual(set(report["missing_games"]), set(data.EXPECTED_GAMES))
        self.assertEqual(set(report["missing_host_tools"]), data.HOST_TOOLS - {"notes"})
        with self.assertRaisesRegex(ValueError, "missing game"):
            data.prepare(
                [root / "a"],
                root / "strict",
                cache=root / "cache",
                add_replays=False,
                require_all=True,
            )

    def test_remote_model_id_is_rejected_without_network_or_gpu_loading(self):
        root = self.folder()
        cfg = json.loads((ROOT / "config/kaggle_multigame_sft.json").read_text())
        cfg["model"] = "Qwen/Qwen3.5-4B"
        train.write_json(root / "config.json", cfg)
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "kaggle/train_multigame.py"),
                "--config",
                str(root / "config.json"),
                "--fresh",
                "--base-reference",
                "--check",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("attached local Qwen model", process.stderr)

    def test_notebook_embeds_exact_reviewed_code_and_skips_install_by_default(self):
        path = ROOT / "kaggle/multigame_tools_offline_rtx_pro_6000.ipynb"
        if not path.exists():
            path = (
                ROOT
                / "archive/2026-12-22/kaggle/multigame_tools_offline_rtx_pro_6000.ipynb"
            )
        nb = json.loads(path.read_text(encoding="utf-8"))
        found = None
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source)
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "SOURCES" for t in node.targets
                ):
                    found = ast.literal_eval(node.value)
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "INSTALL_LOCAL_WHEELS"
                    for t in node.targets
                ):
                    self.assertIs(ast.literal_eval(node.value), False)
        self.assertIsNotNone(found)
        for name in ["kaggle/train_multigame.py", "kaggle/multigame_data.py"]:
            self.assertEqual(found[name], (ROOT / name).read_text(encoding="utf-8"))
        for name in ["runtime/gga/protocol.py", "runtime/gga/inputs.py"]:
            self.assertIn(name, found)


if __name__ == "__main__":
    unittest.main()
