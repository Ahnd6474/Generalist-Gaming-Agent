import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle"))
from diversity_teacher import arithmetic, lights_solution, ttt_value, tool


class DiversityCollectionTests(unittest.TestCase):
    def test_lights_solutions_reach_the_goal_for_both_public_rules(self):
        rng = np.random.default_rng(12)
        for diagonal in (False, True):
            neighbors = [(0,0),(-1,-1),(-1,1),(1,-1),(1,1)] if diagonal else [(0,0),(-1,0),(1,0),(0,-1),(0,1)]
            for _ in range(20):
                board = np.zeros((5,5), dtype=np.uint8)
                def toggle(y, x):
                    for dy, dx in neighbors:
                        if 0 <= y+dy < 5 and 0 <= x+dx < 5:
                            board[y+dy,x+dx] ^= 1
                for y,x in zip(*np.where(rng.integers(0,2,(5,5)))): toggle(y,x)
                for y,x in lights_solution(board.tolist(), diagonal): toggle(y,x)
                self.assertFalse(board.any())

    def test_arithmetic_precedence_and_rejection_of_game_code(self):
        self.assertEqual(arithmetic("3 + 4 × 5 = ?"), 23)
        self.assertEqual(arithmetic("12 ÷ 3 - 5 =？"), -1)
        for text in ["__import__('os')", "2 ** 1000", "open(1)", "1/0", "9999999999*2"]:
            with self.assertRaises((ValueError, SyntaxError, ZeroDivisionError)):
                arithmetic(text)

    def test_tic_tac_toe_blocks_forced_loss_and_takes_win(self):
        board = ["O","O","","X","","","X","",""]
        outcomes = {}
        for i,c in enumerate(board):
            if not c:
                child = list(board); child[i] = "X"
                outcomes[i] = ttt_value(child,"O")
        self.assertEqual(outcomes[2], max(outcomes.values()))
        self.assertTrue(all(v == -1 for k,v in outcomes.items() if k != 2))
        self.assertEqual(ttt_value(["X","X","X","O","O","","","",""],"O"),1)

    def test_named_snapshot_argument_does_not_shadow_tool_name(self):
        self.assertEqual(tool("scene_snapshot", name="initial"),
                         {"op":"tool","name":"scene_snapshot","args":{"name":"initial"}})

    def test_curriculum_does_not_train_the_heldout_official_game(self):
        cfg = json.loads((ROOT/"config/diversity_games.json").read_text(encoding="utf-8"))
        self.assertEqual(len({g["slug"] for g in cfg["games"]}),13)
        self.assertFalse(any("cavebot" in g["slug"] for g in cfg["games"]))


if __name__ == "__main__":
    unittest.main()
