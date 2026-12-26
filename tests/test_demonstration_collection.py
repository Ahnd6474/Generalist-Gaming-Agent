import random
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'kaggle'),str(ROOT/'scripts')]
import training  # noqa: F401 -- Registers the official protocol import path.
from missing_teachers import sliding_plan
from collect_missing_demonstrations import accepted
from submission.public_tools import documented_key
from curate_collection_round import thin,verify_episode
from collect_expansion_demonstrations import accepted as expansion_gate
import copy


class DemonstrationTests(unittest.TestCase):
    def test_constructive_sliding_solver_keeps_every_move_legal_and_finishes(self):
        rng=random.Random(28)
        for n in (3,4,5):
            for _ in range(5):
                goal=list(range(1,n*n))+[0];board=list(goal)
                for k in range(90):
                    blank=board.index(0);choices=[i for i in range(n*n) if abs(i//n-blank//n)+abs(i%n-blank%n)==1]
                    other=rng.choice(choices);board[blank],board[other]=board[other],0
                for tile in sliding_plan(board,n):
                    blank=board.index(0);other=board.index(tile)
                    self.assertEqual(abs(other//n-blank//n)+abs(other%n-blank%n),1)
                    board[blank],board[other]=board[other],0
                self.assertEqual(board,goal)

    def test_drop_points_startup_and_input_ack_are_not_tetris_success(self):
        reading={'metric_valid':True,'state':'playing','value':0,'details':{'score':999,'lines':0}}
        self.assertFalse(accepted('diverse_tetris_v1',reading))
        self.assertTrue(accepted('diverse_tetris_v1',{**reading,'value':2}))
        self.assertFalse(accepted('diverse_tetris_v1',{**reading,'value':2,'metric_valid':False}))

    def test_board_move_is_not_game_win_and_catching_requires_lives(self):
        self.assertFalse(accepted('diverse_connect_four_v1',{'metric_valid':True,'value':1,'details':{'won':False}}))
        self.assertFalse(accepted('diverse_catch_falling_v1',{'metric_valid':True,'value':80,'details':{'lives':1}}))
        self.assertTrue(accepted('diverse_catch_falling_v1',{'metric_valid':True,'value':80,'details':{'lives':2}}))

    def test_direction_in_actual_control_sentence_is_advertised(self):
        text='Left/Right move, Up rotates, Down soft-drops. Space hard-drops.'
        for key in ('ArrowLeft','ArrowRight','ArrowUp','ArrowDown'):
            self.assertTrue(documented_key(key,text))
        self.assertFalse(documented_key('ArrowUp','Click upgrades to buy a tower.'))

    def test_curation_preserves_rare_action_and_trajectory_endpoints(self):
        rows=[{'id':str(i),'source_step':i,'target':{'name':'press_key','args':{'key':'ArrowDown'}}} for i in range(500)]
        rows[45]['target']={'name':'press_key','args':{'key':'ArrowUp'}}
        kept=thin(rows,128)
        self.assertEqual(len(kept),128)
        self.assertEqual(len({r['id'] for r in kept}),128)
        self.assertTrue({'0','499','45'}<={r['id'] for r in kept})
        self.assertEqual(kept,thin(rows,128))

    def test_native_gate_requires_a_real_sports_or_card_result(self):
        self.assertFalse(expansion_gate('diverse_bowling_v2',{'metric_valid':True,'state':'playing','value':100,'details':{}}))
        self.assertTrue(expansion_gate('diverse_bowling_v2',{'metric_valid':True,'state':'terminal','value':100,'details':{}}))
        self.assertFalse(expansion_gate('diverse_blackjack_v2',{'metric_valid':True,'state':'terminal','value':0,'details':{}}))

    def test_success_labels_require_continuous_executed_native_trace(self):
        reading={'metric_valid':True,'state':'playing','value':2,'details':{}}
        episode={'summary':{'game':'diverse_tetris_v1','accepted':True,'runtime_fallbacks':0,'final':reading},
                 'rows':[],'audit_steps':[{'after':reading,'execution':{'ok':True},'trace':{'status':'complete'}}]}
        self.assertTrue(verify_episode(episode,ROOT,accepted))
        bad=copy.deepcopy(episode);bad['audit_steps'][-1]['execution']['ok']=False
        with self.assertRaises(ValueError):verify_episode(bad,ROOT,accepted)
        bad=copy.deepcopy(episode);bad['audit_steps'][-1]['after']['details']['observer_failures']=1
        with self.assertRaises(ValueError):verify_episode(bad,ROOT,accepted)


if __name__=='__main__':unittest.main()
