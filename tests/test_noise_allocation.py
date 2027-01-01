import unittest
from human_play.paths import configure_runtime
configure_runtime()
from noise_allocation import allocate


class NoiseTests(unittest.TestCase):
    def test_fixed_budget_preserves_games_and_protected_samples(self):
        games=['general_tower_v2','general_target_v1','noisy','quiet','other']
        diag={'by_game':{g:{'within_game_gradient_variance_trace':100. if g=='noisy' else 1.} for g in games}}
        report=allocate(games,diag,{g:1. for g in games},{g:1. for g in games},{g:60 for g in games},budget=6,
            protected={'general_tower_v2':1,'general_target_v1':1},cap=4)
        self.assertEqual(report['episodes'],16);self.assertEqual(sum(report['extra_episodes_per_game'].values()),6)
        self.assertEqual(report['extra_episodes_per_game']['general_tower_v2'],1)
        self.assertGreater(report['extra_episodes_per_game']['noisy'],report['extra_episodes_per_game'].get('quiet',0))

    def test_replay_duplicate_is_replaced_without_losing_a_case(self):
        from tests.test_level_replay import config
        from balanced_level_replay import initial,plan
        from synchronous_ppo import all_game_cases
        cfg=config();cfg['unique_training_seeds_per_round']=True
        cfg['level_replay'].update(version='ranked-seen-success-replay-v2',mixture={'success':.5,'seen':.3,'unseen':.2},seed_evidence=[])
        seed=cfg['train_seed'];cfg['success_collection']={'extra_episodes_per_game':{'0':2},'seed':seed,'sampling_seed':20000,
            'cases':{'0':[{'seed':seed},{'seed':seed}]}}
        cases=plan(all_game_cases(cfg,0),cfg,initial(cfg),0)
        by_game={}
        for c in cases:
            self.assertNotIn(c['seed'],by_game.setdefault(c['game'],set()));by_game[c['game']].add(c['seed'])
        self.assertEqual(len(cases),76)


if __name__=='__main__':unittest.main()
