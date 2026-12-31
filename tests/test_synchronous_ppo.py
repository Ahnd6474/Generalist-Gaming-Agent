import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from human_play.paths import ROOT, configure_runtime, RUNTIME
configure_runtime()
import sys
sys.path.insert(0, str(RUNTIME))
from synchronous_ppo import (all_game_cases, all_call_advantages, balanced_order,
                             RoundBuffer, SequentialLoop)


def config():
    return {'train_games': ['target', 'tower', 'memory'], 'train_seed': 1000,
            'sampling_seed': 2000, 'train_seconds': 60, 'train_seconds_by_game': {'tower': 120},
            'episodes_per_game': 1, 'training_rounds': 1, 'sequential_contract': {'fixture': 1},
            'sequential_eval_cases': [{'game': 'target', 'seed': 9000, 'seconds': 30}]}


def records(game, episode, version=1, count=20, reward=1.):
    return [{'game': game, 'episode': episode, 'eligible': True, 'mc_return': reward,
             'native_progress': max(0., reward), 'experience_origin': 'factual',
             'sample': SimpleNamespace(id=i, version=version, role='main' if i % 2 else 'skill',
                 inputs={'input_ids': torch.tensor([[1, 2]]), 'attention_mask': torch.ones(1, 2)},
                 tokens=torch.tensor([3, 4]), old_logps=torch.tensor([-.2, -.3]),
                 response_schema={'type': 'object'}, old_values={'linear': 0., 'mlp': 0.})}
            for i in range(count)]


class RoundTests(unittest.TestCase):
    def test_all_games_before_second_pass_and_disjoint_rounds(self):
        cfg = config(); cfg['episodes_per_game'] = 2
        a, b = all_game_cases(cfg, 0), all_game_cases(cfg, 1)
        self.assertEqual(len(a), 6)
        self.assertEqual({r['game'] for r in a[:3]}, set(cfg['train_games']))
        self.assertEqual({r['game'] for r in a[3:]}, set(cfg['train_games']))
        self.assertFalse({r['seed'] for r in a} & {r['seed'] for r in b})
        self.assertTrue(all(r['seconds'] == 120 for r in a if r['game'] == 'tower'))

    def test_all_calls_including_failures_and_zero_signal_retained(self):
        rows = records('good', 'a', count=101) + records('failed', 'b', count=23, reward=-.01) + records('zero', 'c', count=19, reward=0.)
        out = all_call_advantages(rows)
        self.assertEqual(len(out), 143)
        self.assertTrue(all(r['advantage'] < 0 for r in out if r['game'] == 'failed'))
        self.assertTrue(all(r['advantage'] == 0 for r in out if r['game'] == 'zero'))
        for game in ['good', 'failed', 'zero']:
            self.assertAlmostEqual(sum(r['weight'] for r in out if r['game'] == game), 1.)
        self.assertEqual({r['sample'].role for r in out}, {'main', 'skill'})

    def test_balance_without_duplicate_or_lost_calls(self):
        rows = records('long', 'a', count=81) + records('short', 'b', count=2)
        out = balanced_order(rows, 1)
        self.assertEqual({r['game'] for r in out[:2]}, {'long', 'short'})
        self.assertEqual(sorted(map(id, rows)), sorted(map(id, out)))

    def test_behavior_change_rejected_but_session_clock_and_paths_can_change(self):
        from sequential_ppo_cycle import collection_contract
        cfg=config();cfg.update(interaction_tools=True,deadline_unix=1,runtime='/old')
        before=collection_contract(cfg)
        cfg.update(deadline_unix=2,runtime='/new',sequential_resume_root='/input')
        self.assertEqual(before,collection_contract(cfg))
        cfg['interaction_tools']=False
        self.assertNotEqual(before,collection_contract(cfg))

    def test_cache_roundtrip_contract_and_integrity(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            cfg = config(); cases = all_game_cases(cfg, 0)
            ident = {'policy': 1, 'weights_sha256': 'abc'}
            buf = RoundBuffer(tmp, ident, cfg['sequential_contract'], cases)
            case = cases[0]; rows = records(case['game'], 'episode')
            metric = {**case, 'status': 'complete'}
            buf.commit(0, rows, metric)
            restored, metrics = RoundBuffer(tmp, ident, cfg['sequential_contract'], cases).load()
            self.assertEqual(len(restored), 20)
            self.assertTrue(torch.equal(rows[0]['sample'].old_logps, restored[0]['sample'].old_logps))
            self.assertEqual(rows[0]['sample'].response_schema, restored[0]['sample'].response_schema)
            self.assertEqual(metrics[0]['game'], case['game'])
            with self.assertRaisesRegex(ValueError, 'contract differs'):
                RoundBuffer(tmp, {**ident, 'policy': 2}, cfg['sequential_contract'], cases)
            p = Path(tmp) / 'episode-0000.pt'; p.write_bytes(p.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                buf.load()


class SequenceTests(unittest.TestCase):
    def test_probability_mismatch_pauses_with_complete_buffer_and_diagnostic(self):
        from clipped_call_ppo import BehaviorParityError
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            cfg=config();ident={'policy':1};report={'sample_id':7,'max_logp_error':.6}
            def update(rows): raise BehaviorParityError(report)
            loop=SequentialLoop(cfg,tmp,identity=lambda:ident,
                collect=lambda case,label:(records(case['game'],label),{**case,'status':'complete'}),
                update=update,evaluate=lambda case,label:{**case,'status':'complete'},
                checkpoint=lambda label,state:'checkpoints/'+label,may_start=lambda seconds:True)
            state=loop.run()
            self.assertEqual(state['status'],'paused');self.assertEqual(state['stage'],'update')
            self.assertEqual(state['optimizer_steps'],0);self.assertEqual(state['round'],0)
            self.assertEqual(state['parity_error'],report)
            self.assertEqual(json.loads((Path(tmp)/'parity-failure.json').read_text()),report)
            manifest=json.loads((Path(tmp)/'round-buffers/round-0000/manifest.json').read_text())
            self.assertEqual(len(manifest['entries']),3)

    def test_no_eligible_episode_continues_and_resume_does_not_recollect_it(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            cfg = config(); cfg['collection_max_attempts'] = 1
            events = []; updates = []; ident = {'policy': 1, 'weights_sha256': '1'}
            budget = [1]
            cases = all_game_cases(cfg, 0)
            def collect(case, label):
                events.append(case['game']); budget[0] -= 1
                rows = records(case['game'], label, count=2)
                if case == cases[0]:
                    for row in rows: row['eligible'] = False
                return rows, {**case, 'status': 'complete'}
            def run():
                loop = SequentialLoop(cfg, tmp, identity=lambda: ident, collect=collect,
                    update=lambda rows: updates.append(rows) or {'optimizer_steps': 1},
                    evaluate=lambda case, label: {**case, 'status': 'complete'},
                    checkpoint=lambda label, state: 'checkpoints/' + label,
                    may_start=lambda seconds: budget[0] > 0)
                # Isolate collection and its resume from baseline evaluation.
                loop.state['stage'] = 'collect'
                return loop.run()
            self.assertEqual(run()['status'], 'paused')
            self.assertEqual(events, [cases[0]['game']]); self.assertFalse(updates)
            budget[0] = 100
            state = run()
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(events, [c['game'] for c in cases])
            self.assertEqual(len(updates), 1)
            self.assertEqual(len(updates[0]), 4)
            report = state['round_reports'][0]['coverage'][cases[0]['game']]
            self.assertEqual(report['episodes'], 1)
            self.assertEqual(report['eligible_calls'], 0)
            self.assertEqual(report['no_eligible_call_episodes'], 1)
            self.assertNotIn('pause_reason', state)

    def test_all_empty_cases_complete_without_optimizer_or_invented_reward(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            cfg = config(); attempted = []; updates = []
            def collect(case, label):
                attempted.append(case['game'])
                return [], {**case, 'status': 'complete', 'reward_valid': True}
            loop = SequentialLoop(cfg, tmp, identity=lambda: {'policy': 1}, collect=collect,
                update=lambda rows: updates.append(rows),
                evaluate=lambda case, label: {**case, 'status': 'complete'},
                checkpoint=lambda label, state: 'checkpoints/' + label,
                may_start=lambda seconds: True)
            state = loop.run()
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(set(attempted), set(cfg['train_games']))
            self.assertFalse(updates); self.assertEqual(state['optimizer_steps'], 0)
            self.assertEqual(len(attempted), 9)
            self.assertTrue(all(v['episodes'] == 1 for v in state['round_reports'][0]['coverage'].values()))

    def test_fresh_seed_retry_survives_pause_and_contributes_actual_calls(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            cfg = config(); cases = all_game_cases(cfg, 0); attempted = []; updates = []
            budget = [1]
            def collect(case, label):
                attempted.append(case); budget[0] -= 1
                rows = records(case['game'], label, count=2)
                if case == cases[0]:
                    for row in rows: row['eligible'] = False
                return rows, {**case, 'status': 'complete'}
            def run():
                loop = SequentialLoop(cfg, tmp, identity=lambda: {'policy': 1}, collect=collect,
                    update=lambda rows: updates.append(rows) or {'optimizer_steps': 1},
                    evaluate=lambda case, label: {**case, 'status': 'complete'},
                    checkpoint=lambda label, state: 'checkpoints/' + label,
                    may_start=lambda seconds: budget[0] > 0)
                loop.state['stage'] = 'collect'
                return loop.run()
            self.assertEqual(run()['status'], 'paused')
            budget[0] = 100
            state = run()
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(len(attempted), 4)
            self.assertEqual(attempted[0]['game'], attempted[1]['game'])
            self.assertNotEqual(attempted[0]['seed'], attempted[1]['seed'])
            self.assertNotEqual(attempted[0]['sampling_seed'], attempted[1]['sampling_seed'])
            self.assertEqual({r['game'] for r in updates[0]}, set(cfg['train_games']))
            self.assertEqual(len(updates[0]), 6)
            report = state['round_reports'][0]['coverage'][cases[0]['game']]
            self.assertEqual(report['collection_attempts'], 2)
            self.assertEqual(report['no_eligible_call_attempts'], 1)
            self.assertEqual(report['eligible_calls'], 2)
            saved = json.loads((Path(tmp)/'round-buffers/round-0000/manifest.json').read_text())
            self.assertEqual(len(saved['attempts']['0']), 2)

    def test_ineligible_calls_do_not_bypass_reward_or_policy_validation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            cfg = config(); cases = all_game_cases(cfg, 0); case = cases[0]
            buf = RoundBuffer(tmp, {'policy': 1}, cfg['sequential_contract'], cases)
            rows = records(case['game'], 'unexecuted', version=2, count=1)
            rows[0]['eligible'] = False
            with self.assertRaisesRegex(ValueError, 'stale policy'):
                buf.commit(0, rows, {**case, 'status': 'complete'})
            with self.assertRaisesRegex(ValueError, 'invalid episode'):
                buf.commit(0, [], {**case, 'status': 'complete', 'reward_valid': False})
            self.assertFalse(buf.contains(0))

    def run_fixture(self, cfg, out, actor, events, budget, interrupt=False):
        def identity(): return {'policy': actor['version'], 'weights_sha256': str(actor['version'])}
        def collect(case, label):
            events.append(('collect', case['game'])); budget[0] -= 1
            return records(case['game'], label, actor['version']), {**case, 'status': 'complete'}
        def update(rows):
            events.append(('update', len(rows)))
            self.assertEqual({r['game'] for r in rows}, set(cfg['train_games']))
            if interrupt: raise InterruptedError('session boundary')
            actor['version'] += 1
            return {'optimizer_steps': 8}
        def evaluate(case, label):
            events.append(('eval', label)); budget[0] -= 1
            return {**case, 'status': 'complete', 'policy_version': actor['version']}
        return SequentialLoop(cfg, out, identity=identity, collect=collect, update=update,
            evaluate=evaluate, checkpoint=lambda label, state: 'checkpoints/' + label,
            may_start=lambda seconds: budget[0] > 0 or (seconds == 0 and budget[0] == 0)).run()

    def test_collection_barrier_all_calls_and_latest_policy_evaluation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            events=[]; actor={'version': 1}
            state=self.run_fixture(config(), tmp, actor, events, [100])
            self.assertEqual([e[0] for e in events], ['eval', 'collect', 'collect', 'collect', 'update', 'eval'])
            self.assertEqual(events[4][1], 60)
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(state['evaluation'][0]['policy_version'], 2)

    def test_partial_collection_pauses_and_resumes_without_recollecting(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            source=Path(tmp)/'source';target=Path(tmp)/'target';target.mkdir()
            events=[];actor={'version': 1}
            state=self.run_fixture(config(), source, actor, events, [2])
            self.assertEqual(state['status'], 'paused'); self.assertEqual(state['round'], 0)
            self.assertFalse(any(e[0]=='update' for e in events))
            cfg=config();cfg['sequential_resume_root']=str(source)
            result=self.run_fixture(cfg, target, actor, events, [100])
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(sum(e[0]=='collect' for e in events), 3)

    def test_interrupted_update_reuses_entire_buffer(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            events=[];actor={'version': 1}
            state=self.run_fixture(config(), tmp, actor, events, [100], interrupt=True)
            self.assertEqual(state['status'], 'paused');self.assertEqual(state['stage'], 'update')
            result=self.run_fixture(config(), tmp, actor, events, [100])
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(sum(e[0]=='collect' for e in events), 3)

    def test_eval_pause_resumes_without_new_training(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.tools') as tmp:
            events=[];actor={'version': 1}
            state=self.run_fixture(config(), tmp, actor, events, [4])
            self.assertEqual(state['status'], 'paused');self.assertEqual(state['stage'], 'evaluation')
            result=self.run_fixture(config(), tmp, actor, events, [100])
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(sum(e[0]=='update' for e in events), 1)


class FullBatchOptimizerTests(unittest.TestCase):
    def fixture(self, advantage=1.):
        from tests.test_call_critic_ppo import OptimizerTests
        p, rows, cfg=OptimizerTests().policy()
        cfg.update(execution_mode='all_game_rounds',minibatch_calls_per_rank=2,ppo_epochs=2)
        row=rows[0];rows=[]
        for i in range(20):
            r=copy.deepcopy(row);r.update(game='a' if i%2 else 'b',advantage=advantage)
            r['sample'].id=i;rows.append(r)
        return p,rows,cfg

    def test_all_responses_and_epochs_exceed_old_eight_step_cap(self):
        from clipped_call_ppo import update
        p,rows,cfg=self.fixture()
        result=update(p,rows,cfg)
        self.assertEqual(result['optimizer_steps'], 20)
        self.assertEqual(result['calls_retained'], 20)
        with self.assertRaisesRegex(ValueError,'truncate'):
            update(p,rows,cfg,max_steps=8)

    def test_zero_signal_does_not_apply_adam_or_weight_decay(self):
        from clipped_call_ppo import update
        p,rows,cfg=self.fixture(0.)
        before=p.model.weight.detach().clone();result=update(p,rows,cfg)
        self.assertEqual(result['optimizer_steps'],0)
        self.assertTrue(torch.equal(before,p.model.weight));self.assertFalse(p.optimizer.state)

    def test_mid_update_deadline_restores_all_weights_and_optimizer(self):
        from clipped_call_ppo import update
        p,rows,cfg=self.fixture();before=p.model.weight.detach().clone();checks=[0]
        def stop():
            checks[0]+=1
            return checks[0]>8
        with self.assertRaises(InterruptedError):update(p,rows,cfg,stop=stop)
        self.assertTrue(torch.equal(before,p.model.weight));self.assertFalse(p.optimizer.state)
        self.assertEqual(p.version,1194)


class MCRuntimeTests(unittest.TestCase):
    def test_mc_uses_call_boundaries_without_critic_prediction_or_capture(self):
        from call_value import ValueRuntime
        class Model:
            device=torch.device('cpu')
            config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=4))
            def __init__(self):self.norm=torch.nn.Identity()
            def get_base_model(self):return SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(norm=self.norm)))
        p=SimpleNamespace(model=Model(),samples=[],calls=[])
        def complete(request):
            p.samples.append(SimpleNamespace(id=1));return {'ok':True}
        p.complete=complete
        value=ValueRuntime(p,mc_only=True)
        def forbidden(*args):raise AssertionError('unused critic executed')
        value.predict=forbidden
        probes=[0]
        def probe():
            probes[0]+=1;return {'point':probes[0]}
        value.probe=probe
        self.assertEqual(p.complete({}),{'ok':True})
        sample=p.samples[0]
        self.assertEqual(sample.value_start,{'point':1});self.assertEqual(sample.value_end,{'point':2})
        self.assertEqual(sample.old_values,{'linear':0.,'mlp':0.})
        self.assertFalse(hasattr(sample,'value_feature'))


if __name__ == '__main__':
    unittest.main()
