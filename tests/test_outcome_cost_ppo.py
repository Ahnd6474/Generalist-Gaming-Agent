import copy,unittest
from types import SimpleNamespace
from collections import Counter
from human_play.paths import configure_runtime
configure_runtime()
from outcome_cost_reward import costs,records_for_episode,advantages,VERSION
from synchronous_ppo import full_game_batches


def spec():
    return {'version':VERSION,'repeat_cost':.001,'query_cost':.001,'restart_cost':.005,'cost_cap':.03,
        'cost_budget':.01,'start_bonus':.005,'start_failure':.02,'repeat_threshold':3,
        'potential_alpha':.1,'dual_lr':1.,'dual_max':2.}


def response(name='click',args=None):
    import json
    return {'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'op':'tool','name':name,'args':args or {}})}}]}


def reading(value=0,state='playing',**details):return {'value':value,'state':state,'metric_valid':state=='playing','details':details}


def row(i,name='click',before=None,after=None):
    return {'step':i,'calls':[{'sample_id':i,'response':response(name)}],
        'action':{'tool':name,'params':{'x':10,'y':10}},'execution':{'ok':True},
        'trace':{'status':'complete','events':[{'sample_id':i}]},'observation':{'frame':i,'image_sha256':str(i)},
        'reading_before':before or reading(),'reading_after':after or reading()}


class OutcomeCostTests(unittest.TestCase):
    def test_each_adam_step_contains_all37_without_duplicate_or_dropped_calls(self):
        games=[str(i) for i in range(37)];rs=[]
        for i,g in enumerate(games):
            rs += [{'game':g,'weight':1/(i+2),'id':(g,j)} for j in range(i+2)]
        batches=full_game_batches(rs,games,1,steps=4)
        self.assertEqual(len(batches),2)
        self.assertEqual(Counter(r['id'] for r in rs),Counter(r['id'] for b in batches for r in b))
        for b in batches:
            self.assertEqual({r['game'] for r in b},set(games))
            for g in games:self.assertAlmostEqual(sum(r['weight'] for r in b if r['game']==g),1/37)
        with self.assertRaises(ValueError):full_game_batches(rs[:-38],games,1)

    def test_late_zero_cost_cannot_become_positive_from_other_episode_penalties(self):
        records=[]
        for ep in ['a','b']:
            for v in [.03,0.]:records.append({'game':'g','episode':ep,'eligible':True,'mc_return':0.,
                'shaped_return':0.,'potential':0.,'task_value_old':0.,'cost_value_old':0.,'cost_return':v})
        actor=advantages(records,{'cost_multiplier':.2,'outcome_cost_reward':spec()})
        self.assertEqual(len(actor),4)
        self.assertEqual([r['advantage'] for r in actor if r['cost_return']==0],[0.,0.])
        self.assertTrue(all(r['advantage']<0 for r in actor if r['cost_return']>0))

    def test_wait_and_shooting_are_not_repeated_input_cost(self):
        rows=[row(i,'skip') for i in range(8)]
        self.assertEqual(costs(rows,'g',spec())[1]['total'],0)
        rows=[row(i) for i in range(8)]
        self.assertEqual(costs(rows,'asteroid_capitalist',spec())[1]['total'],0)
        self.assertGreater(costs(rows,'general_target_v1',spec())[1]['total'],0)
        for r in rows:r['reading_after']=reading(1,hits=1);r['reading_before']=reading(0,hits=0)
        self.assertEqual(costs(rows,'general_target_v1',spec())[1]['total'],0)

    def test_query_cost_belongs_to_exact_duplicate_call_and_is_capped(self):
        rows=[row(0)]
        rows[0]['calls']=[{'sample_id':i,'response':response('find_ui',{'query':'Start'})} for i in range(100)]
        c,proof=costs(rows,'g',spec())
        self.assertNotIn(0,c);self.assertAlmostEqual(proof['total'],.03)
        self.assertTrue(all(x['sample_id']!=0 for x in proof['events']))

    def test_potential_conservation_and_state_correct_baseline(self):
        samples=[SimpleNamespace(id=i,value_start={'point':i},old_values={'linear':.05,'mlp':v,'cost':0}) for i,v in [(0,.2),(1,.3)]]
        points=[{'elapsed_s':i,'reading':reading(v)} for i,v in enumerate([0,0,1])]
        rows=[row(0),row(1)]
        cfg={'outcome_cost_reward':spec(),'gamma_per_second':1.,'cost_multiplier':.2}
        rs,ledger=records_for_episode(samples,points,rows,'g',{'reference':1,'direction':'maximize'},cfg,'ep')
        self.assertTrue(ledger['potential']['telescoping_verified'])
        for r in rs:
            self.assertAlmostEqual(r['shaped_return'],r['mc_return']-.1*r['potential'])
            a=advantages([r],cfg)[0]
            self.assertAlmostEqual(a['task_advantage'],r['shaped_return']-.05)
            self.assertNotAlmostEqual(a['task_advantage'],r['mc_return']-.05)

    def test_actual_optimizer_steps_cover37_games(self):
        from tests.test_call_critic_ppo import OptimizerTests
        from clipped_call_ppo import update
        # The existing fixture performs real CPU gradients/parity/optimizer.
        p,records,cfg=OptimizerTests().policy();rs=[];games=[str(i) for i in range(37)]
        for i,g in enumerate(games):
            r=copy.copy(records[0]);r.update(game=g,episode=g,weight=1/37);r['sample']=copy.copy(r['sample']);r['sample'].id=i;rs.append(r)
        cfg.update(execution_mode='all_game_rounds',require_all_game_gradients=True,train_games=games,ppo_epochs=2,effective_batches_per_epoch=4)
        result=update(p,rs,cfg)
        self.assertEqual(result['optimizer_steps'],2)
        self.assertTrue(all(r['game_count']==37 and r['effective_batch_calls']==37 for r in result['steps']))


if __name__=='__main__':unittest.main()
