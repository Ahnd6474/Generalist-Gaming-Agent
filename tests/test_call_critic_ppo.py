import copy
from types import SimpleNamespace
import unittest
import torch
from human_play.paths import configure_runtime,RUNTIME
configure_runtime()
import sys
sys.path.insert(0,str(RUNTIME))
from call_advantage import gae,native_ledger,records_for_episode,prepare_advantages
from call_value import make_head,ValueRuntime,AUX_SIZE
from pipeline_policy import surrogate


def point(t,score,*,state='playing',**details):
    return {'elapsed_s':t,'reading':{'state':state,'value':score,'best_value':score,'details':details}}


class CreditTests(unittest.TestCase):
    def test_gae_return_and_child_return_bootstrap(self):
        self.assertEqual(gae([0,0,1],[0,0,0],[2,3,1],gamma=1,lam=1),[1,1,1])
        # Returning from a child is not an environment terminal; value passes on.
        result=gae([0,0],[.2,.7],[2,1],gamma=1,lam=1,bootstrap=.9)
        self.assertAlmostEqual(result[0],.7);self.assertAlmostEqual(result[1],.2)
        self.assertAlmostEqual(gae([0],[0],[2],gamma=.5,lam=1,bootstrap=1)[0],.25)

    def test_native_score_once_and_tower_kills_not_wave_bonus(self):
        a=native_ledger([point(0,0,state='menu'),point(1,10),point(2,10),point(3,20)],'g',{'reference':100},{})
        self.assertAlmostEqual(a['score_total'],.2)
        b=native_ledger([point(0,0,state='menu'),point(1,150,kill_points=0),point(2,190,kill_points=40)],
            'general_tower_v2',{'reference':2000},{})
        self.assertAlmostEqual(b['score_total'],.02)
        menu=native_ledger([point(0,150,state='menu'),point(1,150,kill_points=0)],'general_tower_v2',{'reference':2000},{})
        self.assertEqual(menu['score_total'],0.)
        with self.assertRaises(ValueError):native_ledger([point(1,150)],'general_tower_v2',{'reference':2000},{})

    def test_miss_penalty_only_real_change_and_bounded(self):
        a=native_ledger([point(0,0,misses=0),point(1,10,misses=1),point(2,10,misses=1),point(3,10,misses=1000)],
            'general_target_v1',{'reference':100},{})
        self.assertAlmostEqual(a['total'],.1-.05)
        with self.assertRaises(ValueError):native_ledger([point(2,1),point(1,2)],'g',{'reference':100},{})

    def test_maintenance_has_no_fake_samples_and_unexecuted_reply_is_masked(self):
        samples=[SimpleNamespace(id=1,value_start={'point':0},old_values={'linear':0,'mlp':0}),
            SimpleNamespace(id=2,value_start={'point':2},old_values={'linear':0,'mlp':0})]
        response={'choices':[{'finish_reason':'stop'}]}
        rows=[{'calls':[{'sample_id':1,'response':response}],'execution':{'ok':True}},
            {'calls':[],'execution':{'ok':True},'trace':{'status':'context_recovery_wait'}},
            {'calls':[{'sample_id':2,'response':response}],'execution':{'ok':False,'error':'episode-ended-before-execution'}}]
        records,ledger=records_for_episode(samples,[point(0,0),point(2,10),point(5,20)],rows,'g',{'reference':100},{},'e')
        self.assertEqual(len(records),2);self.assertAlmostEqual(records[0]['mc_return'],.2)
        self.assertEqual(records[0]['duration_s'],5);self.assertFalse(records[1]['eligible'])
        self.assertAlmostEqual(sum(r['immediate_reward'] for r in records),ledger['score_total'])

    def test_zero_task_reward_never_teaches_cost_only_idle(self):
        a=[{'game':'g','episode':'a','native_progress':0,'eligible':True,'mc_return':-.01,'advantages':{'linear':-.1}}]
        self.assertEqual(prepare_advantages(a,'linear'),[])

    def test_leave_one_episode_out_baseline_and_episode_balancing(self):
        s=SimpleNamespace(tokens=torch.zeros(4))
        values=[{'game':'g','episode':e,'native_progress':v,'eligible':True,'mc_return':v,'sample':s} for e,v in [('a',1),('b',0)]]
        a=prepare_advantages(values,'mc');self.assertGreater(a[0]['advantage'],0);self.assertLess(a[1]['advantage'],0)
        self.assertAlmostEqual(sum(r['weight'] for r in a),1.)
        late=copy.deepcopy(values[0]);late['mc_return']=0
        b=prepare_advantages([values[0],late,values[1]],'mc')
        self.assertLess(b[1]['advantage'],b[0]['advantage'])

    def test_schedule_covers_all_games_without_replacing_diversity(self):
        from critic_ppo_cycle import schedule
        games=['g'+str(i) for i in range(37)]
        cfg={'train_games':games,'sampling_seed':17,'train_seed':100000,'games_per_buffer':4,
             'sentinel_games':games[:4],'train_seconds':60,'train_seconds_by_game':{}}
        cases=[c for cycle in range(10) for c in schedule(cfg,cycle)]
        self.assertEqual({c['game'] for c in cases},set(games))
        self.assertEqual(len({(c['game'],c['seed']) for c in cases}),len(cases))


class ValueTests(unittest.TestCase):
    def test_head_dimensions_and_detached_features(self):
        for kind in ['linear','mlp']:
            head=make_head(16,kind);h=torch.randn(3,16);aux=torch.zeros(3,AUX_SIZE);role=torch.tensor([0,1,2])
            loss=(head(h,aux,role)-1).square().mean();loss.backward()
            self.assertEqual(head(h,aux,role).shape,(3,));self.assertIsNone(h.grad)

    def test_prefill_capture_never_overwrites_with_generated_token(self):
        class Model:
            device=torch.device('cpu')
            config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=4))
            def __init__(self):self.norm=torch.nn.Identity()
            def get_base_model(self):return SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(norm=self.norm)))
        model=Model();p=SimpleNamespace(model=model,complete=lambda r:None)
        runtime=ValueRuntime(p)
        with runtime.capture('prefill'):
            model.norm(torch.arange(12,dtype=torch.float32).reshape(1,3,4));model.norm(torch.zeros(1,1,4))
        self.assertEqual(runtime.vector.tolist(),[8.,9.,10.,11.])
        with runtime.capture(1):model.norm(torch.arange(20,dtype=torch.float32).reshape(1,5,4))
        self.assertEqual(runtime.vector.tolist(),[4.,5.,6.,7.])

    def test_ppo_clip_both_signs(self):
        old=torch.tensor([0.]);current=torch.tensor([2.]).log()
        self.assertAlmostEqual(float(surrogate(current,old,1.,1.,.1)),-1.1,places=6)
        self.assertAlmostEqual(float(surrogate(current,old,-1.,1.,.1)),2.,places=6)


class OptimizerTests(unittest.TestCase):
    def test_optional_fork_contract_has_explicit_zero_cost_cap(self):
        from critic_ppo_cycle import branch_audit_config
        cfg={'branch_audit_seconds':240,'deadline_unix':10000,'evaluation_reserve_seconds':4500,
            'branch':{'cost_cap':.1},'rollout':{'call_cost':0}}
        b=branch_audit_config(cfg,5,1000)
        self.assertEqual(b['branch']['cost_cap'],0.)
        self.assertEqual(min(b['branch']['cost_cap'],7*b['rollout']['call_cost']),0.)
        self.assertEqual(b['collection_deadline_unix'],1240)
        self.assertEqual(cfg['branch']['cost_cap'],.1)

    def test_native_only_tracker_accepts_zero_and_restores_real_runtime_after_error(self):
        from critic_gameplay import native_only_startup,DisabledStartupReward
        from training import tool_ppo_rollout as runtime
        original=runtime.StartupReward
        cfg={'wait_cost_per_second':0,'success_bonus':0,'failure_penalty':0}
        with self.assertRaises(ValueError):original(cfg)
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with native_only_startup(runtime,cfg):
                tracker=runtime.StartupReward(cfg);tracker.initialize({'state':'menu'})
                value,events=tracker.transition({'state':'menu'},{'state':'playing'},1,1,final=True)
                self.assertEqual(value,0);self.assertEqual(events,[])
                self.assertFalse(tracker.summary()['lifecycle_reward_used'])
                raise RuntimeError('intentional')
        self.assertIs(runtime.StartupReward,original)
        with self.assertRaises(ValueError):DisabledStartupReward({**cfg,'success_bonus':.1})

    def policy(self):
        model=torch.nn.Linear(1,2,bias=False)
        class Anchor:
            def __init__(self):self.weight=model.weight.detach().clone()
            def distribution(self,sample,training=False):return self.weight[:,0].log_softmax(-1).unsqueeze(0)
        p=SimpleNamespace(model=model,names={'weight'},optimizer=torch.optim.AdamW(model.parameters(),lr=.01),version=1194)
        p.reference=SimpleNamespace(activate_default=lambda:None,verify=lambda:True);p.anchor=Anchor()
        p.log_distribution=lambda sample,training=True:model.weight[:,0].log_softmax(-1).unsqueeze(0)
        s=SimpleNamespace(id=1,role='main',version=1194,tokens=torch.tensor([0]),inputs={'x':True},
            response_schema={'type':'object'},old_logps=p.anchor.distribution(None)[0,:1].clone())
        records=[{'sample':s,'experience_origin':'factual','eligible':True,'advantage':1.,'weight':1.}]
        cfg={'kl_beta':0,'target_kl_stop':False,'clip_ratio':.1,'learning_rate':.01,'sampling_seed':1,
            'ppo_epochs':1,'minibatch_calls_per_rank':1}
        return p,records,cfg

    def test_real_gradient_without_fixed_reference_or_kl_stop(self):
        from clipped_call_ppo import update
        p,records,cfg=self.policy();before=p.model.weight.detach().clone()
        result=update(p,records,cfg,max_steps=1)
        self.assertEqual(result['optimizer_steps'],1);self.assertEqual(p.version,1195)
        self.assertFalse(torch.equal(before,p.model.weight));self.assertFalse(result['steps'][0]['kl_used_for_stop'])

    def test_deadline_rolls_back_weights_optimizer_and_version(self):
        from clipped_call_ppo import update
        p,records,cfg=self.policy();before=p.model.weight.detach().clone()
        with self.assertRaises(InterruptedError):update(p,records,cfg,stop=lambda:True)
        self.assertEqual(p.version,1194);self.assertTrue(torch.equal(before,p.model.weight));self.assertFalse(p.optimizer.state)

    def test_forced_branch_never_enters_actor_update(self):
        from clipped_call_ppo import update
        p,records,cfg=self.policy();records[0]['experience_origin']='forced-branch'
        with self.assertRaisesRegex(ValueError,'stale/forced'):update(p,records,cfg)

    def test_parity_failure_reports_evidence_without_changing_weights_or_threshold(self):
        from clipped_call_ppo import update, BehaviorParityError
        p,records,cfg=self.policy();before=p.model.weight.detach().clone()
        records[0]['sample'].old_logps -= 1.
        with self.assertRaises(BehaviorParityError) as caught: update(p,records,cfg)
        report=caught.exception.report
        self.assertEqual(report['sample_id'],1)
        self.assertAlmostEqual(report['max_logp_error'],1.,places=5)
        self.assertEqual(report['max_error_limit'],.5)
        self.assertAlmostEqual(report['default_anchor_selected_max_error'],0.)
        self.assertEqual(p.version,1194);self.assertTrue(torch.equal(before,p.model.weight))
        self.assertFalse(p.optimizer.state)


if __name__=='__main__':unittest.main()
