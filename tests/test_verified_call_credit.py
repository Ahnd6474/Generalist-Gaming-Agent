import json,unittest
from types import SimpleNamespace
from human_play.paths import configure_runtime
configure_runtime()
from verified_call_credit import decorate,DEFAULT
from signal_quality import prepare


def record(sid,elapsed=0.):
    return {'sample':SimpleNamespace(id=sid,value_start={'elapsed_s':elapsed},version=1),
        'game':'g','episode':'ep','eligible':True,'mc_return':.5,'shaped_return':.5,'potential':0.,
        'raw_task_value_old':0.,'cost_value_old':.1,'duration_s':1.}


def row(sid,x=10,moves=0,pairs=0,before_moves=0,before_pairs=0,audit=None):
    a={'moves':before_moves,'pairs':before_pairs,'hits':before_pairs};b={'moves':moves,'pairs':pairs,'hits':pairs}
    if audit:b['memory_audit']={'contract':'memory-input-outcome-v1','events':audit,'serial':audit[-1]['serial']}
    return {'step':sid,'sample_ids':[sid],'action':{'tool':'click','params':{'x':x,'y':10},
        'meta':{'model_action_audit':{'sample_id':sid}}},'execution':{'ok':True,'run_frame':sid*10},
        'reading_before':{'state':'playing','details':a},'reading_after':{'state':'playing','details':b},
        'trace':{'events':[]},'calls':[{'sample_id':sid,'response':{'choices':[{'message':{'content':'{}'}}]}}]}


def ledger(gain=0.,when=1.):
    return {'events':[{'point':0,'elapsed_s':0.,'components':{'score':0.}},
        {'point':1,'elapsed_s':when,'components':{'score':gain}}],
        'score_total':gain,'cost':{'events':[],'total':0.,'cap':.03}}


def config():return {'credit_assignment':dict(DEFAULT),'outcome_cost_reward':{'cost_cap':.03,'potential_alpha':.1},'cost_multipliers':{'g':.2},'signal_quality':{'version':'historical-public-signal-v1'}}


class VerifiedCreditTests(unittest.TestCase):
    def test_live_memory_cannot_silently_use_counter_only_fallback(self):
        cfg=config();cfg['credit_assignment']['require_memory_audit']=True
        with self.assertRaisesRegex(ValueError,'requires native'):
            decorate([record(1)],ledger(),[row(1)],cfg,'general_memory_v1')

    def test_memory_read_share_is_conserved_with_native_first_second_credit(self):
        es=[{'serial':1,'generation':1,'kind':'first_reveal','cards':[0],'pairs':0},
            {'serial':2,'generation':1,'kind':'match','cards':[0,1],'pairs':1}]
        rows=[row(1,audit=es[:1]),row(3,moves=1,pairs=1,audit=es)]
        self.query(rows[1],sid=2)
        out,l=decorate([record(1),record(2),record(3)],ledger(.125,1.75),rows,config(),'general_memory_v1')
        self.assertAlmostEqual(out[1]['actor_task_return'],.005)
        self.assertAlmostEqual(out[0]['actor_task_return']+out[2]['actor_task_return'],.120)
        self.assertAlmostEqual(l['call_credit']['memory_unallocated_native_gain'],0.)

    def query(self,r,sid=0,status='unique'):
        c={'sample_id':sid,'response':{'choices':[{'message':{'content':json.dumps({'op':'tool','name':'find_ui','args':{}})}}]}}
        r['calls'].insert(0,c);r['sample_ids'].insert(0,sid)
        r['trace']['events'].append({'sample_id':sid,'tool_call':{'name':'find_ui'},
            'tool_result':{'status':status,'target':{'box':[0,0,20,20]}}})

    def test_read_never_inherits_later_tower_kills_and_failed_read_gets_no_hit_credit(self):
        r=row(1,pairs=1);self.query(r);rs=[record(0),record(1)]
        out,l=decorate(rs,ledger(.1),[r],config(),'general_tower_v2')
        self.assertEqual(out[0]['actor_task_return'],0);self.assertEqual(out[1]['actor_task_return'],.5)
        self.assertFalse(l['call_credit']['causal_claim'])
        r=row(1,pairs=1);self.query(r,status='not_found')
        out,_=decorate([record(0),record(1)],ledger(.1),[r],config(),'general_target_v1')
        self.assertEqual(out[0]['actor_task_return'],0)

    def test_verified_target_click_gets_bounded_shared_credit_not_whole_return(self):
        r=row(1,pairs=1);self.query(r)
        out,l=decorate([record(0),record(1)],ledger(.1),[r],config(),'general_target_v1')
        self.assertAlmostEqual(out[0]['actor_task_return'],.005)
        self.assertAlmostEqual(out[1]['actor_task_return'],.495)
        self.assertEqual(len(l['call_credit']['read_bridges']),1)

    def test_legacy_memory_first_click_is_exempt_mismatch_and_repeat_are_distinct(self):
        rows=[row(1),row(2),row(3,x=20,moves=1),row(4,x=30,moves=1,before_moves=1)]
        rs=[record(i) for i in range(1,5)]
        out,l=decorate(rs,ledger(),rows,config(),'general_memory_v1')
        self.assertEqual(out[0]['actor_own_cost'],0)
        self.assertAlmostEqual(out[1]['actor_own_cost'],.002)
        self.assertAlmostEqual(out[2]['actor_own_cost'],.001)
        self.assertEqual(out[3]['actor_own_cost'],0)
        self.assertEqual({e['kind'] for e in l['call_credit']['memory_events']},
            {'repeat-click-no-counter-progress','novel-or-unknown-mismatch'})

    def test_native_audit_distinguishes_known_mismatch_and_splits_real_pair(self):
        def event(i,kind,cards):return {'serial':i,'generation':1,'kind':kind,'cards':cards,'pairs':1 if kind=='match' else 0}
        es=[event(1,'first_reveal',[0]),event(2,'ignored_faceup',[0]),event(3,'mismatch',[0,1]),
            event(4,'first_reveal',[1]),event(5,'mismatch',[0,1])]
        rows=[row(i,audit=es[:i]) for i in range(1,6)]
        out,l=decorate([record(i) for i in range(1,6)],ledger(),rows,config(),'general_memory_v1')
        self.assertEqual([e['kind'] for e in l['call_credit']['memory_events']],['ignored_faceup','novel-mismatch','known-mismatch-reselected'])
        es=[event(1,'first_reveal',[0]),event(2,'match',[0,1])]
        rows=[row(1,audit=es[:1]),row(2,moves=1,pairs=1,audit=es)]
        out,l=decorate([record(1),record(2)],ledger(.125,1.25),rows,config(),'general_memory_v1')
        self.assertAlmostEqual(out[0]['actor_task_return'],.0625);self.assertAlmostEqual(out[1]['actor_task_return'],.0625)

    def test_memory_cost_is_bounded_and_local_actor_ignores_future_reward_baselines(self):
        rows=[row(i) for i in range(1,100)];rs=[record(i) for i in range(1,100)]
        out,l=decorate(rs,ledger(),rows,config(),'general_memory_v1')
        self.assertLessEqual(l['call_credit']['memory_cost_total'],.020000001)
        actor,_=prepare(out,config())
        self.assertTrue(all(r['advantage']<=0 for r in actor))
        self.assertTrue(all(r['signal_baseline']==0 for r in actor))


if __name__=='__main__':unittest.main()
