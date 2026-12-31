import unittest
from human_play.paths import configure_runtime
configure_runtime()
from chain_sft_data import BalancedSampler,progress_rows,return_chain_rows
from chain_sft_cycle import gate


def req(role):
    return {'metadata':{'agent_role':role},'messages':[{'role':'user','content':[{'type':'text','text':'{"frame":2,"memory":{}}'}]}],
        'response_schema':{'type':'object'},'max_tokens':192}


class ChainSFTTests(unittest.TestCase):
    def test_starting_without_task_progress_is_not_a_correction_reward(self):
        from branch_rollout import task_value
        reading={'metric_valid':True,'state':'playing','value':0,'details':{'kill_points':0}}
        cfg={'branch':{'startup_bonus':0},'reward_metrics':{'general_tower_v2':'kill_points'}}
        self.assertEqual(task_value(reading,{'reference':100,'direction':'maximize','floor':0},cfg,'general_tower_v2'),0)
    def test_progress_includes_actual_main_chain_and_not_erased_gains(self):
        records=[{'sample_id':i,'request':req(role),'target':target,'step':0} for i,role,target in [
            (1,'main',{'op':'call','agent':'coach','task':'inspect','context':{}}),
            (2,'coach',{'op':'return','result':{'summary':'click','action':{'op':'tool','name':'click','args':{'x':10,'y':10}}}}),
            (3,'main',{'op':'tool','name':'click','args':{'x':10,'y':10}})]]
        # Distinct roles and operation contexts must not collapse into one label.
        import json
        for r in records:
            state={'game':{'description':'test'},'returned_results':[]}
            if r['sample_id']==3:state['returned_results']=[{'agent':'coach','result':records[1]['target']['result']}]
            r['request']['messages'][0]['content'][0]['text']=json.dumps(state)
        reading=lambda pairs:{'metric_valid':True,'value':pairs,'details':{'pairs':pairs}}
        action={'step':0,'action':{'tool':'click'},'last_action':{'ok':True},'reading':reading(1),
            'trace':{'status':'complete','events':[{'sample_id':i} for i in [1,2,3]]}}
        rows=progress_rows(records,[action],'general_memory_v1',1,{},reading(0))
        self.assertEqual(len(rows),3);self.assertEqual({r['role'] for r in rows},{'main','coach'})
        self.assertEqual(len(return_chain_rows(records,[action],'general_memory_v1',1,{})),3)
        reset={**action,'step':1,'reading':reading(0),'trace':{'status':'complete','events':[]}}
        self.assertEqual(progress_rows(records,[action,reset],'general_memory_v1',1,{},reading(0)),[])
        bad={**action,'last_action':{'ok':False}}
        self.assertEqual(progress_rows(records,[bad],'general_memory_v1',1,{},reading(0)),[])

    def test_balanced_batch_and_startup_examples_are_capped(self):
        corrections=[{'id':'c'+g,'game':g,'phase':'progress'} for g in ['a','b']]
        progress=[{'id':'p'+g,'game':g,'phase':'progress'} for g in ['a','b','c']]
        retained=[{'id':'start','game':'s','phase':'startup'},{'id':'r','game':'r','phase':'progress'}]
        sampler=BalancedSampler(corrections,progress,retained,5)
        for step in range(30):
            batch=sampler.draw(step);self.assertEqual(len(batch),10)
            self.assertTrue(all(r['id'].startswith('c') for r in batch[:4]))
            self.assertTrue(all(r['id'].startswith('p') for r in batch[4:8]))
        self.assertLessEqual(sampler.uses['start'],2)

    def test_gate_cannot_be_met_by_duplicating_protocol_rows(self):
        rows=[{'game':'a','role':'main','supervision_kind':'local-progress-main-chain'} for _ in range(100)]
        self.assertFalse(gate(rows)['passed'])
        root={'id':'same','game':'a','role':'main','supervision_kind':'root-correction','evidence':{
            'prefix_verified':True,'continuation_source':'policy','candidate_count':4,'baseline_returns':[0,0],'winning_returns':[1,1]}}
        self.assertFalse(gate([root]*100)['passed'])


if __name__=='__main__':unittest.main()
