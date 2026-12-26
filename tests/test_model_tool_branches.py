"""Behavioral checks for model candidate coverage and real tool-chain evidence."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from model_candidates import generate_candidates,family_schema
from tool_curriculum import ToolCurriculum,chain_evidence,chain_gate
from branch_rollout import response_for


def request():
    import training  # noqa: F401 -- Registers the official protocol import path.
    from tests.test_branch_credit import request as base
    from skill_runtime import tool_cards
    from structured_actions import operation_schema
    value=base();value['metadata']={'agent_role':'main'}
    cards=tool_cards({'width':100,'height':100,'controls':'ArrowLeft moves left. Click Start.'},
        ocr=True,snapshots=['exp-1'],experiments=['exp-1'],results=['exp-1'],tracks=[])
    cards['notes']={'parameters':{'type':'object','properties':{'key':{'type':'string'},'value':{'type':'string'}},'required':['key'],'additionalProperties':False}}
    value['response_schema']['oneOf']+=operation_schema(cards,[],'main')['oneOf']
    return value


class ModelCandidateTests(unittest.TestCase):
    def test_collector_compares_model_authored_candidates_with_same_scaffold_for_every_arm(self):
        from branch_credit import Candidate
        from grounded_collection import collect_teacher_corrections
        req=request();values=[{'op':'tool','name':'skip','args':{}},
            *[{'op':'tool','name':'click','args':{'x':x,'y':15}} for x in [15,35,55]]]
        cs=[Candidate(v,'factual' if i==0 else 'forced') for i,v in enumerate(values)]
        factual={'seed':1,'version':1110,'calls':[{'request':req,'response':response_for(values[0])}]}
        cfg={'deadline_unix':1e20,'sampling_seed':1,'initial_trainable_sha256':'weights',
            'branch':{'nodes_per_episode':1,'candidates':4,'min_margin':.001},
            'collection_optimization':{'candidate_mode':'model-diverse','continuation':'policy','tool_curriculum':True,'paired_screening':False}}
        instances=[]
        def factory(*args):
            from unittest.mock import Mock
            obj=SimpleNamespace(records=[],enable_curriculum=Mock());instances.append(obj);return obj
        def replay(policy,game,trajectory,index,value,seed,config,ocr,continuation):
            self.assertTrue(continuation.enable_curriculum.called)
            return {'valid':True,'replay_verified':True,'task_return':.8 if value==values[1] else .2,
                    'continuation_source':'policy','actions':[],'suffix_seed':seed}
        game=SimpleNamespace(spec=SimpleNamespace(id='a'))
        with (patch('grounded_collection.select_failures',return_value=[{'index':0}]),
              patch('model_candidates.generate_candidates',return_value=(cs,{'source':'model'})) as proposed,
              patch('grounded_collection.make_candidates',side_effect=AssertionError('legacy rules must not run')),
              patch('policy_continuation.make_continuation',side_effect=factory),
              patch('grounded_collection.replay_fork',side_effect=replay)):
            rows,reports=collect_teacher_corrections(SimpleNamespace(version=1110),game,factual,cfg,None)
        self.assertEqual(len(instances),8);self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['target'],values[1]);self.assertEqual(reports[0]['candidate_generation']['source'],'model')
        proposed.assert_called_once()

    def test_model_supplies_distinct_families_without_rule_teacher_or_ppo(self):
        req=request();untouched=copy.deepcopy(req);seen=[]
        values=[{'op':'tool','name':'click','args':{'x':15,'y':15}},
            {'op':'tool','name':'scene_snapshot','args':{'name':'before'}},
            {'op':'tool','name':'run_skill','args':{'mode':'probe','actions':[{'tool':'press_key','params':{'key':'ArrowLeft','hold_ms':100}}]}},
            {'op':'tool','name':'notes','args':{'key':'observation','value':'The visible target is above the pointer; effect not tested.'}},
            {'op':'call','agent':'skill','task':'Use the current visible target to execute one click and return.','context':{}}]
        class View:
            def __init__(self,parent,seed):self.calls=[];self.samples=[]
            def complete(self,r):
                seen.append(r);self.calls.append({'sampling_seed':len(seen)})
                return response_for(values[len(seen)-1])
        with patch('eval_inference.EvaluationPolicyView',View),patch('grounded_candidates.proposal_pool',side_effect=AssertionError('no rule pool')):
            cs,report=generate_candidates(SimpleNamespace(version=1110),req,{'op':'tool','name':'skip','args':{}},count=6,seed=1,cfg={})
        self.assertEqual(len(cs),6);self.assertEqual(req,untouched)
        self.assertEqual(report['selected_names'],['skip','click','scene_snapshot','run_skill','notes','call:skill'])
        self.assertTrue(all(c.source=='forced' and not c.policy_draws for c in cs[1:]))
        self.assertEqual(len(seen),5)

    def test_duplicates_do_not_fill_budget_and_direct_comparator_is_required(self):
        req=request()
        class View:
            def __init__(self,parent,seed):self.calls=[];self.samples=[]
            def complete(self,r):
                self.calls.append({});return response_for({'op':'tool','name':'skip','args':{}})
        with patch('eval_inference.EvaluationPolicyView',View),self.assertRaisesRegex(ValueError,'insufficient'):
            generate_candidates(SimpleNamespace(version=1110),req,{'op':'tool','name':'skip','args':{}},count=4,seed=1,cfg={})

    def test_unavailable_snapshots_are_not_invented_by_schema_filter(self):
        req=request();schema=family_schema(req['response_schema'],'reflect')
        b=next(b for b in schema['oneOf'] if b['properties']['name']['enum']==['verify_transition'])
        self.assertIn('exp-1',json.dumps(b))
        self.assertNotIn('run_skill',json.dumps(schema))


class ToolCurriculumTests(unittest.TestCase):
    def add_state(self,req,**updates):
        value=copy.deepcopy(req);part=value['messages'][0]['content'][0]
        state=json.loads(part['text']);state.update(updates);part['text']=json.dumps(state);return value

    def test_curriculum_uses_actual_public_results_and_never_changes_canonical_request(self):
        c=ToolCurriculum();req=request();original=copy.deepcopy(req)
        c.observe_choice({'op':'tool','name':'scene_snapshot'})
        guided=c.prepare(req)
        self.assertEqual({n for b in guided['response_schema']['oneOf'] for n in b['properties']['name']['enum']},{'run_skill'})
        c.observe_choice({'op':'tool','name':'run_skill'})
        req=self.add_state(req,interaction_state={'recent_experiments':[{'experiment_id':'exp-1','status':'completed','dispatches':[{'acknowledged':True}]}]})
        guided=c.prepare(req)
        self.assertIn('exp-1',guided['messages'][0]['content'])
        self.assertEqual(c.phase,'verify')
        c.observe_choice({'op':'tool','name':'verify_transition'})
        req=self.add_state(req,returned_results=[{'tool':'verify_transition','result':{'snapshot_id':'exp-1','status':'uncertain'}}])
        remembered=c.prepare(req);self.assertEqual(c.phase,'remember')
        notes=next(b for b in remembered['response_schema']['oneOf'] if b['properties']['name']['enum']==['notes'])
        self.assertIn('value',notes['properties']['args']['required'])
        c.observe_choice({'op':'tool','name':'notes'});self.assertEqual(c.phase,'act')
        c.observe_choice({'op':'tool','name':'click'});self.assertEqual(c.phase,'idle')
        self.assertEqual(original,request())

    def test_old_completed_experiments_cannot_reopen_the_protocol(self):
        c=ToolCurriculum();req=request()
        req=self.add_state(req,interaction_state={'recent_experiments':[
            {'experiment_id':'exp-0','status':'completed'},{'experiment_id':'exp-1','status':'completed'}]})
        c.prepare(req);self.assertEqual(c.experiment_id,'exp-1')
        c.phase='act'
        for _ in range(3):c.prepare(req)
        self.assertEqual(c.phase,'act');self.assertEqual(c.experiment_id,'exp-1')

    def actions(self):
        def step(name,args,result):return {'trace':{'events':[{'tool_call':{'name':name,'args':args},'tool_result':result}]}}
        values=[step('scene_snapshot',{'name':'before'},{'status':'stored'}),
            {'trace':{'events':[{'agent':'host_tool','result':{'tool':'run_skill','result':
                {'experiment_id':'exp-1','status':'completed','dispatches':[{'acknowledged':True}]}}}]}},
            step('verify_transition',{'snapshot_id':'exp-1'},{'snapshot_id':'exp-1','status':'uncertain','predicate':'image_change'}),
            step('notes',{'key':'test','value':'The click was acknowledged; the check is inconclusive.'},{'status':'stored'}),
            step('click',{'x':15,'y':15},{})]
        values[-1].update(action={'tool':'click','params':{'x':15,'y':15}},last_action={'tool':'click','ok':True})
        return values

    def test_chain_requires_acknowledged_experiment_verification_note_and_later_input(self):
        actions=self.actions();chains=chain_evidence(actions)
        self.assertEqual(len(chains),1)
        self.assertEqual(chains[0]['verification_status'],'uncertain')
        for kind in ['unacknowledged','wrong_snapshot','note_read','input_rejected']:
            changed=copy.deepcopy(actions)
            if kind=='unacknowledged':changed[1]['trace']['events'][0]['result']['result']['dispatches'][0]['acknowledged']=False
            if kind=='wrong_snapshot':changed[2]['trace']['events'][0]['tool_result']['snapshot_id']='invented'
            if kind=='note_read':changed[3]['trace']['events'][0]['tool_call']['args'].pop('value')
            if kind=='input_rejected':changed[-1]['last_action']['ok']=False
            with self.subTest(kind=kind):self.assertEqual(chain_evidence(changed),[])

    def test_duplicate_rows_do_not_inflate_sequence_gate(self):
        chain=chain_evidence(self.actions())[0]
        row={'game':'a','seed':1,'evidence':{'parent_call':4,'suffix_seed':10,'tool_chains':[chain]}}
        result=chain_gate([row]*20,min_chains=2,min_games=1)
        self.assertFalse(result['passed']);self.assertEqual(result['trajectories'],1)

    def test_sft_gate_cannot_pass_with_roots_but_without_a_real_tool_chain(self):
        from branch_sft_cycle import gate
        row={'id':'a','game':'a','seed':1,'role':'main','native_verified':True,'ppo_eligible':False,
             'supervision_kind':'root-correction','evidence':{}}
        limits={'min_rows':1,'min_root_corrections':1,'min_rows_per_game':1,'min_seeds_per_game':1,
                'min_subagent_rows':0,'min_games':1,'min_tool_chains':1,'min_tool_chain_games':1}
        self.assertFalse(gate([row],limits)['passed'])
        row['evidence']={'tool_chains':chain_evidence(self.actions()),'parent_call':2,'suffix_seed':3}
        self.assertTrue(gate([row],limits)['passed'])

    def test_deferred_model_click_requires_the_immediate_authorized_controller_ack(self):
        actions=self.actions()[:-1]
        actions.append({'model_decisions':[{'sample_id':9,'value':{'op':'tool','name':'click','args':{'x':15,'y':15}}}],
            'trace':{'events':[{'operation':'act','sample_id':9}]},'action':{'tool':'skip'},'last_action':{'ok':True,'tool':'skip'}})
        actions.append({'trace':{'events':[],'action_origin':{'source':'late_grounded_skill'}},
            'action':{'tool':'click'},'last_action':{'ok':True,'tool':'click'}})
        self.assertEqual(len(chain_evidence(actions)),1)
        actions[-1]['trace']['action_origin']['source']='unrelated_controller'
        self.assertEqual(chain_evidence(actions),[])


if __name__=='__main__':unittest.main()
