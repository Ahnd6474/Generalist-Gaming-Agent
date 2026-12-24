import copy,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
import training  # noqa: F401 -- Registers the official protocol import path.
from training.tool_ppo_credit import call_credit
from training.action_delta import credit
from training.local_delta import credit as local_credit


CFG={'gamma_per_second':1.,'call_cost':.001,'token_cost':.00001,'time_cost':.00001,'invalid_cost':.01}


def transition(i,ids=(),*,phase=None,origin=None,reward=0,ok=True,status=None):
    source={'start':'host_tool_experiment_release','act':'host_tool_experiment_primitive',
        'wait':'host_tool_experiment_wait','finish':'host_tool_experiment_release'}.get(phase,'delegating_agent')
    meta={'source':source}
    if phase:meta.update(experiment_phase=phase,origin_sample_id=origin,experiment_status=status)
    return {'step':i,'elapsed_s':i*.2,'duration_s':.2,'sample_ids':list(ids),
        'action':{'tool':'skip' if phase=='wait' else 'sequence' if phase in {'start','finish'} else 'press_key',
            'params':{},'meta':meta},'execution':{'ok':ok,'error':None if ok else 'input failed'},
        'score_delta':reward,'game_reward_valid':True,'inference_s':.01,
        'trace':{'status':'complete','control_owner':1,'events':[
            {'sample_id':sid,'frame_id':1,'operation':'tool','tool_call':{'name':'run_skill' if sid==origin else 'vision'}} for sid in ids]},
        'calls':[{'sample_id':sid,'role':'main','generated_token_ids':[1,2],'latency_s':.1} for sid in ids]}


class OptionCreditTests(unittest.TestCase):
    def test_neutral_start_does_not_own_progress_and_real_steps_keep_the_sampled_chain(self):
        rows=[transition(0,[10]),transition(1,[11,12],phase='start',origin=12,reward=5),
            transition(2,phase='act',origin=12,reward=1),transition(3,phase='wait',origin=12,reward=2),
            transition(4,phase='finish',origin=12,reward=1,status='completed'),transition(5,[13],reward=4)]
        ledger=call_credit(rows,CFG)
        expected=[[10],[],[11,12],[11,12],[11,12],[13]]
        self.assertEqual([r['effect_owner_sample_ids'] for r in ledger['intervals']],expected)
        events=[{'valid':True,'reward':r['score_delta'],'local_units':r['score_delta']} for r in rows]
        result=credit(rows,events,ledger,{})
        self.assertEqual([r['effect_owner_sample_ids'] for r in result['intervals']],expected)
        local=local_credit(rows,events,ledger,{})
        self.assertEqual(set(local['samples']),{'10','11','12','13'})
        self.assertAlmostEqual(sum(s['partial_return'] for s in local['samples'].values()),8.)

    def test_failed_or_abandoned_request_cannot_claim_later_foreign_control(self):
        for rejected_primitive in (False,True):
            rows=[transition(0,[1],phase='start',origin=1)]
            if rejected_primitive:rows.append(transition(1,phase='act',origin=1,ok=False))
            rows += [transition(2,phase='finish',origin=1,status='uncertain'),transition(3,[2],reward=10)]
            ledger=call_credit(rows,CFG);events=[{'valid':True,'reward':r['score_delta']} for r in rows]
            result=credit(rows,events,ledger,{})
            self.assertEqual(result['intervals'][-1]['effect_owner_sample_ids'],[2])
            self.assertIsNone(result['samples']['1']['anchor'])
            self.assertGreater(ledger['calls'][0].get('delayed_rejection_cost',0),0)

    def test_orphan_host_owner_is_rejected_not_invented_as_a_training_sample(self):
        rows=[transition(0,[1]),transition(1,phase='act',origin=999,reward=1)]
        with self.assertRaisesRegex(ValueError,'originating'):call_credit(rows,CFG)


class HybridHarnessTests(unittest.TestCase):
    def test_cleanup_release_is_not_a_physical_followup(self):
        from interaction_metrics import physical
        from scripts.curate_interaction_demonstrations import physical as teacher_physical
        neutral={'execution':{'ok':True},'action':{'tool':'sequence','params':{'steps':[{'keys':[],'buttons':[],'duration_ms':0}]}}}
        for check in (physical,teacher_physical):
            self.assertFalse(check(neutral))
            action=copy.deepcopy(neutral);action['action']['params']['steps'][0]['keys']=['Space']
            self.assertTrue(check(action))
            action['execution']['ok']=False;self.assertFalse(check(action))

    def test_cached_face_information_is_not_a_visible_state_change(self):
        from scene_tools import SceneTools
        from tests.test_interaction_harness import observation,objects
        scene=SceneTools()
        first={**objects()[0],'state':'hidden','selectable':True}
        scene.observe(observation(),[first]);tid=scene.track_objects()['tracks'][0]['track_id']
        scene.snapshot('before')
        scene.observe(observation(4),[{**first,'face_group':'cached-face'}])
        self.assertNotEqual(scene.verify('before','object_state_changed',tid)['status'],'succeeded')
        scene.observe(observation(8),[{**first,'state':'revealed','selectable':False}])
        self.assertEqual(scene.verify('before','object_state_changed',tid)['status'],'succeeded')

    def test_evaluation_view_does_not_consume_or_disable_learner_experience(self):
        from tests.test_eval_inference import toy_policy,request
        from eval_inference import EvaluationPolicyView
        from structured_actions import complete
        parent=toy_policy();parent.supports_tool_ppo=True
        view=EvaluationPolicyView(parent,1957000)
        view.complete(request())
        self.assertEqual(parent.samples,[]);self.assertEqual(parent.calls,[])
        self.assertIsNone(view.samples[-1].inputs)
        complete(parent,request())
        self.assertTrue(parent.supports_tool_ppo)
        self.assertTrue(parent.samples[-1].inputs)
        self.assertIsNotNone(parent.samples[-1].old_logps)

    def test_existing_paddle_controller_still_runs_between_model_calls(self):
        from agent_runtime import make_agent
        from tests.test_interaction_harness import Backend
        from tests.test_grounded_tools import picture
        from gga.protocol import tools
        response={'op':'tool','name':'track_paddle','args':{'duration_ms':500}}
        baseline=make_agent(Backend([response]));hybrid=make_agent(Backend([response]),interaction=True)
        for frame in (4,8):
            obs=picture(ball=(220+(frame-4)*2,500),frame=frame,t=frame/20)
            a=baseline.step(obs,tools(800,900));b=hybrid.step(obs,tools(800,900))
            self.assertEqual((a.tool,a.params),(b.tool,b.params))
        self.assertEqual(b.meta['source'],'host_tool_paddle_track')
        self.assertIn('track_paddle',hybrid.toolbox.schemas(obs))
        self.assertIn('track_objects',hybrid.toolbox.schemas(obs))

    def test_sft_keeps_exact_recorded_tool_result_and_inference_schema(self):
        from agent_runtime import make_agent
        from interaction_supervision import prepare_rows
        from skill_runtime import VERSION
        from tests.test_interaction_harness import Backend,observation
        from gga.protocol import tools
        target={'op':'tool','name':'press_key','args':{'key':'Enter'}}
        backend=Backend([{'op':'tool','name':'track_objects','args':{}},target])
        agent=make_agent(backend,interaction=True);agent.step(observation(),tools(200,160))
        request=backend.requests[-1]
        row={'id':'actual','game':'test','role':'main','messages':request['messages'],'target':target,
            'response_schema':request['response_schema'],'interaction_harness':VERSION,'request_metadata':request['metadata']}
        prepared=prepare_rows([row])[0]
        self.assertEqual(prepared['messages'],request['messages'])
        self.assertEqual(prepared['response_schema'],request['response_schema'])
        self.assertTrue(request['metadata']['autonomous_game_controllers'])


if __name__=='__main__':unittest.main()
