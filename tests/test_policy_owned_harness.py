import copy
import json
import unittest
from unittest.mock import patch
from human_play.paths import configure_runtime,RUNTIME
configure_runtime()
import sys
sys.path.insert(0,str(RUNTIME))
from tests.test_interaction_harness import observation
from gga.protocol import tools,validate
from agent_runtime import make_agent
from policy_owned_harness import install_classes,VERSION


class Backend:
    def __init__(self,values):self.values=iter(values);self.calls=[];self.samples=[];self.requests=[]
    def complete(self,request):
        self.requests.append(copy.deepcopy(request));value=next(self.values)
        sid=len(self.calls)+1;response={'_sample_id':sid,'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}]}
        self.calls.append({'sample_id':sid,'request':copy.deepcopy(request),'response':copy.deepcopy(response)})
        return response


class PolicyOwnedTests(unittest.TestCase):
    def test_game_actions_do_not_call_solvers_snap_or_extend(self):
        cases=[('Match pairs of cards','Click a card',{'op':'tool','name':'click','args':{'x':43,'y':61}}),
            ('Shoot moving targets','Click moving targets',{'op':'tool','name':'click','args':{'x':17,'y':30}}),
            ('Paddle and ball','Move mouse pointer to steer paddle',{'op':'tool','name':'move','args':{'x':9,'y':35}}),
            ('Spaceship shooting','Hold Space to fire',{'op':'tool','name':'sequence','args':{'steps':[{'keys':['Space'],'duration_ms':500}]}})]
        for description,controls,value in cases:
            with self.subTest(description=description):
                backend=Backend([value]);agent=make_agent(backend,interaction=True);obs=observation()
                obs.info.update(description=description,controls=controls)
                with (patch('submission.visual_motor.VisualMotor.prepare',side_effect=AssertionError('implicit motor')),
                     patch('submission.visual_motor.VisualMotor.cached',side_effect=AssertionError('implicit lease')),
                     patch('submission.visual_motor.PairMemory.choose',side_effect=AssertionError('card solver')),
                     patch('submission.grounded_tools.GroundedToolbox.observe',side_effect=AssertionError('hidden card memory')),
                     patch('ui_grounding.refine_click',side_effect=AssertionError('implicit snap'))):
                    action=agent.step(obs,tools(obs.info['width'],obs.info['height']))
                self.assertEqual(action.tool,value['name'])
                self.assertEqual(action.params,validate(value['name'],value['args'],obs.info['width'],obs.info['height']))
                self.assertEqual(action.meta['action_policy'],VERSION)
                self.assertTrue(action.meta['model_action_audit']['unchanged'])
                self.assertFalse(backend.requests[0]['metadata']['autonomous_game_controllers'])

    def test_every_new_primitive_is_a_new_model_choice(self):
        values=[{'op':'tool','name':'click','args':{'x':11,'y':12}},
            {'op':'tool','name':'click','args':{'x':71,'y':29}}]
        backend=Backend(values);agent=make_agent(backend,interaction=True)
        obs=observation();obs.info.update(description='Match pairs of cards',controls='Click a card')
        a=agent.step(obs,tools(200,160))
        bobs=observation(4,ack={'tool':'click','ok':True});bobs.info.update(obs.info)
        b=agent.step(bobs,tools(200,160))
        self.assertEqual(len(backend.calls),2);self.assertEqual(a.params['x'],11);self.assertEqual(b.params['x'],71)

    def test_general_tools_remain_but_game_solvers_are_not_callable(self):
        _,Toolbox=install_classes(ocr=lambda image:[]);box=Toolbox();obs=observation()
        obs.info.update(description='Memory cards, maze and paddle',controls='Click cards; arrow keys move; walls block')
        box.observe(obs);names=set(box.schemas(obs))
        self.assertTrue({'notes','vision','crop','find_ui','track_objects','run_skill','object_action'}<=names)
        box.call('scene_snapshot',{'name':'before','include_texts':False},obs)
        self.assertIn('verify_transition',box.schemas(obs))
        self.assertFalse({'navigate_maze','track_paddle'}&names)
        for name in ['navigate_maze','track_paddle']:
            with self.assertRaises(ValueError):box.call(name,{},obs)
        box.call('notes',{'key':'seen-card','value':'Observed red card at 11,12'},obs)
        self.assertEqual(box.call('notes',{'key':'seen-card'},obs)[0]['value'],'Observed red card at 11,12')

    def test_no_hidden_card_identity_is_exported_automatically(self):
        _,Toolbox=install_classes();box=Toolbox();obs=observation()
        box.detect=lambda o:[('card',[10,10,30,30])]
        box.pairs.seen={0:object()};box.pairs.matched={0}
        with patch.object(box.pairs,'observe',side_effect=AssertionError('automatic memory')):box.observe(obs)
        obj=box.vision_result(obs)['objects'][0]
        self.assertNotIn('face_group',obj);self.assertNotIn('seen_before',obj)
        self.assertEqual(box.notes,{})

    def test_selected_object_tool_uses_only_the_selected_id(self):
        _,Toolbox=install_classes();box=Toolbox();obs=observation()
        box.detect=lambda o:[('region',[10,10,30,30]),('region',[100,50,120,70])]
        box.observe(obs);selected=box.objects[-1]['id']
        result,wait=box.call('object_action',{'object_id':selected,'mode':'click'},obs)
        self.assertEqual(wait.tool,'skip')
        fresh=observation(4,ack={'tool':'skip','ok':True});box.observe(fresh)
        action,result=box.service(fresh)
        self.assertEqual(action.params['x'],110);self.assertEqual(action.params['y'],60)
        self.assertEqual(action.meta['explicitly_selected_object_id'],selected)

    def test_legacy_autonomous_opt_in_is_rejected(self):
        from skill_runtime import install_classes as factory
        with self.assertRaisesRegex(ValueError,'removed'):factory(preserve_controllers=True)

    def test_executed_action_audit_rejects_implicit_controls(self):
        from policy_owned_harness import audit_actions
        row={'action':{'tool':'click','params':{'x':1,'y':2},'meta':{'action_policy':VERSION,
            'source':'delegating_agent','model_action_audit':{'unchanged':True}}},'execution':{'ok':True}}
        self.assertEqual(audit_actions([row])['unchanged_model_actions'],1)
        bad=copy.deepcopy(row);bad['action']['meta']['ui_grounding']={'requested':[1,2],'executed':[9,9]}
        with self.assertRaises(ValueError):audit_actions([bad])
        bad=copy.deepcopy(row);bad['action']['meta'].pop('model_action_audit')
        with self.assertRaises(ValueError):audit_actions([bad])


if __name__=='__main__':unittest.main()
