import copy,io,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
import training  # noqa: F401 -- Registers the official protocol import path.
from gga.protocol import tools
from PIL import Image,ImageDraw
from context_budget import compact
from tests.test_context_budget import request,state


class ExperimentContextTests(unittest.TestCase):
    def test_paged_effect_retains_originals_and_reserves_context(self):
        from context_budget import encode_with_budget
        from types import SimpleNamespace
        from goal_skills import GoalSkills
        req=request();value=state(req)
        results=[{'experiment_id':f'experiment_{i}','status':'completed','goal':{'kind':'image_change'},
            'predicate':{'status':'uncertain'},'dispatches':[{'acknowledged':True}],
            'effect':{'movements':[{'track_id':f'track_{j}','displacement_px':[j+i,j-i],
                'prior_velocity_prediction_px':[0.,0.],'prediction_residual_px':[j+i,j-i]} for j in range(32)]}} for i in (1,2)]
        original=copy.deepcopy(results)
        value['returned_results']=[{'tool':'run_skill','result':copy.deepcopy(r)} for r in results]
        value['interaction_state']={'recent_experiments':copy.deepcopy(results),
            'experiment_result_store':{'tool':'inspect_experiment','available_ids':[r['experiment_id'] for r in results]}}
        req['messages'][1]['content'][0]['text']=json.dumps(value)
        encode=lambda r:{'input_ids':SimpleNamespace(shape=(1,len(r['messages'][1]['content'][0]['text'])//2+100))}
        level3,_=compact(req,3);limit=encode(level3)['input_ids'].shape[-1]+200
        self.assertGreater(encode(compact(req,2)[0])['input_ids'].shape[-1]+200,limit)
        encode_with_budget(req,encode,limit)
        self.assertEqual(req['metadata']['context_budget']['representation_level'],3)
        self.assertTrue(req['metadata']['context_budget']['public_evidence_paged'])
        self.assertEqual(state(req)['memory'],value['memory'])
        skill=GoalSkills(None);skill.runs={r['experiment_id']:{'result':r} for r in results}
        for stored,ref in zip(results,state(req)['returned_results']):
            args=ref['result']['effect']['retrieve']['args'];items=[]
            for offset in range(0,32,4):
                page=skill.inspect(args['experiment_id'],'effect',offset,4)
                items+=page['value']['movements']
            self.assertEqual(items,stored['effect']['movements'])
            self.assertEqual(ref['result']['dispatches'],stored['dispatches'])
        self.assertEqual(results,original)
        with self.assertRaises(ValueError):skill.inspect('other_episode','effect')
        with self.assertRaises(ValueError):skill.inspect('experiment_1','effect',0,32)
        # Without an actual store capability, evidence is never silently paged.
        no_store=copy.deepcopy(value);no_store['interaction_state'].pop('experiment_result_store')
        clean=request();clean['messages'][1]['content'][0]['text']=json.dumps(no_store)
        unchanged,_=compact(clean,3)
        self.assertIn('movements_table',state(unchanged)['returned_results'][0]['result']['effect'])

    def test_recursively_unpacked_runtime_requires_its_pinned_manifest(self):
        from context_budget_evaluation import verify_input
        from pipeline_common import sha
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);runtime=root/'trace-runtime';runtime.mkdir()
            (runtime/'runtime-manifest.json').write_text('{"files_sha256":{}}')
            (root/'policy.json').write_text('{"version":944}')
            spec={'files_sha256':{'policy.json':sha(root/'policy.json'),'trace-runtime.zip':'missing-archive'},
                'runtime_manifest_sha256':sha(runtime/'runtime-manifest.json')}
            verify_input(root,spec,runtime)
            (runtime/'runtime-manifest.json').write_text('{}')
            with self.assertRaises(ValueError):verify_input(root,spec,runtime)

    def test_run_result_and_recent_experiment_share_one_compressed_evidence(self):
        req=request();value=state(req)
        effect={'movements':[{'track_id':f'track_{i}','displacement_px':[1.123456789,2.987654321],
            'prior_velocity_prediction_px':[3.123456789,4.987654321],'prediction_residual_px':[5.123456789,6.987654321]} for i in range(32)]}
        result={'experiment_id':'experiment_1','status':'completed','effect':effect,'dispatches':[{'acknowledged':True}],'scope':'not native success'}
        value['returned_results']=[{'agent':'host_tool','tool':'run_skill','result':copy.deepcopy(result)}]
        value['interaction_state']={'recent_experiments':[copy.deepcopy(result)]}
        req['messages'][1]['content'][0]['text']=json.dumps(value)
        packed,changes=compact(req,2);s=state(packed)
        self.assertIn('movements_table',s['returned_results'][0]['result']['effect'])
        self.assertEqual(s['returned_results'][0]['result']['dispatches'],result['dispatches'])
        self.assertEqual(s['interaction_state']['recent_experiments'][0]['result_ref'],'returned_results[0].result')
        self.assertIn('interaction_state.duplicate_experiment_reference',changes)
        self.assertEqual(s['memory'],value['memory'])


class DecisionTests(unittest.TestCase):
    def test_native_sequence_timing_matches_protocol_exactly_one_unit(self):
        from decision_guard import guard
        from agent_runtime import make_agent
        from tests.test_interaction_harness import Backend,observation
        from structured_actions import validate_target
        obs=observation();obs.info['controls']='Enter starts.'
        backend=Backend([{'op':'tool','name':'skip','args':{}}])
        make_agent(backend).step(obs,tools(200,160))
        schema=guard(backend.requests[0],obs,idle_streak=0,visible_objects=[])['response_schema']
        def target(timing):return {'op':'tool','name':'sequence','args':{'steps':[{'keys':['Enter'],**timing}]}}
        validate_target(target({'duration_ms':50}),schema)
        validate_target(target({'duration_frames':1}),schema)
        for timing in ({},{'duration_ms':50,'duration_frames':1}):
            with self.assertRaises(ValueError):validate_target(target(timing),schema)

    def test_object_actions_bind_actual_ids_and_clickable_state(self):
        from decision_guard import guard
        from agent_runtime import make_agent
        from tests.test_interaction_harness import Backend,observation
        from structured_actions import validate_target
        obs=observation();backend=Backend([{'op':'tool','name':'skip','args':{}}])
        # Start with an unguarded schema; the empty fixture scene otherwise
        # correctly removes object_action before this test injects its objects.
        make_agent(backend).step(obs,tools(200,160));req=backend.requests[0]
        objects=[{'id':'v_hidden','state':'hidden','selectable':True},
            {'id':'v_open','state':'revealed','selectable':False}]
        schema=guard(req,obs,idle_streak=0,visible_objects=objects)['response_schema']
        def target(identifier,mode=None):
            args={'object_id':identifier}
            if mode:args['mode']=mode
            return {'op':'tool','name':'object_action','args':args}
        validate_target(target('v_hidden'),schema)
        validate_target(target('v_hidden','click'),schema)
        validate_target(target('v_open','move'),schema)
        for value in [target('track_wrong','click'),target('v_open','click'),target('v_open')]:
            with self.assertRaises(ValueError):validate_target(value,schema)

    def test_unknown_pointer_requires_coordinates_before_button_program(self):
        from skill_runtime import tool_cards
        from structured_actions import validate_target
        from goal_skills import GoalSkills
        from scene_tools import SceneTools
        from tests.test_interaction_harness import observation
        obs=observation();obs.info['controls']='Click a face-down card.'
        schema=tool_cards(obs.info,pointer_known=False)['run_skill']['parameters']
        value={'mode':'probe','actions':[{'tool':'sequence','params':{'steps':[{'buttons':['left'],'duration_ms':100}]}}]}
        with self.assertRaises(ValueError):validate_target(value,schema)
        scene=SceneTools();scene.observe(obs,[]);skill=GoalSkills(scene)
        with self.assertRaisesRegex(ValueError,'known pointer'):skill.start(copy.deepcopy(value),obs)
        pointed=copy.deepcopy(value);pointed['actions'][0]['params']['steps'][0].update(x=50,y=60)
        validate_target(pointed,schema)
        result,_=skill.start(pointed,obs)
        self.assertEqual(result['status'],'pending')
        # Button programs at an already established public pointer remain valid.
        obs.held['pointer']=[50,60]
        validate_target(value,tool_cards(obs.info,pointer_known=True)['run_skill']['parameters'])

    def test_live_agent_counts_raster_noise_and_empty_detections_as_idle(self):
        from agent_runtime import make_agent
        from tests.test_interaction_harness import Backend,observation
        from submission.grounded_tools import GroundedToolbox
        from unittest.mock import patch
        backend=Backend([{'op':'tool','name':'skip','args':{}},{'op':'tool','name':'skip','args':{}},
            {'op':'tool','name':'press_key','args':{'key':'Enter','hold_ms':50}}])
        agent=make_agent(backend,interaction=True)
        with patch.object(GroundedToolbox,'detect',return_value=[]):
            for i in range(3):
                obs=observation(frame=4*(i+1));obs.info['controls']='Enter starts.'
                if i:
                    pic=Image.open(io.BytesIO(obs.image)).convert('RGB');pic.putpixel((0,0),(i,i,i))
                    data=io.BytesIO();pic.save(data,format='PNG');obs.image=data.getvalue()
                action=agent.step(obs,tools(200,160))
        self.assertEqual(action.tool,'press_key')
        self.assertTrue(backend.requests[-1]['metadata']['decision_guard']['idle_commitment'])
        from structured_actions import validate_target
        with self.assertRaises(ValueError):validate_target({'op':'tool','name':'skip','args':{}},backend.requests[-1]['response_schema'])

    def test_card_sized_visual_change_is_not_raster_noise(self):
        from decision_guard import scene_view,same_scene
        a=Image.new('RGB',(800,900),'black');b=a.copy();ImageDraw.Draw(b).rectangle([190,300,280,390],fill='white')
        def data(p):
            f=io.BytesIO();p.save(f,format='PNG');return scene_view(f.getvalue())
        self.assertFalse(same_scene(data(a),data(b)))

    def test_article_is_not_a_key_but_actual_bindings_remain_available(self):
        from submission.public_tools import documented_key
        self.assertFalse(documented_key('a','Click a face-down card, then another.'))
        self.assertFalse(documented_key('a','Hold Space to start a round.'))
        self.assertFalse(documented_key('ArrowDown','Click a face-down card.'))
        self.assertFalse(documented_key('ArrowLeft','Click the left mouse button.'))
        for key,controls in [('a','Press A to move.'),('s','Hold ArrowUp/ArrowDown or W/S to move.'),
            ('n','N starts the next wave.'),('u','U upgrades.'),('3','Press 1/2/3 to choose.'),('d','WASD moves.'),
            ('q','Q drops part of the bag.'),('ArrowRight','Tap ArrowUp/Right/Down/Left.'),('Shift','Hold Shift to boost.')]:
            self.assertTrue(documented_key(key,controls),(key,controls))
        self.assertFalse(documented_key('Space','Backspace restarts.'))
        from skill_runtime import tool_cards
        card=tool_cards({'width':800,'height':900,'controls':'Click a face-down card.'})['run_skill']['parameters']
        def properties(value):
            if isinstance(value,dict):
                yield value.get('properties',{})
                for child in value.values():yield from properties(child)
            elif isinstance(value,list):
                for child in value:yield from properties(child)
        self.assertFalse(any('keys' in fields for fields in properties(card)))

    def test_idle_board_requires_a_model_input_not_an_automatic_click(self):
        from decision_guard import guard
        from agent_runtime import make_agent,payloads
        from tests.test_interaction_harness import Backend,observation
        from structured_actions import validate_target
        obs=observation();obs.info['controls']='Click a face-down card. Restart is on screen.'
        backend=Backend([{'op':'tool','name':'skip','args':{}}]);agent=make_agent(backend,interaction=True)
        agent.step(obs,tools(200,160));req=backend.requests[0]
        guarded=guard(req,obs,idle_streak=2,visible_objects=[{'kind':'card','state':'hidden','selectable':True}])
        allowed=payloads(guarded['messages'])[0]['response_contract']['allowed_tools']
        self.assertNotIn('skip',allowed);self.assertNotIn('press_key',allowed)
        self.assertNotIn('run_skill',allowed)
        child=copy.deepcopy(req);child['metadata']['agent_role']='skill'
        self.assertIn('run_skill',payloads(guard(child,obs,idle_streak=2,visible_objects=[{'state':'hidden'}])['messages'])[0]['response_contract']['allowed_tools'])
        validate_target({'op':'tool','name':'click','args':{'x':50,'y':50}},guarded['response_schema'])
        with self.assertRaises(ValueError):validate_target({'op':'tool','name':'skip','args':{}},guarded['response_schema'])
        # A known input program and a visible unresolved two-object animation
        # retain waiting. No reward/native state is consulted.
        obs.program_left_s=.5
        self.assertIn('skip',payloads(guard(req,obs,idle_streak=9,visible_objects=[{'state':'hidden'}])['messages'])[0]['response_contract']['allowed_tools'])
        obs.program_left_s=0;obs.info['controls']+=' Wait for mismatches to flip back.'
        objects=[{'state':'hidden'},{'state':'revealed'},{'state':'revealed'}]
        self.assertIn('skip',payloads(guard(req,obs,idle_streak=2,visible_objects=objects)['messages'])[0]['response_contract']['allowed_tools'])
        self.assertNotIn('skip',payloads(guard(req,obs,idle_streak=9,visible_objects=objects)['messages'])[0]['response_contract']['allowed_tools'])
        # Real protocol observation after release_inputs: a future neutral
        # watchdog step remains although program_left_s is exactly zero.
        obs.program=[{'keys':[],'buttons':[],'x':None,'y':None,'start_frame':112,'end_frame':312}]
        self.assertNotIn('skip',payloads(guard(req,obs,idle_streak=3,visible_objects=[{'state':'hidden'}])['messages'])[0]['response_contract']['allowed_tools'])
        from decision_guard import pointer_ready
        obs.held['pointer']=[50,50]
        self.assertFalse(pointer_ready(obs,[{'box':[40,40,60,60],'selectable':False}]))
        self.assertTrue(pointer_ready(obs,[{'box':[80,80,100,100],'selectable':False}]))


class MotionTests(unittest.TestCase):
    def picture(self,x,t,frame,ack=None):
        from tests.test_public_tools import obs
        value=obs(x=x,y=400,elapsed=t,frame=frame)
        value.info['controls']='Click moving targets.'
        return value

    def test_public_history_leads_pointer_and_prior_ack_calibrates_latency(self):
        from submission.target_motion import PublicTargetMotion
        from submission.visual_motor import moving_targets,rgb
        motion=PublicTargetMotion();a=self.picture(200,.8,16);b=self.picture(220,1.,20)
        b.history=[(.8,a.image)];motion.observe(b,moving_targets,rgb)
        point,meta=motion.aim(motion.boxes[0],b)
        self.assertTrue(meta['associated']);self.assertGreater(point[0],220)
        self.assertAlmostEqual(meta['velocity_px_s'][0],100,delta=15)
        c=self.picture(240,1.2,24);c.last_action={'tool':'click','ok':True,'run_frame':24,'received_frame':24}
        motion.observe(c,moving_targets,rgb)
        self.assertAlmostEqual(motion.delay,.18,places=3)

    def test_ambiguous_or_old_public_frames_do_not_invent_velocity(self):
        from submission.target_motion import PublicTargetMotion
        from submission.visual_motor import moving_targets,rgb
        motion=PublicTargetMotion();a=self.picture(200,0,0);motion.observe(a,moving_targets,rgb)
        b=self.picture(250,2,40);motion.observe(b,moving_targets,rgb)
        point,meta=motion.aim(motion.boxes[0],b)
        self.assertFalse(meta['associated']);self.assertEqual(meta['lead_px'],[0.,0.])


if __name__=='__main__':unittest.main()
