import copy
import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'kaggle'))
import training  # noqa: F401 -- Registers the official protocol import path.
from gga.protocol import Observation, tools
from PIL import Image, ImageDraw
from scene_tools import SceneTools
from goal_skills import GoalSkills
from agent_runtime import make_agent, payloads
from skill_runtime import install_classes, tool_cards
from structured_actions import validate_target


def observation(frame=0, x=30, ack=None, blank=False):
    image = Image.new('RGB', (200, 160), 'black')
    if not blank:
        ImageDraw.Draw(image).rectangle((x, 40, x+10, 50), fill='red')
    stream = io.BytesIO(); image.save(stream, format='PNG')
    return Observation(stream.getvalue(), frame/20, frame=frame,
        info={'width': 200, 'height': 160, 'fps': 20, 'remaining_s': 30,
            'description': 'Unfamiliar visual task', 'controls': 'Enter begins. ArrowRight moves. Click an object.'},
        last_action=ack or {})


def objects(x=30):
    return [{'kind': 'unknown_region', 'box': [x, 40, x+10, 50]}]


class Backend:
    def __init__(self, responses):
        self.responses = iter(responses); self.requests = []

    def complete(self, request):
        self.requests.append(copy.deepcopy(request))
        value = next(self.responses)
        validate_target(value, request['response_schema'])
        return {'_sample_id': len(self.requests), 'choices': [{'message': {'content': json.dumps(value)}}]}


class SceneTests(unittest.TestCase):
    def test_tracks_prediction_displacement_and_loss_are_public_and_conservative(self):
        scene = SceneTools(); scene.observe(observation(), objects())
        tid = scene.track_objects()['tracks'][0]['track_id']
        scene.snapshot('before')
        scene.observe(observation(4, 35), objects(35))
        track = next(t for t in scene.track_objects()['tracks'] if t['track_id'] == tid)
        self.assertAlmostEqual(track['velocity_px_s'][0], 25)
        self.assertEqual(track['predicted_center'], [45, 45])
        self.assertEqual(scene.verify('before', 'object_displaced', tid, axis='x', minimum=3)['status'], 'succeeded')
        self.assertIn('causality', scene.effect('before'))
        scene.observe(observation(40, blank=True), [])
        self.assertFalse(scene.track_objects()['tracks'])
        self.assertEqual(scene.verify('before', 'object_displaced', tid)['status'], 'uncertain')

    def test_ambiguous_crossing_does_not_reuse_arbitrary_identity(self):
        scene = SceneTools(); scene.observe(observation(blank=True), objects(30)+objects(50))
        old = set(scene.tracks)
        scene.observe(observation(4, blank=True), objects(40))
        visible = {k for k, v in scene.tracks.items() if v['visible']}
        self.assertFalse(old & visible)

    def test_history_from_protocol_can_bridge_a_slow_model_call(self):
        scene = SceneTools(); scene.observe(observation(), objects())
        tid = next(iter(scene.tracks))
        current = observation(16, 50)
        current.history = [(f/20, observation(f, x).image) for f,x in [(4,35),(8,40),(12,45)]]
        def detector(obs):
            return [('unknown_region', [30+obs.frame*1.25, 40, 40+obs.frame*1.25, 50])]
        scene.observe(current, objects(50), detector=detector)
        self.assertEqual(scene.tracks[tid]['samples'], 5)

    def test_no_fresh_frame_empty_ocr_and_pixel_change_cannot_fake_success(self):
        scene = SceneTools(ocr=lambda image: [])
        scene.observe(observation(), objects()); scene.snapshot('before', True)
        self.assertEqual(scene.verify('before', 'text_disappeared', 'Start')['status'], 'uncertain')
        scene.observe(observation(4, 50), objects(50))
        self.assertEqual(scene.verify('before', 'text_disappeared', 'Start')['status'], 'uncertain')
        self.assertEqual(scene.verify('before', 'image_change')['status'], 'uncertain')

    def test_new_episode_clears_snapshots_and_ocr_cache(self):
        scene = SceneTools(); scene.observe(observation(4), objects()); scene.snapshot('old')
        scene.observe(observation(), objects())
        self.assertFalse(scene.snapshots)


class OptionTests(unittest.TestCase):
    def setup_skill(self, **args):
        scene = SceneTools(); obs = observation(); scene.observe(obs, objects())
        skill = GoalSkills(scene)
        tid = next(iter(scene.tracks))
        skill.start({'mode': 'probe', 'actions': [{'tool': 'press_key', 'params': {'key': 'ArrowRight', 'hold_ms': 50}}],
            **args}, obs)
        return scene, skill, tid

    def advance(self, scene, skill, frame, x, tool='press_key'):
        obs = observation(frame, x, {'tool': tool, 'ok': True})
        scene.observe(obs, objects(x))
        return skill.tick(obs)

    def test_probe_requires_two_distinct_frames_and_dispatch_ack(self):
        scene, skill, tid = self.setup_skill(goal={'kind': 'object_displaced', 'query': 'unused', 'axis': 'x', 'minimum': 3})
        skill.active['goal']['query'] = tid
        first = self.advance(scene, skill, 4, 30)
        self.assertEqual(first[0].tool, 'press_key')
        self.advance(scene, skill, 8, 35)
        self.advance(scene, skill, 8, 35)  # duplicate cannot confirm
        self.assertIsNotNone(skill.active)
        _, returned = self.advance(scene, skill, 12, 40, tool='skip')
        self.assertEqual(returned['result']['status'], 'predicate_observed')
        skill.remember('move-right', returned['result']['experiment_id'])
        self.assertFalse(skill.remember('another', returned['result']['experiment_id'])['learned_weights'])
        skill.start({'mode': 'replay', 'name': 'move-right'}, observation(16,40))
        self.assertEqual(skill.active['actions'][0]['tool'], 'press_key')

    def test_pixel_change_completes_experiment_without_claiming_success(self):
        scene, skill, _ = self.setup_skill()
        self.advance(scene, skill, 4, 30)
        self.advance(scene, skill, 8, 35)
        _, result = self.advance(scene, skill, 12, 40, tool='skip')
        self.assertEqual(result['result']['status'], 'completed')
        self.assertEqual(result['result']['predicate']['status'], 'uncertain')

    def test_stale_target_and_long_or_unbounded_inputs_are_refused(self):
        scene, skill, _ = self.setup_skill()
        skill.cancel(observation())
        for action in [ {'tool':'press_key','params':{'key':'ArrowRight','hold_ms':1001}},
            {'tool':'sequence','params':{'steps':[{'keys':['ArrowRight'],'duration_frames':40}]}},
            {'tool':'key_down','params':{'key':'ArrowRight'}}]:
            with self.assertRaises(ValueError):
                skill.start({'actions':[action]}, observation())
        skill.start({'actions':[{'tool':'click','params':{},'target_slot':'target'}],
            'bindings':{'target':'missing'}}, observation())
        _, result = self.advance(scene, skill, 4, 30)
        self.assertEqual(result['result']['status'], 'uncertain')

    def test_bound_pointer_is_regrounded_and_old_absolute_replay_is_refused(self):
        scene, skill, tid = self.setup_skill(); skill.cancel(observation())
        skill.start({'actions':[{'tool':'click','params':{},'target_slot':'target'}],
            'bindings':{'target':tid}}, observation())
        action,_ = self.advance(scene, skill, 4, 40)
        self.assertEqual(action.params['x'], 45)
        self.advance(scene, skill, 8, 40, tool='click')
        _, result = self.advance(scene, skill, 12, 40, tool='skip')
        skill.remember('click-region', result['result']['experiment_id'])
        skill.start({'mode':'replay','name':'click-region','bindings':{'target':tid}}, observation(16,40))
        skill.cancel(observation(16,40))
        skill.library['bad']={'actions':[{'tool':'click','params':{'x':20,'y':30}}]}
        with self.assertRaisesRegex(ValueError,'absolute'):
            skill.start({'mode':'replay','name':'bad'}, observation(16,40))

    def test_timeout_and_failed_dispatch_release_and_cannot_be_saved(self):
        scene, skill, _ = self.setup_skill(duration_ms=300)
        self.advance(scene, skill, 4, 30)
        action,result = self.advance(scene, skill, 16, 30)
        self.assertEqual(result['result']['status'], 'uncertain')
        self.assertEqual(action.params['steps'][-1]['keys'], [])
        with self.assertRaises(ValueError):skill.remember('bad', result['result']['experiment_id'])
        scene, skill, _ = self.setup_skill()
        obs=observation(4,ack={'tool':'sequence','ok':False,'error':'refused'})
        _,result=skill.tick(obs)
        self.assertEqual(result['result']['status'], 'failed')


class RuntimeTests(unittest.TestCase):
    def test_nested_experiment_schema_accepts_real_decoder_character_path(self):
        from lmformatenforcer import JsonSchemaParser,CharacterLevelParserConfig
        from structured_actions import operation_schema,order_required
        cards=tool_cards(observation().info,ocr=True)
        schema=operation_schema(cards,[],'main')
        value={'op':'tool','name':'run_skill','args':{'mode':'probe',
            'actions':[{'tool':'click','params':{},'target_slot':'target'}],
            'bindings':[{'slot':'target','track_id':'track_123'}],
            'goal':{'kind':'object_displaced','target_slot':'target','axis':'x','minimum':3}}}
        parser=JsonSchemaParser(schema,config=CharacterLevelParserConfig(force_json_field_order=True))
        for char in json.dumps(order_required(value,schema),separators=(',',':')):
            self.assertIn(char,parser.get_allowed_characters())
            parser=parser.add_character(char)
        self.assertTrue(parser.can_end())
        for invalid in ({'mode':'probe'},{'mode':'plan'},
                {'mode':'probe','actions':[]},{'mode':'replay'},
                {'mode':'probe','actions':[{'tool':'press_key','params':{'key':'Enter'}}]*2}):
            with self.assertRaises(ValueError):validate_target(invalid,cards['run_skill']['parameters'])
        for invalid in [
            {'op':'tool','name':'run_skill','args':{'mode':'probe'}},
            {'op':'tool','name':'run_skill','args':{'mode':'probe','actions':[{'tool':'click','params':{}}]}},
            {'op':'tool','name':'run_skill','args':{'mode':'probe','actions':[{'tool':'sequence','params':{'steps':[{}]}}]}}]:
            parser=JsonSchemaParser(schema,config=CharacterLevelParserConfig(force_json_field_order=True))
            rejected=False
            for char in json.dumps(invalid,separators=(',',':')):
                if char not in parser.get_allowed_characters():rejected=True;break
                parser=parser.add_character(char)
            self.assertTrue(rejected,'decoder must reject incomplete executable arguments')

    def test_schema_advertises_only_existing_replay_snapshot_and_experiment_ids(self):
        _,Tool=install_classes();box=Tool();obs=observation();box.observe(obs)
        cards=box.cards(obs)
        self.assertNotIn('verify_transition',cards)
        self.assertNotIn('remember_skill',cards)
        self.assertFalse(any(b['properties']['mode']['enum']==['replay'] for b in cards['run_skill']['parameters']['oneOf']))
        box.call('scene_snapshot',{'name':'before'},obs)
        cards=box.cards(obs)
        valid={'snapshot_id':'before','kind':'image_change'}
        validate_target(valid,cards['verify_transition']['parameters'])
        with self.assertRaises(ValueError):
            validate_target({**valid,'snapshot_id':'invented'},cards['verify_transition']['parameters'])
        with self.assertRaises(ValueError):
            validate_target({'mode':'probe','actions':[{'tool':'press_key','params':{'key':'Space'}}]},cards['run_skill']['parameters'])
        value={'mode':'probe','actions':[{'tool':'sequence','params':{'steps':[{'keys':['ArrowRight'],'duration_ms':100}]}}]}
        validate_target(value,cards['run_skill']['parameters'])
        box.call('run_skill',value,obs)

    def test_probe_executes_then_returns_effects_to_same_main(self):
        backend = Backend([
            {'op':'tool','name':'run_skill','args':{'mode':'probe','prediction':'right changes the scene',
                'actions':[{'tool':'press_key','params':{'key':'ArrowRight','hold_ms':50}}]}},
            {'op':'tool','name':'press_key','args':{'key':'Enter','hold_ms':50}}])
        agent = make_agent(backend, interaction=True)
        action = agent.step(observation(), tools(200,160))
        self.assertEqual(action.tool, 'sequence')  # initial release, not a fake primitive
        action = agent.step(observation(4,ack={'tool':'sequence','ok':True}), tools(200,160))
        self.assertEqual(action.tool, 'press_key')
        action = agent.step(observation(8,35,{'tool':'press_key','ok':True}), tools(200,160))
        self.assertEqual(action.meta['action_origin']['category'], 'experiment_wait')
        action = agent.step(observation(12,40,{'tool':'skip','ok':True}), tools(200,160))
        self.assertIsNone(agent.toolbox.skills.active)
        action = agent.step(observation(16,40,{'tool':'sequence','ok':True}), tools(200,160))
        self.assertEqual(action.tool, 'press_key')
        state,_,_=payloads(backend.requests[-1]['messages'])
        result=next(v['result'] for v in reversed(state['returned_results']) if v.get('tool')=='run_skill')
        self.assertEqual(result['status'],'completed')
        self.assertEqual(backend.requests[-1]['metadata']['agent_role'],'main')
        contract=state['response_contract']
        self.assertNotIn('navigate_maze',contract['allowed_tools'])
        self.assertNotIn('find_ui',contract['allowed_tools'])
        self.assertIn('run_skill',contract['allowed_tools'])
        self.assertEqual(len(backend.requests),2)

    def test_tool_reads_cache_without_yielding_skip_and_models_remain_independent(self):
        _, Tool = install_classes()
        box = Tool(); other=Tool(); obs=observation()
        box.observe(obs); box.call('scene_snapshot',{'name':'s'},obs)
        first,_=box.call('track_objects',{},obs)
        second,action=box.call('track_objects',{},obs)
        self.assertIsNone(action);self.assertTrue(second['cache_hit'])
        self.assertEqual(first['tracks'],second['tracks'])
        self.assertFalse(other.scene.snapshots)
        box.call('help',{'name':'run_skill'},obs)

    def test_history_detections_do_not_reuse_cached_current_ball_position(self):
        from tests.test_grounded_tools import picture
        _,Tool=install_classes();box=Tool()
        frames=[picture(ball=(220+5*i,500),t=.2+.2*i,frame=4+4*i) for i in range(4)]
        box.observe(frames[0]);box.call('track_objects',{},frames[0])
        current=frames[-1]
        current.history=[(obs.elapsed_s,obs.image) for obs in frames[1:-1]]
        box.observe(current)
        balls=[t for t in box.scene.tracks.values() if t['kind']=='ball' and t['visible']]
        self.assertEqual(len(balls),1)
        self.assertGreater(balls[0]['samples'],2)
        self.assertGreater(balls[0]['velocity_px_s'][0],15)
        self.assertLess(balls[0]['velocity_px_s'][0],35)

    def test_missing_goal_query_and_ocr_failure_do_not_crash_service(self):
        def failed_ocr(image):raise RuntimeError('OCR worker unavailable')
        _,Tool=install_classes(ocr=failed_ocr);box=Tool();obs=observation();box.observe(obs)
        base={'mode':'probe','actions':[{'tool':'press_key','params':{'key':'Enter'}}]}
        with self.assertRaises(ValueError):
            box.call('run_skill',{**base,'goal':{'kind':'text_appeared'}},obs)
        box.call('run_skill',{**base,'goal':{'kind':'text_appeared','query':'Ready'}},obs)
        next_obs=observation(4,ack={'tool':'sequence','ok':True});box.observe(next_obs)
        action,result=box.service(next_obs)
        self.assertEqual(result['result']['status'],'failed')
        self.assertEqual(action.params['steps'][-1]['buttons'],[])

    def test_role_permissions_budget_and_episode_reset(self):
        backend=Backend([{'op':'tool','name':'press_key','args':{'key':'Enter'}},
            {'op':'tool','name':'press_key','args':{'key':'Enter'}}])
        agent=make_agent(backend,interaction=True)
        agent.step(observation(8),tools(200,160))
        agent.toolbox.scene.snapshot('old') if agent.toolbox.scene.obs else None
        agent.toolbox.skills.library['old']={}
        agent.step(observation(),tools(200,160))
        self.assertFalse(agent.toolbox.skills.library)
        frame=agent._frame('coach','look')
        req=agent.build_agent_request(observation(),tools(200,160),frame,0)
        branches=req['response_schema']['oneOf']
        self.assertFalse(any(b['properties']['op']['enum']==['tool'] for b in branches))
        # Last internal call keeps executable experiments; read-only polling is removed.
        agent.last_trace={'events':[{}, {}, {}]}
        req=agent.build_agent_request(observation(),tools(200,160),agent.stack[0],0)
        state,_,_=payloads(req['messages'])
        self.assertIn('run_skill',state['response_contract']['allowed_tools'])
        self.assertNotIn('track_objects',state['response_contract']['allowed_tools'])


if __name__ == '__main__':
    unittest.main()
