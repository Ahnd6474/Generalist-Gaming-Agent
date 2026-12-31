import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from human_input_program import observed_program,project_pointer
from human_sft_data import choose_rows


def event(kind,t,keys=(),buttons=(),**extra):
    return dict(kind=kind,active_elapsed_s=t,active_segment=0,keys=list(keys),buttons=list(buttons),**extra)


def point(e):return {'x':e['pointer'][0],'y':e['pointer'][1]} if e.get('pointer') else None


class ObservedInputTests(unittest.TestCase):
    def test_css_boundary_projects_to_last_native_pixel(self):
        self.assertEqual(project_pointer([1652,1530],{'width':2880,'height':1530},(2880,1530)),{'x':1652,'y':1529})
    def test_key_release_runs_at_observed_time_in_real_native_scheduler(self):
        from gga.inputs import Inputs
        from gga import lockstep
        target,proof=observed_program(event('keydown',1,['ArrowDown'],pointer=[43,313]),
            [event('keyup',1.8,event_id=2)],point=point)
        self.assertNotIn('x',target['args']['steps'][0])
        self.assertEqual(target['args']['steps'][0]['duration_ms'],800)
        self.assertEqual(target['args']['steps'][-1]['keys'],[])
        self.assertEqual(proof['observed_transition_event_ids'],[2])
        async def check():
            host=SimpleNamespace(frame=0,episode_frame=0,frame_limit=None,elapsed=lambda:0)
            native=Inputs(host)
            async def apply(s):native.keys=set(s['keys']);native.buttons=set(s['buttons'])
            native.apply=apply
            await native._lock_start(target['args']['steps'],'sequence')
            self.assertEqual(native.keys,{'ArrowDown'})
            host.frame=round(.8*lockstep.FPS)
            await native._lock_apply_due()
            self.assertEqual(native.keys,set())
        asyncio.run(check())

    def test_partial_release_preserves_other_observed_keys(self):
        target,_=observed_program(event('keydown',0,['w','Space']),
            [event('keyup',.3,['Space'],event_id=1),event('keyup',.7,event_id=2)],point=point)
        self.assertEqual([s['keys'] for s in target['args']['steps']],[['Space','w'],['Space'],[]])

    def test_drag_retains_motion_and_only_observed_button_release(self):
        target,_=observed_program(event('pointerdown',0,buttons=['left'],pointer=[1,2]),
            [event('pointermove',.2,buttons=['left'],pointer=[8,9]),
             event('pointerup',.4,pointer=[10,11],event_id=2)],point=point)
        self.assertEqual([s.get('x') for s in target['args']['steps']],[1,8,10])
        self.assertEqual(target['args']['steps'][-1]['buttons'],[])

    def test_completed_release_does_not_bundle_the_next_unrelated_click(self):
        up=event('pointerup',.2,pointer=[10,11],event_id=2)
        later=event('pointerdown',.3,buttons=['left'],pointer=[100,110],event_id=3)
        target,_=observed_program(event('pointerdown',0,buttons=['left'],pointer=[1,2]),[up,later],point=point)
        self.assertEqual(len(target['args']['steps']),2)
        target,proof=observed_program(up,[later],point=point)
        self.assertEqual(len(target['args']['steps']),1)
        self.assertEqual(target['args']['steps'][0]['buttons'],[])
        self.assertTrue(proof['release_observed'])

    def test_unobserved_release_is_not_invented_and_pause_is_a_boundary(self):
        start=event('keydown',0,['w'])
        target,proof=observed_program(start,[event('pause_state',.2,paused=True),event('keyup',.3)],point=point)
        self.assertEqual(len(target['args']['steps']),1)
        self.assertEqual(target['args']['steps'][0]['keys'],['w'])
        self.assertTrue(proof['terminal_state_persists']);self.assertFalse(proof['invented_release'])
        next_segment=event('keyup',.2);next_segment['active_segment']=1
        target,_=observed_program(start,[next_segment],point=point)
        self.assertEqual(len(target['args']['steps']),1)

    def test_unheld_motion_is_move_and_release_events_are_sampled(self):
        target,_=observed_program(event('pointermove',0,pointer=[12,30]),[],point=point)
        self.assertEqual(target,{'op':'tool','name':'move','args':{'x':12,'y':30}})
        target,_=observed_program(event('pointermove',0,pointer=[12,30]),[],point=point,
            previous_held={'keys':['w']})
        self.assertEqual(target['name'],'sequence')
        self.assertEqual(target['args']['steps'][0]['keys'],[])
        events={'r':{i:event(k,i) for i,k in enumerate(['keydown','keyup','pointermove','pointerup'])}}
        rows=[dict(id=str(i),game='general_pong_v1',source_recording='r',source_event=i,
            source_episode='ep',situation_id='s',active_elapsed_s=i) for i in range(4)]
        selected=choose_rows(rows,events,per_game=4,per_situation=4)
        self.assertTrue({1,3}.issubset({r['source_event'] for r in selected}))


if __name__=='__main__':unittest.main()
