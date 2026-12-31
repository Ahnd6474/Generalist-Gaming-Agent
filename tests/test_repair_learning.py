import copy
import io
import unittest
from types import SimpleNamespace

from human_play.paths import configure_runtime
configure_runtime()
from repair_rewards import decorate,VERSION
from repair_learning_data import unsafe_target,select_model
from call_advantage import native_ledger

SPEC={'version':VERSION,'start_bonus':.005,'failure_penalty':.025,'menu_cost_per_second':.0002,
      'menu_cost_cap':.01,'menu_grace_seconds':8.,'stagnation_penalty':.001,'stagnation_cap':.015,
      'repeat_threshold':4,'visible_change_max':.003}

def point(t,state='menu',value=0):
    return {'elapsed_s':t,'frame':round(t*20),'reading':{'state':state,'value':value,
        'metric_valid':state!='menu','best_value':None if state=='menu' else value,'details':{'kill_points':0}}}

class RewardRepairTests(unittest.TestCase):
    def test_menu_failure_is_negative_in_the_consumed_mc_ledger(self):
        original=[point(0),point(10),point(120)]
        points,proof=decorate(original,[],SPEC)
        self.assertAlmostEqual(proof['total'],-.035)
        self.assertFalse(proof['verified_start']);self.assertNotIn('repair_reward',original[-1])
        ledger=native_ledger(points,'general_tower_v2',{'reference':2000},{'reward_repair':SPEC})
        self.assertAlmostEqual(ledger['total'],-.035);self.assertEqual(ledger['score_total'],0)

    def test_reset_cannot_farm_start_bonus_and_initially_playing_has_none(self):
        points=[point(0),point(1,'playing'),point(2),point(3,'playing')]
        _,proof=decorate(points,[],SPEC)
        self.assertEqual(len(proof['events']),1);self.assertEqual(proof['total'],.005)
        _,proof=decorate([point(0,'playing'),point(120,'playing')],[],SPEC)
        self.assertEqual(proof['total'],0.)

    def test_repeated_inputs_are_bounded_and_time_attributed_after_effect(self):
        rows=[{'action':{'tool':'press_key','params':{'key':'Escape','hold_ms':50}},
               'execution':{'ok':True},'visible_change':0.,'elapsed_s':0,'reward_end_frame':200,
               'reading_before':{'state':'menu','value':0},'reading_after':{'state':'menu','value':0}}
              for _ in range(100)]
        _,proof=decorate([point(0,'playing'),point(10,'playing')],rows,SPEC)
        self.assertAlmostEqual(proof['total'],-.015)
        self.assertTrue(all(e['point']==1 for e in proof['events']))

    def test_wait_hold_animation_and_real_progress_are_exempt(self):
        base={'action':{'tool':'click','params':{'x':1,'y':1}},'execution':{'ok':True},'visible_change':0.,
              'reading_before':{'state':'playing','value':0},'reading_after':{'state':'playing','value':0},'elapsed_s':1}
        for name in ['skip','hold_pointer','hold_keys','sequence','key_down']:
            row=copy.deepcopy(base);row['action']['tool']=name
            self.assertEqual(decorate([point(0,'playing'),point(10,'playing')],[row]*10,SPEC)[1]['total'],0)
        for modification in [{'visible_change':.1},{'observation':{'program_left_s':1}},
                             {'reading_after':{'state':'playing','value':0,'details':{'moves':1}}}]:
            row={**copy.deepcopy(base),**modification}
            self.assertEqual(decorate([point(0,'playing'),point(10,'playing')],[row]*10,SPEC)[1]['total'],0)

    def test_nested_skip_and_removed_controllers_never_enter_retention(self):
        self.assertTrue(unsafe_target({'op':'return','result':{'action':{'name':'skip'}}}))
        self.assertTrue(unsafe_target({'name':'track_paddle'}))
        self.assertFalse(unsafe_target({'op':'return','result':{'action':{'name':'click','args':{'x':1,'y':2}}}}))

    def test_model_selection_requires_all_cases_and_prefers_earlier_on_ties(self):
        rows=[{'game':g,'seed':s,'status':'complete','normalized_score':0.,'started':True}
              for g in ['a','b'] for s in [1,2,3]]
        self.assertEqual(select_model({1215:rows,1227:copy.deepcopy(rows)},['a','b'],[1,2,3])[0],1215)
        with self.assertRaises(ValueError):select_model({1215:rows[:-1]},['a','b'],[1,2,3])

class ExplicitPredictionTests(unittest.TestCase):
    def test_real_single_rank_rendezvous_without_environment_and_context_reuse(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import torch
        import torch.distributed as dist
        from repair_learning_cycle import sft_context
        from human_play.paths import ROOT
        env={k:v for k,v in os.environ.items() if k not in {'MASTER_ADDR','MASTER_PORT','RANK','WORLD_SIZE'}}
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as tmp,patch.dict(os.environ,env,clear=True):
            p=SimpleNamespace()
            try:
                ctx=sft_context(p,Path(tmp),gradient_backend='gloo')
                self.assertIs(ctx,sft_context(p,Path(tmp),gradient_backend='gloo'))
                self.assertEqual(ctx.gather('ok'),['ok'])
                value=torch.nn.Parameter(torch.tensor([2.]));value.grad=torch.tensor([3.])
                ctx.gradients([value]);ctx.broadcast_gradients([value])
                self.assertEqual(float(value.grad),3.)
            finally:
                if dist.is_initialized():dist.destroy_process_group()

    def test_prediction_uses_public_images_returns_coordinates_and_no_action(self):
        import torch
        from PIL import Image
        from learned_pointer_tool import predict
        class Head(torch.nn.Module):
            def __init__(self):super().__init__();self.bias=torch.nn.Parameter(torch.tensor(0.))
            def forward(self,image,scalar,base):return base+self.bias,torch.ones(len(base))*3
        stream=io.BytesIO();Image.new('RGB',(100,100),'white').save(stream,format='PNG')
        obs=SimpleNamespace(info={'width':100,'height':100},elapsed_s=1.,frame=20,image=stream.getvalue())
        result=predict(SimpleNamespace(motion_head=Head(),motion_head_enabled=True),obs,{'box':[20,20,40,40],'horizon_s':.2})
        self.assertEqual(result['xy'],[30,30]);self.assertFalse(result['input_executed'])
        self.assertFalse(result['private_state_at_inference'])
        with self.assertRaises(ValueError):predict(SimpleNamespace(),obs,{'box':[-1,0,40,40],'horizon_s':.2})

if __name__=='__main__':unittest.main()
