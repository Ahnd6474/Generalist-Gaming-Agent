import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from human_play.paths import configure_runtime
configure_runtime()
from goal_chain_teacher import grounded_center,tap,tool,TeacherAbstain
from scripts.collect_goal_chains import success
from goal_chain_data import load_corrections,retained_subset,load_records
from goal_chain_metrics import inspect_trace
from human_play.paths import ROOT
from human_sft_data import sha


class GoalChainTests(unittest.TestCase):
    def test_wave_bonus_and_towers_without_kills_cannot_pass(self):
        value={'metric_valid':True,'value':150,'details':{'towers':3,'kill_points':0,'lives':5,'wave':2,'phase':'prep'}}
        self.assertFalse(success('general_tower_v2',value))
        value['details'].update(kill_points=150,lives=20)
        self.assertTrue(success('general_tower_v2',value))
        value['details']['towers']=0
        self.assertFalse(success('general_tower_v2',value))

    def test_grounding_uses_actual_returned_coordinates_and_not_default_screen_center(self):
        result={'target':{'center':[398.5,549.5]}}
        self.assertEqual(grounded_center(result,'START'),[398,550])
        self.assertNotEqual(grounded_center(result,'START'),[400,400])
        with self.assertRaises(TeacherAbstain):grounded_center({'target':None,'candidates':[]},'START')

    def test_ambiguous_candidates_are_not_resolved_by_first_item(self):
        result={'target':None,'candidates':[{'text':'START','center':[1,2],'ocr_score':.99},{'text':'START','center':[3,4],'ocr_score':.99}]}
        with self.assertRaises(TeacherAbstain):grounded_center(result,'START')

    def test_key_tap_has_actual_release_and_snapshot_name_is_not_tool_name(self):
        self.assertEqual(tap('1')['args']['steps'][-1]['keys'],[])
        self.assertEqual(tool('scene_snapshot',name='before')['args']['name'],'before')

    def test_only_executed_ui_result_coordinates_can_be_loaded(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            root=Path(folder)
            def write(point=(398,550),injected=False):
                for split in ['train','validation']:
                    row={'id':split,'game':'general_target_v1','split':split,'split_group':split,
                        'collector_injected_failure':injected,'ppo_eligible':False,'native_event_verified':True,
                        'messages':[{'role':'user','content':[{'type':'text','text':json.dumps({'frame':4})}]}],
                        'target':tool('click',x=point[0],y=point[1]),
                        'verification':{'final':{'metric_valid':True,'value':600,'details':{'hits':8}}},
                        'supervision':{'future_results_in_prompt':False,'teacher_private_state_in_prompt':False},
                        'public_evidence':{'used_returned_center':list(point),'actual_find_ui_result':{'observed_frame':4,'target':{'center':[398.5,549.5]}}},
                        'execution_proof':{'physical_tool':'click','physical_params':{'x':point[0],'y':point[1]}}}
                    (root/(split+'.jsonl')).write_text(json.dumps(row)+'\n')
                manifest={'schema':'gga-goal-chain-correction-v1','rows':1,'validation_rows':1,
                    'files_sha256':{s+'.jsonl':sha(root/(s+'.jsonl')) for s in ['train','validation']}}
                (root/'manifest.json').write_text(json.dumps(manifest));return sha(root/'manifest.json')
            load_corrections(root,write())
            with self.assertRaisesRegex(ValueError,'actual UI result'):load_corrections(root,write(point=(400,400)))
            with self.assertRaisesRegex(ValueError,'positive SFT'):load_corrections(root,write(injected=True))

    def test_retention_keeps_each_game_and_roles_with_bounded_budget(self):
        rows=[{'id':f'{g}-{r}-{i}','game':g,'role':r} for g in ['a','b'] for r in ['main','coach','critic'] for i in range(10)]
        selected=retained_subset(rows,8,3)
        self.assertEqual(len(selected),16)
        self.assertEqual({r['game'] for r in selected},{'a','b'})
        self.assertEqual({r['role'] for r in selected},{'main','coach','critic'})

    def test_retention_loader_second_return_is_digest_not_manifest_object(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            root=Path(folder);retention=root/'native';retention.mkdir()
            (root/'loss-validation').mkdir();(root/'loss-validation/validation.jsonl').write_text('')
            (retention/'manifest.json').write_text(json.dumps({'files_sha256':{'screen.jpg':'digest'}}))
            (retention/'validation.jsonl').write_text('')
            row={'id':'a','game':'g','role':'main','messages':[{'role':'user','content':[{'type':'image','path':'screen.jpg'}]}]}
            cfg={'outcome_input':str(root),'outcome_input_manifest_sha256':'input','human_manifest_sha256':'correction',
                'retention_data':str(retention),'retention_manifest_sha256':sha(retention/'manifest.json'),
                'retention_games':['g'],'retention_per_game':8,'sampling_seed':3,'validation_seed':4,
                'eval_seeds':[10],'focus_eval_seeds':[11]}
            with patch('game_outcome_cycle.verify_input',return_value={'files_sha256':{}}), \
                patch('goal_chain_data.load_corrections',return_value=({'train':[],'validation':[]},{'files_sha256':{}})), \
                patch('train_multigame.load_data',return_value=([row],cfg['retention_manifest_sha256'])):
                records,validation,plan=load_records(cfg)
            self.assertEqual(len(records),1)
            self.assertEqual(plan['teacher_games'],1)
            self.assertEqual(validation[0][3],'train-diagnostic-not-validation')

    def test_ui_metric_does_not_call_ignored_returned_coordinates_success(self):
        event={'tool_call':{'name':'find_ui','args':{'query':'START'}},'tool_result':{'status':'unique','target':{'center':[400,550],'box':[360,530,440,570]}}}
        row={'elapsed_s':1,'reading_before':{'state':'menu','details':{}},'reading_after':{'state':'menu','details':{}},
            'action':{'tool':'click','params':{'x':400,'y':400}},'trace':{'events':[event]}}
        result=inspect_trace([row]);self.assertEqual(result['unique_start_ui_results'],1);self.assertEqual(result['start_center_clicked'],0)
        row['action']['params']['y']=550;row['reading_after']['state']='playing'
        self.assertEqual(inspect_trace([row])['start_center_clicked'],1)
        self.assertEqual(inspect_trace([row])['start_confirmed_after_result'],1)


if __name__=='__main__':unittest.main()
