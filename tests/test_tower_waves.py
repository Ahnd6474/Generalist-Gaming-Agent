import unittest
from human_play.paths import configure_runtime
configure_runtime()
from tower_environment import CONTRACT
from tower_wave_data import mechanical_event,split_waves,eligible


def reading(wave=0,phase='prep',kills=0,towers=0,lives=20,reset=1):
    units=[{'cx':i,'cy':1,'type':'arrow','level':1,'invested':50} for i in range(towers)]
    return {'state':'playing','metric_valid':True,'value':kills,'details':{'wave':wave,'phase':phase,
        'kill_points':kills,'lives':lives,'towers':towers,'tower_audit':{'contract':CONTRACT,'speed':1,
            'reset_serial':reset,'tower_units':units,'build_type':None,'paused':False}}}


class TowerWaveTests(unittest.TestCase):
    def test_delta_hook_cannot_overwrite_speed_and_audit_hook(self):
        from human_play.paths import RUNTIME
        from training.registry import get_game
        from training import delta_telemetry
        from tower_environment import constrain,compose_hooks,ENTRY
        from gga.state import instrument
        original=get_game('general_tower_v2',store=RUNTIME/'data/games')
        combined=delta_telemetry.instrument_delta(constrain(original))
        bad=instrument(combined.reader,combined.spec.asset_root)[ENTRY].decode()
        self.assertNotIn('__ggaTowerWaveAudit=',bad) # exact failure mechanism
        fixed=compose_hooks(combined)
        good=instrument(fixed.reader,fixed.spec.asset_root)[ENTRY].decode()
        for text in ['__ggaTowerWaveAudit=','get speed(){return 1;}','private_delta:']:
            self.assertIn(text,good)
        self.assertEqual(len({h.path for h in fixed.reader.hooks}),len(fixed.reader.hooks))

    def test_auto_kill_is_not_mechanical_action_proof(self):
        self.assertIsNone(mechanical_event(reading(towers=1),reading(towers=1,kills=10)))
        self.assertEqual(mechanical_event(reading(),reading(towers=1))['kind'],'placement')
        old=reading();old['details'].pop('tower_audit')
        self.assertIsNone(mechanical_event(old,reading(towers=1)))

    def test_wave_preserves_preparation_and_held_input_without_marking_all_positive(self):
        rs=[{'reading_before':reading(),'reading_after':reading(towers=1),'observation':{'held':{'keys':['1']}}},
            {'reading_before':reading(towers=1),'reading_after':reading(wave=1,phase='wave',towers=1)},
            {'reading_before':reading(wave=1,phase='wave',towers=1),'reading_after':reading(wave=1,kills=60,towers=1)}]
        ep=split_waves(rs)[0];self.assertTrue(ep['positive_demonstration'])
        self.assertFalse(ep['all_actions_positive']);self.assertFalse(ep['reset_at_boundary'])
        self.assertEqual(ep['initial_observation']['held']['keys'],['1'])
        rs[-1]['reading_after']=reading(wave=1,kills=60,towers=1,lives=19)
        self.assertFalse(split_waves(rs)[0]['positive_demonstration'])

    def test_truncation_reset_and_unknown_clock_never_become_successes(self):
        rs=[{'reading_before':reading(),'reading_after':reading(wave=1,phase='wave')}]
        self.assertFalse(split_waves(rs)[0]['complete'])
        rs.append({'reading_before':reading(wave=1,phase='wave'),'reading_after':reading(reset=2)})
        self.assertFalse(any(ep['positive_demonstration'] for ep in split_waves(rs)))
        old=reading(wave=1,kills=60);old['details'].pop('tower_audit')
        rs=[{'reading_before':reading(),'reading_after':reading(wave=1,phase='wave')},
            {'reading_before':reading(wave=1,phase='wave'),'reading_after':old}]
        self.assertFalse(split_waves(rs)[0]['clock_verified_1x'])

    def test_only_real_placement_gets_label_despite_delayed_kills(self):
        from chain_sft_data import progress_rows
        states=[reading(),reading(),reading(towers=1),reading(wave=1,phase='wave',towers=1),
            reading(wave=1,phase='wave',towers=1,kills=10),reading(wave=1,towers=1,kills=60)]
        targets=[{'op':'tool','name':'press_key','args':{'key':'1'}},
            {'op':'tool','name':'click','args':{'x':40,'y':40}},
            {'op':'tool','name':'press_key','args':{'key':'n'}},
            {'op':'tool','name':'click','args':{'x':100,'y':100}},
            {'op':'tool','name':'skip','args':{}}]
        records=[];actions=[]
        for i,t in enumerate(targets):
            req={'metadata':{'agent_role':'main'},'messages':[{'role':'user','content':'{"state":'+str(i)+'}'}],'response_schema':{'type':'object'}}
            records.append({'sample_id':i,'request':req,'target':t})
            actions.append({'step':i,'reading':states[i+1],'action':{'tool':t['name'],'params':t['args']},
                'last_action':{'ok':True},'trace':{'status':'complete','events':[{'sample_id':i}]}})
        rows=progress_rows(records,actions,'general_tower_v2',1,{},states[0])
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['target'],targets[1]);self.assertTrue(eligible(rows[0]))


if __name__=='__main__':unittest.main()
