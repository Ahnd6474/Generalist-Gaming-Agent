import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.monitor_ui_expansion_kaggle import parse_snapshot


class MonitorTests(unittest.TestCase):
    def parse(self,events,sse):
        with tempfile.TemporaryDirectory(dir=ROOT/'.tools') as folder:
            path=Path(folder)/'log.txt'
            text='\n\n'.join('data: '+json.dumps(e) for e in events) if sse else json.dumps(events)
            path.write_text(text,encoding='utf-8')
            return parse_snapshot(path)

    def test_stream_and_persisted_logs_identify_the_same_training_phase(self):
        events=[{'time':1,'data':'GPU RTX PRO 6000\n'},
                {'time':2,'data':'LANGUAGE_LORA_SCOPE_OK {"rank":8}\n'},
                {'time':3,'data':"EVAL_RESULT {'game':'pong','seed':1,'raw_score':0}\n"},
                {'time':4,'data':"SFT_PROGRESS {'optimizer_steps':3,'loss':1.2}\n"},
                {'time':5,'data':"EVAL_RESULT {'game':'pong','seed':1,'raw_score':2}\n"}]
        streamed=self.parse(events,True);stored=self.parse(events,False)
        self.assertEqual(streamed,stored)
        self.assertEqual(stored['before_completed'],1);self.assertEqual(stored['after_completed'],1)
        self.assertEqual(stored['phase'],'post-sft-evaluation')
        self.assertEqual(stored['sft_progress']['optimizer_steps'],3)

    def test_model_ready_is_not_an_optimizer_step_and_duplicate_logs_are_deduplicated(self):
        ready={'time':1,'data':'LANGUAGE_LORA_SCOPE_OK {"rank":8}\n'}
        result={'time':2,'data':"EVAL_RESULT {'game':'maze','seed':2,'raw_score':None}\n"}
        value=self.parse([ready,result,result],True)
        self.assertTrue(value['neural_model_loaded']);self.assertFalse(value['sft_optimizer_step_observed'])
        self.assertEqual(value['before_completed'],1)
        self.assertIsNone(value['before_results'][0]['raw_score'])


if __name__=='__main__':unittest.main()
