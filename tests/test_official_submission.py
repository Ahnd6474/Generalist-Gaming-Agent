import base64
import io
import json
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
import training  # noqa: F401 -- Registers the official protocol import path.
from gga.protocol import Observation,tools,validate
from official_agent import Agent,RequestBudget,encode_request
from training.joint_policy import JointQwenPolicy
from scripts.submit_and_watch_official import scoring_outcome


class Backend:
    supports_tool_ppo=False
    def __init__(self):self.calls=[];self.samples=[];self.seed=1;self.call_index=0;self.next_id=0
    def complete(self,request):
        self.next_id+=1;self.call_index+=1
        value={'op':'tool','name':'press_key','args':{'key':'Enter','hold_ms':50}}
        response={'_sample_id':self.next_id,'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}],
            'usage':{'completion_tokens':27}}
        self.calls.append({'response':response});self.samples.append(SimpleNamespace(id=self.next_id))
        return response


class OfficialSubmissionTests(unittest.TestCase):
    def test_scoring_error_takes_priority_over_complete_and_any_score(self):
        self.assertEqual(scoring_outcome({'status':'SubmissionStatus.COMPLETE','public_score':'',
            'error_description':'inference server disconnected'}),'scoring_error')
        self.assertEqual(scoring_outcome({'status':'COMPLETE','public_score':'0','error_description':'failed'}),'scoring_error')
        self.assertEqual(scoring_outcome({'status':'COMPLETE','public_score':'0'}),'scored')
        self.assertEqual(scoring_outcome({'status':'COMPLETE','public_score':''}),'completed_without_score')
        self.assertEqual(scoring_outcome({'status':'PENDING','public_score':'12'}),'pending')

    def test_deadline_discards_late_action_and_never_overlaps_model_work(self):
        budget=RequestBudget(.04);release=threading.Event();executed=[]
        def blocked():
            executed.append('old');release.wait(2);return 'late action'
        started=time.monotonic()
        try:
            result=budget.run(blocked)
            self.assertEqual(result.tool,'skip')
            self.assertEqual(result.meta['official_fallback'],'request_deadline')
            self.assertLess(time.monotonic()-started,.8)
            result=budget.run(lambda:executed.append('must not execute'))
            self.assertEqual(result.meta['official_fallback'],'previous_request_busy')
            self.assertEqual(executed,['old'])
            finished=budget.pending['done'];release.set();self.assertTrue(finished.wait(1))
            self.assertEqual(budget.run(lambda:'fresh action'),'fresh action')
            self.assertIsNone(budget.pending)
        finally:release.set()

    def test_worker_exception_surfaces_and_releases_inference_slot(self):
        budget=RequestBudget(.5)
        def fail():raise ValueError('backend failed')
        with self.assertRaisesRegex(ValueError,'backend failed'):budget.run(fail)
        self.assertEqual(budget.run(lambda:'recovered'),'recovered')

    def test_encoder_matches_training_image_and_template_contract(self):
        buffer=io.BytesIO();Image.new('RGB',(40,30),'red').save(buffer,format='PNG')
        request={'messages':[{'role':'system','content':'contract'},{'role':'user','content':[
            {'type':'text','text':'visible observation'},
            {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()}}]}]}
        def capture(messages,**kwargs):
            image=messages[1]['content'][1]['image']
            return messages[0],messages[1]['content'][0],image.size,image.tobytes(),kwargs
        processor=SimpleNamespace(apply_chat_template=capture)
        self.assertEqual(encode_request(processor,request),JointQwenPolicy.encode(SimpleNamespace(processor=processor),request))

    def test_protocol_inputs_and_record_cleanup_over_many_steps(self):
        raw=io.BytesIO();Image.new('RGB',(200,180),'white').save(raw,format='JPEG')
        backend=Backend();agent=Agent(backend=backend)
        native=tools(200,180)
        for index in range(24):
            obs=Observation(image=raw.getvalue(),elapsed_s=index*.2,info={'width':200,'height':180,
                'description':'Begin a task.','controls':'Press Enter to start.','remaining_s':600-index*.2,
                'fps':20,'grid_frames':4,'watchdog_frames':200,'max_keys':8,'max_steps':200},frame=index*4)
            action=agent.step(obs,native);validate(action.tool,action.params,200,180)
            self.assertEqual(action.tool,'press_key')
            self.assertFalse(backend.calls);self.assertFalse(backend.samples)
            json.dumps({'tool':action.tool,'params':action.params,'meta':action.meta},allow_nan=False)
        self.assertEqual(agent.game_index,0)
        obs.elapsed_s=0.;agent.step(obs,native)
        self.assertEqual(agent.game_index,1)
        self.assertEqual(backend.seed,1977001)


if __name__=='__main__':unittest.main()
