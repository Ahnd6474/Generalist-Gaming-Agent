"""Inference-only frozen adapter for the unmodified official GGA server."""
from __future__ import annotations
import base64
import hashlib
import io
import json
import os
import threading
import time
from pathlib import Path


class RequestBudget:
    """Keep the relay responsive without overlapping or queuing model work.

    A timed-out daemon job may finish later, but its action is discarded. Until
    then new observations receive skip immediately; they never start another
    model call or mutate the in-flight harness. This cannot recover a crashed
    process or a failed startup and is not evidence of the previous error's cause.
    """
    def __init__(self,seconds=45):
        if not 0<seconds<90:raise ValueError('request budget must be below official90s deadline')
        self.seconds=seconds;self.lock=threading.Lock();self.pending=None
        self.timeouts=0;self.busy=0

    def fallback(self,reason):
        from gga.protocol import fallback_action
        return fallback_action({'official_fallback':reason,'request_budget_s':self.seconds})

    def run(self,function):
        with self.lock:
            if self.pending is not None:
                if self.pending['done'].is_set() and self.pending['abandoned']:
                    self.pending=None
                else:
                    self.busy+=1
                    return self.fallback('previous_request_busy')
            job={'done':threading.Event(),'abandoned':False}
            self.pending=job
            def execute():
                try:job['result']=function()
                except BaseException as error:job['error']=error
                finally:job['done'].set()
            threading.Thread(target=execute,name='official-single-inference',daemon=True).start()
        job['done'].wait(self.seconds)
        with self.lock:
            if not job['done'].is_set():
                job['abandoned']=True;self.timeouts+=1
                print('OFFICIAL_REQUEST_TIMEOUT',json.dumps({'budget_s':self.seconds,
                    'timeouts':self.timeouts,'busy':self.busy}),flush=True)
                return self.fallback('request_deadline')
            self.pending=None
            if 'error' in job:raise job['error']
            return job['result']


def encode_request(processor,request):
    """Exact public image/chat conversion used by the trained policy encoder."""
    from PIL import Image
    messages=[]
    for message in request['messages']:
        content=message['content']
        if isinstance(content,list):
            parts=[]
            for item in content:
                if item['type']=='image_url':
                    data=item['image_url']['url']
                    if not data.startswith('data:image/'):raise ValueError('inline public screenshots required')
                    image=Image.open(io.BytesIO(base64.b64decode(data.split(',',1)[1]))).convert('RGB')
                    parts.append({'type':'image','image':image})
                elif item['type']=='text':parts.append(item)
            content=parts
        messages.append({'role':message['role'],'content':content})
    return processor.apply_chat_template(messages,tokenize=True,return_dict=True,return_tensors='pt',
        add_generation_prompt=True,enable_thinking=False)


def make_policy(model_path,checkpoint,version=1110):
    from frozen_policy import FrozenPolicy
    from context_budget import encode_with_budget
    class InferencePolicy(FrozenPolicy):
        def encode(self,request):
            return encode_with_budget(request,lambda value:encode_request(self.processor,value),8192)
    return InferencePolicy(model_path,checkpoint,version=version)


class Agent:
    def __init__(self,*,backend=None,ocr=None,request_timeout_s=45):
        from skill_runtime import install_classes
        from submission.delegation import DelegationConfig
        from submission.llm_interface import LLMConfig
        self.policy=None;self.ocr_worker=None
        self.request_budget=RequestBudget(request_timeout_s)
        self.last_elapsed=None;self.game_index=-1;self.total_steps=0
        max_tokens=192
        if backend is None:
            import torch
            if not torch.cuda.is_available():raise RuntimeError('official GPU inference requires CUDA')
            device=torch.cuda.get_device_name(0)
            if 'RTX PRO 6000' not in device.upper():raise RuntimeError('retain approved RTX PRO6000')
            root=Path(os.environ['GGA_AGENT_PACKAGE'])
            config=json.loads((root/'inference.json').read_text())
            checkpoint=root/'checkpoint'
            for name,expected in config['checkpoint_files_sha256'].items():
                path=(checkpoint/name).resolve()
                if not path.is_relative_to(checkpoint.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                    raise ValueError('checkpoint missing/corrupt: '+name)
            self.policy=make_policy(os.environ['GGA_MODEL_DIR'],checkpoint,version=config['policy'])
            max_tokens=int(config.get('max_tokens',192))
            if not 1<=max_tokens<=512:raise ValueError('invalid official generation budget')
            from eval_inference import EvaluationPolicyView
            backend=EvaluationPolicyView(self.policy,1977000)
            from offline_ocr import OCRProcess
            import sys
            self.ocr_worker=OCRProcess(sys.executable,os.environ['GGA_OCR_BUNDLE'],site_dir=os.environ['GGA_OCR_SITE'])
            # Cache only this episode's public images; no game ID or native state.
            self.ocr_cache={}
            def cached(image):
                key=hashlib.sha256(image).hexdigest()
                if key not in self.ocr_cache:
                    self.ocr_cache[key]=self.ocr_worker(image)
                    if len(self.ocr_cache)>256:self.ocr_cache.pop(next(iter(self.ocr_cache)))
                return __import__('copy').deepcopy(self.ocr_cache[key])
            ocr=cached
            print('OFFICIAL_MODEL_READY',json.dumps({'policy':config['policy'],'device':device,'optimizer':False,
                'adapter_sha256':config['checkpoint_files_sha256']['adapter/adapter_model.safetensors']}),flush=True)
        self.backend=backend
        cls=install_classes(ocr=ocr,preserve_controllers=False)[0]
        self.agent=cls(backend,LLMConfig(model='Qwen/Qwen3-VL-4B-Thinking',max_images=1,max_tokens=max_tokens,timeout_s=30),
            DelegationConfig(max_calls=4,max_depth=3,max_tokens=max_tokens,max_time_s=30,max_frame_actions=8))
        self.agent.diagnostic_decision_id=None

    def clear_records(self):
        for owner in [self.backend,self.policy]:
            if owner is not None:
                for name in ['calls','samples']:
                    records=getattr(owner,name,None)
                    if records is not None:records.clear()

    def preflight(self,requests):
        from structured_actions import validate_target
        results=[]
        for request in requests:
            response=self.backend.complete(request)
            choice=response['choices'][0]
            if choice.get('finish_reason')!='stop':raise ValueError('incomplete preflight JSON')
            value=json.loads(choice['message']['content']);validate_target(value,request['response_schema'])
            results.append({'role':request['metadata']['agent_role'],'operation':value.get('op'),
                'tool':value.get('name'),'tokens':response['usage']['completion_tokens']})
        self.clear_records();self.backend.call_index=0
        return results

    def step(self,obs,tools):
        return self.request_budget.run(lambda:self._step(obs,tools))

    def _step(self,obs,tools):
        if self.last_elapsed is None or obs.elapsed_s<self.last_elapsed:
            self.game_index+=1
            if hasattr(self.backend,'seed'):
                self.backend.seed=1977000+self.game_index;self.backend.call_index=0
            if hasattr(self,'ocr_cache'):self.ocr_cache.clear()
            print('OFFICIAL_GAME_BEGIN',self.game_index,flush=True)
        self.last_elapsed=obs.elapsed_s;self.total_steps+=1
        started=time.monotonic()
        report=self.total_steps<=4 or self.total_steps%20==0
        if report:print('OFFICIAL_STEP_BEGIN',self.total_steps,flush=True)
        try:
            return self.agent.step(obs,tools)
        finally:
            # The harness has consumed this step's records for its public trace.
            # Full requests/images/tensors are not retained over32 ten-minute games.
            self.clear_records()
            if report:print('OFFICIAL_STEP_END',self.total_steps,round(time.monotonic()-started,3),flush=True)
