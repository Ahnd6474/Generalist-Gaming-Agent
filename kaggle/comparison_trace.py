"""Lossless public observations, model replies and requested/executed xy links.

Instrumentation does not supply evaluator/native state to the agent. The next
ordinary observation's last_action is the acknowledgement of the prior input;
a requested action is never labelled as successfully executed without it.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path


class DecisionTrace:
    def __init__(self, out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.images=self.out/'images';self.images.mkdir(exist_ok=True)
        self.stream=(self.out/'decisions.jsonl').open('a',encoding='utf-8',buffering=1)
        self.calls=[];self.serial=0;self.game=-1;self.elapsed=None;self.previous=None

    def image(self, data):
        digest=hashlib.sha256(data).hexdigest()
        suffix='.png' if data.startswith(b'\x89PNG') else '.jpg'
        path=self.images/(digest+suffix)
        if not path.exists():path.write_bytes(data)
        return {'path':str(path.relative_to(self.out)),'sha256':digest,'bytes':len(data)}

    def public_value(self,value):
        if is_dataclass(value):value=asdict(value)
        if isinstance(value,bytes):return self.image(value)
        if isinstance(value,dict):return {k:self.public_value(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [self.public_value(v) for v in value]
        if isinstance(value,str) and value.startswith('data:image/'):
            return self.image(base64.b64decode(value.split(',',1)[1],validate=True))
        return value

    def attach_backend(self,backend):
        """Observe the real decoder result before the original Agent clears it."""
        original=backend.complete
        def complete(request):
            public_request=self.public_value(request);tick=time.monotonic()
            try:response=original(request)
            except BaseException as error:
                self.calls.append({'request':public_request,'error':type(error).__name__+': '+str(error),
                    'elapsed_s':time.monotonic()-tick});raise
            self.calls.append({'request':public_request,'response':self.public_value(copy.deepcopy(response)),
                'elapsed_s':time.monotonic()-tick})
            return response
        backend.complete=complete

    def begin(self,obs):
        if self.elapsed is None or obs.elapsed_s<self.elapsed:
            self.game+=1;self.previous=None
        self.elapsed=obs.elapsed_s;self.serial+=1;self.calls=[]
        return {'decision_id':self.serial,'game_index':self.game,
            'public_game_id':obs.info.get('game_id'),'frame':obs.frame,'elapsed_s':obs.elapsed_s,
            'screenshot':self.image(obs.image),'public_info':copy.deepcopy(obs.info),
            'held':self.public_value(obs.held),'program_left_s':obs.program_left_s,
            'previous_decision_id':self.previous,'previous_execution_ack':self.public_value(obs.last_action)}

    def end(self,row,agent,action,latency,error=None):
        tick=time.monotonic();row.update(model_calls=self.calls,agent_elapsed_s=latency)
        if action is not None:row['requested_action']=self.public_value(action)
        if error is not None:row['error']={'type':type(error).__name__,'message':str(error)}
        raw=getattr(agent,'last_action',None)
        if isinstance(raw,str):row['raw_model_reply']=raw  # Original Gemma starter output, before xy conversion.
        runtime=getattr(agent,'agent',None)
        if runtime is not None:row['harness_trace']=self.public_value(getattr(runtime,'last_trace',{}))
        row['trace_serialize_s']=time.monotonic()-tick
        self.stream.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
        self.previous=row['decision_id']


def traced_agent(base,out):
    class TracedAgent(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.public_trace=DecisionTrace(out)
            backend=getattr(self,'backend',None)
            if backend is not None:self.public_trace.attach_backend(backend)

        def step(self,obs,tools):
            row=self.public_trace.begin(obs);tick=time.monotonic();action=None;error=None
            try:
                action=super().step(obs,tools)
                return action
            except BaseException as exc:error=exc;raise
            finally:self.public_trace.end(row,self,action,time.monotonic()-tick,error)
    return TracedAgent
