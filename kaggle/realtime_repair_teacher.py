"""Expert-only backend recording real public tool calls, never native state."""
import copy
import json
from goal_chain_teacher import GroundedTeacher,TeacherAbstain,tool,grounded_center


class RealtimeTeacher(GroundedTeacher):
    def prepare(self,*args,read_tracking=False,**kwargs):
        super().prepare(*args,**kwargs);self.read_tracking=read_tracking

    def complete(self,request):
        from agent_runtime import payloads
        from model_harness import public_request
        from correction_data import context_key
        from structured_actions import validate_target
        state,_,_=payloads(request['messages']);frame=state['frame'];results=state.get('returned_results',[])
        def found(name):return next((r['result'] for r in reversed(results) if r.get('tool')==name and isinstance(r.get('result'),dict) and r['result'].get('observed_frame')==frame),None)
        evidence={}
        if (state.get('held',{}).get('keys') or state.get('held',{}).get('buttons')) and not self.injected:
            value=tool('release_inputs');evidence['observed_held']=copy.deepcopy(state['held'])
        elif self.snapshot and found('scene_snapshot') is None:value=tool('scene_snapshot',name=self.snapshot,include_texts=True)
        elif self.query:
            result=found('find_ui')
            if result is None:value=tool('find_ui',query=self.query)
            else:
                point=grounded_center(result,self.query);value=tool('click',x=point[0],y=point[1]);evidence={'actual_find_ui_result':copy.deepcopy(result),'used_returned_center':point}
        elif self.read_tracking and found('track_objects') is None:value=tool('track_objects',horizon_s=.2)
        elif self.target is not None:value=copy.deepcopy(self.target)
        else:raise TeacherAbstain('no realtime repair plan')
        validate_target(value,request['response_schema']);saved=public_request(request,self.folder)
        sample_id=len(self.records)+1
        self.records.append({'id':context_key(request),'game':self.game,'seed':self.seed,'split':self.split,
            'role':request['metadata']['agent_role'],'source_step':self.step,'kind':self.kind,'messages':saved['messages'],
            'response_schema':saved['response_schema'],'request_metadata':saved['metadata'],'target':value,
            'interaction_harness':'realtime-repair-v1','public_evidence':evidence,'collector_injected_failure':self.injected,
            'native_event_verified':False,'ppo_eligible':False,'source_call_id':sample_id,
            'source_episode':f'{self.game}-{self.seed}','split_group':f'{self.game}-{self.seed}'})
        return {'_sample_id':sample_id,'choices':[{'message':{'content':json.dumps(value,separators=(',',':'))},'finish_reason':'stop'}],
            'usage':{'completion_tokens':len(json.dumps(value))//4,'prompt_tokens':0}}
