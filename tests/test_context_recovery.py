import copy
import json
from pathlib import Path
import tempfile
import unittest
from human_play.paths import configure_runtime,RUNTIME
configure_runtime()
import sys
sys.path.insert(0,str(RUNTIME))
from context_budget import ContextOverflow
from context_recovery import resume_view
from agent_runtime import make_agent,payloads
from tests.test_interaction_harness import observation
from gga.protocol import tools


class Backend:
    context_recovery_enabled=True
    def __init__(self,child=False,always=False):
        self.requests=[];self.calls=[];self.samples=[];self.call_index=0;self.child=child;self.always=always
    def complete(self,request):
        self.call_index+=1;self.requests.append(copy.deepcopy(request));role=request['metadata']['agent_role']
        if (not self.child or role=='skill') and (self.always or not request['metadata'].get('context_recovery')):
            raise ContextOverflow({'prompt_tokens_by_level':[9100,8300,7800,7800],'reserved_tokens':520,'limit':8192,'changes':[]})
        if self.child and role=='main':value={'op':'call','agent':'skill','task':'Move right once, then report the observed result.',
            'context':{'goal':'preserve this pending task','hypothesis':'unverified'},'memory':'Known goal and prior confirmed facts.'}
        else:value={'op':'tool','name':'press_key','args':{'key':'ArrowRight','hold_ms':50}}
        response={'_sample_id':len(self.calls)+1,'choices':[{'message':{'content':json.dumps(value)},'finish_reason':'stop'}],
            'usage':{'completion_tokens':20}}
        self.calls.append({'request':copy.deepcopy(request),'response':response});return response


class ContextRecoveryTests(unittest.TestCase):
    def test_subagent_stack_memory_and_goal_survive_and_continue_on_fresh_frame(self):
        backend=Backend(child=True);agent=make_agent(backend,interaction=True);native=tools(200,160)
        first=agent.step(observation(),native)
        self.assertEqual(first.meta['source'],'context_recovery_refresh');self.assertEqual(len(agent.stack),2)
        original=copy.deepcopy([(f.id,f.task,f.context,f.memory,f.inbox) for f in agent.stack])
        self.assertEqual(agent.stack[0].memory,'Known goal and prior confirmed facts.')
        self.assertEqual(agent.stack[-1].context['goal'],'preserve this pending task')
        self.assertEqual(len(backend.calls),1)  # Only the real main delegation was sampled.
        second=agent.step(observation(4,ack={'tool':'skip','ok':True}),native)
        self.assertEqual(second.tool,'press_key');self.assertEqual(second.params['key'],'ArrowRight')
        self.assertEqual([(f.id,f.task,f.context,f.memory,f.inbox) for f in agent.stack],original)
        request=backend.calls[-1]['request'];self.assertEqual(request['metadata']['agent_role'],'skill')
        self.assertEqual(payloads(request['messages'])[0]['frame'],4)
        self.assertTrue(request['metadata']['context_recovery']['memory_preserved'])
        self.assertEqual(request['metadata']['context_recovery']['fresh_frame'],4)
        self.assertEqual(backend.call_index,2)  # Failed preflight consumed no sampler index.

    def test_unchanged_frame_cannot_replay_or_run_another_model_call(self):
        backend=Backend();agent=make_agent(backend,interaction=True);native=tools(200,160)
        first=agent.step(observation(),native);count=len(backend.requests)
        second=agent.step(observation(),native)
        self.assertEqual(first.tool,'skip');self.assertEqual(second.tool,'skip')
        self.assertEqual(len(backend.requests),count)
        self.assertEqual(second.meta['context_recovery']['state'],'awaiting_fresh_observation')

    def test_irrecoverable_main_becomes_explicitly_blocked_without_retry_loop(self):
        backend=Backend(always=True);agent=make_agent(backend,interaction=True);native=tools(200,160)
        agent.step(observation(),native);blocked=agent.step(observation(4),native)
        self.assertEqual(blocked.meta['context_recovery']['state'],'blocked')
        count=len(backend.requests)
        for frame in [8,12,16]:
            action=agent.step(observation(frame),native)
            self.assertEqual(action.meta['source'],'context_recovery_blocked')
        self.assertEqual(len(backend.requests),count);self.assertEqual(count,2)
        self.assertTrue(backend.context_episode_blocked)

    def test_irrecoverable_child_reports_incomplete_work_to_parent(self):
        backend=Backend(child=True,always=True);agent=make_agent(backend,interaction=True);native=tools(200,160)
        agent.step(observation(),native);child=agent.stack[-1]
        failed=agent.step(observation(4),native)
        self.assertEqual(failed.meta['context_recovery']['state'],'returned_failure_to_parent')
        self.assertEqual(len(agent.stack),1);self.assertIn('Known goal',agent.stack[0].memory)
        inbox=agent.stack[0].inbox[-1]
        self.assertIn('context_unrecoverable',json.dumps(inbox));self.assertIn('task_incomplete',json.dumps(inbox))
        self.assertEqual(agent.context_recovery.checkpoints[child.id]['frames'][-1]['task'],child.task)

    def test_resume_packet_preserves_all_memory_child_results_images_and_schema(self):
        from tests.test_context_budget import request,state
        original=request();before=copy.deepcopy(original)
        checkpoint={'id':'source1','epoch':1,'observation':{'frame':8},'frames':[
            {'id':1,'agent':'main','task':'finish the goal'},{'id':2,'agent':'skill','task':'pending'}]}
        value=resume_view(original,checkpoint,observation(12))
        self.assertEqual(original,before);self.assertEqual(value['response_schema'],original['response_schema'])
        a,b=state(original),state(value)
        self.assertEqual(a['memory'],b['memory']);self.assertEqual(a['task_context'],b['task_context'])
        child=next(r for r in b['returned_results'] if r.get('agent')=='perceive')
        self.assertEqual(child,a['returned_results'][1])
        self.assertEqual(value['messages'][1]['content'][1:3],original['messages'][1]['content'][1:3])

    def test_disabled_feature_keeps_original_backend_and_request_path(self):
        backend=Backend();backend.context_recovery_enabled=False
        agent=make_agent(backend,interaction=True)
        self.assertIs(agent.backend.backend,backend);self.assertIsNone(agent.context_recovery)

    def test_fresh_host_vision_allowed_but_memory_mutation_blocks_resume(self):
        from context_recovery import working_state
        a=[{'id':1,'task':'pending','context':{},'memory':'keep','actions':0,
            'inbox':[{'agent':'skill','result':{'confirmed':True}},
                {'tool':'vision','host_generated':True,'result':{'frame':0}}]}]
        b=copy.deepcopy(a);b[0]['inbox'][-1]['result']['frame']=4
        self.assertEqual(working_state(a,[]),working_state(b,[]))
        b[0]['memory']='lost';self.assertNotEqual(working_state(a,[]),working_state(b,[]))
        backend=Backend();agent=make_agent(backend,interaction=True);native=tools(200,160)
        agent.step(observation(),native);agent.stack[0].memory='unexpected mutation'
        result=agent.step(observation(4),native)
        self.assertEqual(result.meta['context_recovery']['state'],'blocked')
        self.assertEqual(len(backend.requests),1)

    def test_archive_retains_all_frames_and_sampler_request_and_suppresses_old_lease(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'GGA_CONTEXT_RECOVERY_DIR':folder}):
            backend=Backend(child=True);agent=make_agent(backend,interaction=True);native=tools(200,160)
            agent.step(observation(),native)
            saved=next(Path(folder).rglob('ctx_1_frame_*.json'));checkpoint=json.loads(saved.read_text())
            self.assertEqual(len(checkpoint['frames']),2)
            self.assertIn('Known goal',checkpoint['frames'][0]['memory'])
            self.assertEqual(checkpoint['request']['metadata']['agent_role'],'skill')
            agent.motor.remaining=12
            result=agent.step(observation(4),native)
            self.assertEqual(result.tool,'press_key')
            self.assertTrue(list(Path(folder).rglob('latest-resume-request.json')))


if __name__=='__main__':unittest.main()
