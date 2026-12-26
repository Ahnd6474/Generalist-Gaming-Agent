"""Read-only current-policy suffixes, with valid responses recorded for SFT."""
import copy


class PolicyContinuation:
    is_policy_continuation=True
    supports_tool_ppo=False

    def __init__(self,parent,seed):
        self.parent=parent;self.seed=seed;self.reset()

    def reset(self):
        from eval_inference import EvaluationPolicyView
        self.view=EvaluationPolicyView(self.parent,self.seed)
        self.view.next_id=1000000
        self.records=[];self.step_index=0

    def __getattr__(self,name):return getattr(self.view,name)

    def complete(self,request):
        from branch_rollout import choice
        from structured_actions import validate_target
        response=self.view.complete(copy.deepcopy(request))
        try:
            target=choice(response);validate_target(target,request['response_schema'])
        except (ValueError,KeyError,TypeError):return response
        call=self.view.calls[-1]
        self.records.append({'request':copy.deepcopy(request),'response':copy.deepcopy(response),
            'target':target,'sample_id':response['_sample_id'],'role':request['metadata']['agent_role'],
            'step':self.step_index,'evidence':{'source':'same frozen model public observation',
                'policy_version':self.version,'sampling_seed':call.get('sampling_seed')}})
        return response


def make_continuation(policy,seed,mode,ocr):
    if mode=='policy':return PolicyContinuation(policy,seed)
    if mode=='public-teacher':
        from grounded_teacher import PublicTeacher
        return PublicTeacher(seed,ocr,delegate=True)
    raise ValueError('unknown branch continuation mode: '+str(mode))
