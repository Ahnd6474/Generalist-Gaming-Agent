"""Public-observation teacher for verified SFT, never a policy/value estimator."""
import copy
from types import SimpleNamespace

from grounded_candidates import proposal_pool


class NoGroundedAction(BaseException):
    pass


class PublicTeacher:
    is_public_teacher = True
    supports_tool_ppo = False
    version = 944

    def __init__(self, seed=0, ocr=None, *, delegate=True):
        import torch
        self.torch = torch
        self.seed, self.ocr, self.delegate = seed, ocr, delegate
        self.records, self.samples, self.calls = [], [], []
        self.next_id, self.step_index = -1000000, 0
        self.delegated = False
        self.role_inputs = {}

    def reset(self):
        self.__init__(self.seed,self.ocr,delegate=self.delegate)

    def complete(self, request):
        from agent_runtime import payloads
        from structured_actions import validate_target, order_required
        from branch_rollout import response_for
        role = request.get('metadata', {}).get('agent_role', 'main')
        state, _, _ = payloads(request['messages'])
        proposals, evidence = proposal_pool(request, seed=self.seed+len(self.records), ocr=self.ocr)
        proposals = [p for p in proposals if p['value'].get('name') not in {'crop','scroll'}
                     and not (self.delegated and p['category']=='delegate')]
        value = None
        if role == 'skill' and self.role_inputs.get(str(state.get('frame_id')), 0) >= 2:
            value = {'op': 'return', 'result': {'summary': 'Issued bounded public input. Inspect the current observation before choosing the next action.'}}
            try:
                validate_target(value, request['response_schema'])
            except ValueError:
                value = None
        if value is None and role == 'main' and self.delegate and not self.delegated and len(self.records) >= 3:
            candidate = next((p for p in proposals if p['category'] == 'delegate'), None)
            if candidate:
                value = candidate['value']
                self.delegated = True
        if value is None:
            if not proposals:
                raise NoGroundedAction('no publicly grounded teacher action for '+role)
            value = proposals[0]['value']
        value = order_required(value, request['response_schema'])
        validate_target(value, request['response_schema'])
        if value.get('op') == 'tool' and value.get('name') in {'click', 'press_key', 'navigate_maze', 'track_paddle', 'input_program', 'hold_pointer'}:
            key = str(state.get('frame_id'))
            self.role_inputs[key] = self.role_inputs.get(key, 0)+1
        self.next_id -= 1
        response = response_for(value, self.next_id)
        record = {'request': copy.deepcopy(request), 'response': response, 'target': copy.deepcopy(value),
                  'role': role, 'sample_id': self.next_id, 'step': self.step_index,
                  'evidence': {'source': 'public pixels, supplied objects and controls',
                               'image_sha256': evidence['image_sha256'], 'frame': evidence['frame']}}
        self.records.append(record)
        self.calls.append(record)
        self.samples.append(SimpleNamespace(id=self.next_id, version=self.version, role=role,
            tokens=self.torch.tensor([], dtype=self.torch.long), old_logps=None, inputs=None,
            collection_origin='forced'))
        return response
