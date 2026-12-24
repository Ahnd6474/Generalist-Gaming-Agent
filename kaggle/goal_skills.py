"""Actor-defined short experiments and episode-scoped options, without game rules."""
from __future__ import annotations

import copy
import time
from collections import OrderedDict


class GoalSkills:
    def inspect(self,experiment_id,section='overview',offset=0,limit=4):
        """Read original public evidence; pagination never changes stored runs."""
        if experiment_id not in self.runs:raise ValueError('unknown episode experiment')
        if section not in {'overview','effect','dispatches','predicate'}:raise ValueError('unknown result section')
        if type(offset) is not int or offset<0 or type(limit) is not int or not 1<=limit<=4:raise ValueError('invalid result page')
        original=self.runs[experiment_id]['result']
        value=({k:v for k,v in original.items() if k not in {'effect','dispatches','predicate'}}
            if section=='overview' else original.get(section,{}))
        page=copy.deepcopy(value);pagination={}
        if isinstance(page,list):
            pagination={'total':len(page),'next_offset':offset+limit if offset+limit<len(page) else None}
            page=page[offset:offset+limit]
        elif isinstance(page,dict):
            for key,items in list(page.items()):
                if not isinstance(items,list):continue
                pagination[key]={'total':len(items),'next_offset':offset+limit if offset+limit<len(items) else None}
                page[key]=items[offset:offset+limit]
        return {'experiment_id':experiment_id,'section':section,'offset':offset,'limit':limit,
            'value':page,'pagination':pagination,'source':'original episode public experiment result; not native reward'}

    def __init__(self, scene, *, clock=None):
        self.scene = scene
        self.clock = clock or time.monotonic
        self.active = None
        self.serial = 0
        self.runs = OrderedDict()
        self.library = OrderedDict()

    def release(self, obs):
        from submission.held_pointer import release
        action = release(obs)
        action.meta['source'] = 'host_tool_experiment_release'
        if self.active:
            action.meta['experiment_id'] = self.active['id']
            action.meta['origin_sample_id']=self.active.get('origin_sample_id')
            action.meta['experiment_phase']='start' if self.active['phase']=='prepare' else 'finish'
        return action

    def start(self, args, obs):
        from gga.protocol import validate
        from submission.public_tools import documented_key
        if self.active:
            raise ValueError('cancel the active experiment first')
        mode = args.get('mode', 'probe')
        if mode not in {'probe', 'plan', 'replay'}:
            raise ValueError('unknown experiment mode')
        source = self.library.get(args.get('name')) if mode == 'replay' else args
        if source is None:
            raise ValueError('unknown episode-scoped option')
        actions = copy.deepcopy(source.get('actions', []))
        if not 1 <= len(actions) <= (1 if mode == 'probe' else 4):
            raise ValueError('probe needs exactly1 action; a plan permits1..4')
        pointer_known=obs.held.get('pointer') is not None
        for action in actions:
            if set(action) - {'tool', 'params', 'target_slot'}:
                raise ValueError('unknown primitive action field')
            tool = action.get('tool')
            if tool not in {'click', 'move', 'press_key', 'sequence'}:
                raise ValueError('primitive must be click/move/press_key/sequence')
            params = action.get('params', {})
            slot = action.get('target_slot')
            if slot:
                if tool not in {'click', 'move'}:
                    raise ValueError('target_slot applies only to pointer primitives')
                params = {**params, 'x': 0, 'y': 0}
            elif mode == 'replay' and tool in {'click', 'move'}:
                raise ValueError('replay refuses old absolute pointer coordinates; use a target_slot')
            checked = validate(tool, params, obs.info['width'], obs.info['height'])
            if tool in {'click','move'}:pointer_known=True
            keys = [checked['key']] if tool == 'press_key' else [
                key for step in checked.get('steps', []) for key in step.get('keys', [])]
            if not all(documented_key(key, obs.info.get('controls', '')) for key in keys):
                raise ValueError('experiment keys must appear in public documented controls')
            if tool == 'press_key' and checked.get('hold_ms', 0) > 1000:
                raise ValueError('probe key hold is limited to1000ms')
            if tool == 'sequence':
                steps = checked['steps']
                for step in steps:
                    if 'x' in step and 'y' in step:pointer_known=True
                    if step.get('buttons') and not pointer_known:
                        raise ValueError('button sequence needs known pointer or explicit x/y')
                if steps and steps[-1] == {'keys': [], 'buttons': [], 'duration_ms': 0}:
                    steps.pop()
                # Bound both the program and the number of hidden decisions.
                duration_ms = sum(s.get('duration_ms', s.get('duration_frames', 0) * 1000 / obs.info.get('fps', 20)) for s in steps)
                if not steps or len(steps) > 3 or duration_ms > 1000:
                    raise ValueError('experiment sequence is limited to3steps/1000ms')
                if mode == 'replay' and any('x' in s or 'y' in s for s in steps):
                    raise ValueError('replay refuses absolute coordinates inside sequence')
                checked['steps'].append({'keys': [], 'buttons': [], 'duration_ms': 0})
            action['params'] = checked
            if slot:
                action['params'].pop('x', None)
                action['params'].pop('y', None)
        duration = args.get('duration_ms', 2500)
        if type(duration) is not int or not 300 <= duration <= 5000:
            raise ValueError('experiment budget must be300..5000ms')
        goal = copy.deepcopy(source.get('goal', {'kind': 'image_change'}))
        if goal.get('kind') not in {'image_change', 'object_displaced', 'object_state_changed', 'text_appeared', 'text_disappeared', 'object_count_increased'}:
            raise ValueError('unsupported public goal predicate')
        if goal['kind'].startswith('text_') and self.scene.ocr is None:
            raise ValueError('text goal requires a configured offline OCR backend')
        if goal['kind'] in {'text_appeared', 'text_disappeared', 'object_count_increased'} and not goal.get('query'):
            raise ValueError('named text/count goal requires a query')
        if goal['kind'] in {'object_displaced','object_state_changed'} and not (goal.get('query') or goal.get('target_slot')):
            raise ValueError('displacement goal requires a track query or target_slot')
        self.serial += 1
        self.active = {'id': 'experiment_' + str(self.serial), 'mode': mode,
            'actions': actions, 'goal': goal, 'prediction': args.get('prediction', '')[:180],
            'bindings': copy.deepcopy(args.get('bindings', {})), 'duration_s': duration / 1000,
            'phase': 'prepare', 'index': 0, 'start_s': None, 'wall_start': None,
            'dispatches': [], 'confirmations': 0, 'observed_frames': 0, 'last_check': None}
        return {'status': 'pending', 'experiment_id': self.active['id'],
            'prediction': self.active['prediction'], 'prediction_status': 'agent_hypothesis_unverified',
            'scope': 'short primitive experiment; no game-specific solution'}, self.release(obs)

    def finish(self, obs, status, reason, evidence=None):
        state = self.active
        result = {'status': status, 'experiment_id': state['id'], 'reason': reason,
            'origin_sample_id': state.get('origin_sample_id'),
            'prediction': state['prediction'], 'goal': copy.deepcopy(state['goal']),
            'predicate': evidence or {}, 'dispatches': copy.deepcopy(state['dispatches']),
            'effect': self.scene.effect(state['id']) if state['id'] in self.scene.snapshots else {},
            'observed_frame': obs.frame, 'elapsed_s': obs.elapsed_s,
            'scope': 'observed experiment, not proof of reward, causality or game success'}
        self.runs[state['id']] = {'result': result, 'actions': copy.deepcopy(state['actions']), 'goal': copy.deepcopy(state['goal'])}
        while len(self.runs) > 32:
            self.runs.popitem(last=False)
        action = self.release(obs)
        action.meta.update(experiment_phase='finish',experiment_status=status,
            experiment_primitive_count=len(state['dispatches']))
        self.active = None
        return action, {'tool': 'run_skill', 'result': result}

    def cancel(self, obs):
        if self.active:
            return self.finish(obs, 'cancelled', 'caller cancelled the experiment')
        return self.release(obs), {'tool': 'cancel_skill', 'result': {'status': 'idle'}}

    def remember(self, name, experiment_id):
        run = self.runs.get(experiment_id)
        if not isinstance(name, str) or not 1 <= len(name) <= 32:
            raise ValueError('option name must be1..32characters')
        if run is None or run['result']['status'] not in {'completed', 'predicate_observed'}:
            raise ValueError('only an observed completed experiment may be stored')
        self.library[name] = copy.deepcopy(run)
        self.library.move_to_end(name)
        while len(self.library) > 16:
            self.library.popitem(last=False)
        return {'status': 'stored', 'name': name, 'scope': 'current episode only',
            'evidence': copy.deepcopy(run['result']), 'learned_weights': False}

    def tick(self, obs):
        from gga.protocol import Action, validate
        if self.active is None:
            return None, None
        state = self.active
        if state['start_s'] is None:
            state.update(start_s=obs.elapsed_s, wall_start=self.clock())
        if (obs.elapsed_s - state['start_s'] > state['duration_s']
                or self.clock() - state['wall_start'] > state['duration_s'] + 2):
            return self.finish(obs, 'uncertain', 'experiment budget expired')
        if obs.last_action.get('ok') is False or obs.last_action.get('dropped') or obs.last_action.get('notice'):
            return self.finish(obs, 'failed', 'previous requested input rejected, dropped or replaced', obs.last_action)
        if state['phase'] == 'prepare':
            self.scene.snapshot(state['id'], include_texts=state['goal']['kind'].startswith('text_'))
            state['phase'] = 'execute'
        if state['phase'] == 'execute':
            step = state['actions'][state['index']]
            params = copy.deepcopy(step['params'])
            if step.get('target_slot'):
                tid = state['bindings'].get(step['target_slot'])
                target = self.scene.tracks.get(tid)
                if target is None or not target['visible'] or target['observed_frame'] != obs.frame:
                    return self.finish(obs, 'uncertain', 'bound target lost or ambiguous; no stale click')
                params.update(zip(('x', 'y'), [round(v) for v in target['center']]))
            params = validate(step['tool'], params, obs.info['width'], obs.info['height'])
            state['dispatches'].append({'tool': step['tool'], 'params': params,
                'requested_frame': obs.frame, 'acknowledged': False})
            state.update(phase='observe', observed_frames=0, last_check=obs.frame)
            return Action(step['tool'], params, {'source': 'host_tool_experiment_primitive',
                'bounded_host_input': True, 'experiment_id': state['id'], 'primitive_index': state['index'],
                'origin_sample_id':state.get('origin_sample_id'),'experiment_phase':'act'}), None
        dispatch = state['dispatches'][-1]
        if obs.frame <= dispatch['requested_frame'] or state['last_check'] == obs.frame:
            return Action('skip', {}, {'source': 'host_tool_experiment_wait', 'experiment_id': state['id'],
                'origin_sample_id':state.get('origin_sample_id'),'experiment_phase':'wait'}), None
        state['last_check'] = obs.frame
        ack = obs.last_action
        if ack.get('tool') == dispatch['tool'] and ack.get('ok') is True:
            dispatch['acknowledged'] = True
        if obs.program_left_s > 0:
            return Action('skip', {}, {'source': 'host_tool_experiment_wait', 'experiment_id': state['id'],
                'origin_sample_id':state.get('origin_sample_id'),'experiment_phase':'wait'}), None
        state['observed_frames'] += 1
        goal = state['goal']
        query = state['bindings'].get(goal.get('target_slot')) if goal.get('target_slot') else goal.get('query')
        evidence = self.scene.verify(state['id'], goal['kind'], query,
            axis=goal.get('axis', 'distance'), minimum=goal.get('minimum', 3))
        state['confirmations'] = state['confirmations'] + 1 if evidence['status'] == 'succeeded' else 0
        if state['confirmations'] >= 2 and all(d['acknowledged'] for d in state['dispatches']):
            return self.finish(obs, 'predicate_observed', 'predicate seen on two distinct frames after acknowledged inputs', evidence)
        if state['observed_frames'] >= 2:
            if not dispatch['acknowledged']:
                return self.finish(obs, 'uncertain', 'no matching successful dispatch acknowledgement', evidence)
            if state['index'] + 1 >= len(state['actions']):
                return self.finish(obs, 'completed', 'bounded experiment observed; goal success not established', evidence)
            state['index'] += 1
            state['phase'] = 'execute'
        return Action('skip', {}, {'source': 'host_tool_experiment_wait', 'experiment_id': state['id'],
            'origin_sample_id':state.get('origin_sample_id'),'experiment_phase':'wait'}), None
