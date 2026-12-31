"""Nonrecursive forks of actual fixed-step game/agent trajectories.

Reset + exact response/input prefix replay reconstructs environment, held input,
agent memory, call stack, and tool caches. Every public observation, private
reading and model request is checked. Mismatches fail closed. There is no claim
that an observation snapshot can restore a browser's hidden JavaScript state.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import asdict

from branch_credit import canonical, make_candidates, monte_carlo_credit, ppo_record

_debug_images = {}


class ReplayMismatch(BaseException):
    # Runtime converts ordinary Exceptions into fallback skip. Replay failures
    # must escape that handler rather than generating apparently valid evidence.
    pass


def verify_fingerprint(actual, expected, where):
    if actual != expected:
        fields = [key for key in actual.keys() | expected.keys() if actual.get(key) != expected.get(key)]
        import os
        if os.environ.get('GGA_REPLAY_DEBUG') and 'pixels' in fields:
            from pathlib import Path
            folder = Path(os.environ['GGA_REPLAY_DEBUG'])
            folder.mkdir(parents=True, exist_ok=True)
            for label, item in [('actual', actual), ('expected', expected)]:
                if item['pixels'] in _debug_images:
                    (folder/(where.replace(' ', '_')+'-'+label+'.jpg')).write_bytes(_debug_images[item['pixels']])
        raise ReplayMismatch(where+'; differing fields: '+','.join(sorted(fields)))


def response_for(value, sample_id=-1):
    return {'_sample_id': sample_id,
            'choices': [{'message': {'content': json.dumps(value, ensure_ascii=False)},
                         'finish_reason': 'stop'}],
            'usage': {'completion_tokens': 0}}


def choice(response):
    if response['choices'][0].get('finish_reason') != 'stop':
        raise ValueError('incomplete JSON is not a valid candidate')
    return json.loads(response['choices'][0]['message']['content'])


def fingerprint(result):
    obs = result.observation
    # Strict decoded pixels avoid JPEG encoding differences without tolerating
    # changed game geometry, timers, hidden score or held-input state.
    from PIL import Image
    import io
    with Image.open(io.BytesIO(obs.image)) as image:
        pixels = hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()
    import os
    if os.environ.get('GGA_REPLAY_DEBUG'):
        _debug_images[pixels] = obs.image
    return {'pixels': pixels, 'frame': obs.frame, 'elapsed_s': obs.elapsed_s,
            'held': obs.held, 'program': obs.program, 'program_left_s': obs.program_left_s,
            'last_action': obs.last_action, 'info': obs.info,
            'reading': result.info['reading'],
            'terminated': result.terminated, 'truncated': result.truncated}


def task_value(reading, scoring, cfg, game):
    """Bounded native outcome plus startup; no query/experiment success reward."""
    from gga.scoring import normalize
    if not reading.get('metric_valid'):
        if reading.get('state') in {'menu', 'setup'}:
            # A declared title screen has a measurable startup outcome (not
            # started). Do not invent native score for unavailable/unknown data.
            return 0.
        raise ValueError('branch has no valid native score: '+canonical(reading))
    raw = reading['value']
    metric = cfg.get('reward_metrics', {}).get(game)
    if metric:
        raw = reading.get('details', {}).get(metric)
        if not isinstance(raw, (int, float)):
            raise ValueError('missing configured task metric: '+metric)
    score = normalize(raw, cfg.get('reward_references', {}).get(game, scoring['reference']),
                      scoring.get('direction', 'maximize'),
                      cfg.get('reward_floors', {}).get(game, scoring.get('floor', 0)))
    bonus=cfg.get('reward_repair',{}).get('start_bonus',.02)
    bonus=cfg.get('branch',{}).get('startup_bonus',bonus)
    return float(score)+(bonus if reading['state'] in {'playing', 'terminal'} else 0.)


def normalize_training_timing(agent):
    # Paused training has zero game time spent in inference. Remove wall latency
    # from public history so fast canned replay and real generation reconstruct
    # exactly the same requests. Real-time evaluation is never changed.
    for item in agent.recent:
        if 'latency_ms' in item:
            item['latency_ms'] = 0


class CaptureBackend:
    def __init__(self, policy, env=None, cfg=None):
        self.policy = policy
        self.records = []
        self.step_index = 0
        self.calls = []
        self.env, self.cfg = env, cfg or {}

    def before_call(self):
        if time.time()>self.cfg.get('collection_deadline_unix',float('inf')):
            raise InterruptedError('collection wall-time cap before next call')
        if self.env is None:
            return None
        from branch_timing import RolloutBoundary
        if self.env.at_limit():
            raise RolloutBoundary('time ended before another model call')
        return fingerprint(self.env.peek())

    def charge(self):
        if self.env is not None:
            self.env.charge(self.cfg['branch'].get('call_frames', 0))

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def complete(self, request):
        clock_before = self.before_call()
        if getattr(self.policy, 'is_public_teacher', False) or getattr(self.policy,'is_policy_continuation',False):
            self.policy.step_index = self.step_index
        original = copy.deepcopy(request)
        response = self.policy.complete(copy.deepcopy(request))
        self.policy.samples[-1].collection_origin = ('forced' if getattr(self.policy, 'is_public_teacher', False)
            else 'guided-model-demonstration' if getattr(self.policy,'curriculum_enabled',False) else 'actual-factual')
        call_record = copy.deepcopy(self.policy.calls[-1])
        self.calls.append(call_record)
        self.records.append({'request': original, 'response': copy.deepcopy(response),
                             'step': self.step_index, 'sample': self.policy.samples[-1],
                             'call_record': copy.deepcopy(call_record), 'clock_before': clock_before})
        self.charge()
        return response


class ReplayBackend(CaptureBackend):
    def __init__(self, policy, records, target, value, seed, env=None, cfg=None, continuation=None):
        super().__init__(policy, env, cfg)
        self.prefix, self.target, self.value = records, target, value
        self.index, self.intervened, self.seed = 0, False, seed
        self.suffix_calls = 0
        self.continuation = continuation or policy

    def complete(self, request):
        clock_before = self.before_call()
        index = self.index
        self.index += 1
        if index <= self.target:
            expected = self.prefix[index]
            if expected.get('clock_before') is not None:
                verify_fingerprint(clock_before, expected['clock_before'], 'call boundary '+str(index))
            if canonical(request) != canonical(expected['request']):
                raise ReplayMismatch('agent request differs at call '+str(index))
            if index < self.target:
                self.calls.append(copy.deepcopy(expected['call_record']))
                self.charge()
                return copy.deepcopy(expected['response'])
            self.intervened = True
            callback=getattr(self.continuation,'observe_intervention',None)
            if callback:callback(self.value)
            self.policy.torch.manual_seed(self.seed)
            self.policy.torch.cuda.manual_seed_all(self.seed)
            response = response_for(self.value, expected['response'].get('_sample_id', -1))
            self.calls.append({'request': copy.deepcopy(request), 'response': response,
                               'sample_id': response['_sample_id'], 'role': request['metadata']['agent_role']})
            self.charge()
            return response
        self.suffix_calls += 1
        response = self.continuation.complete(copy.deepcopy(request))
        if self.continuation.samples:
            self.continuation.samples[-1].collection_origin = 'counterfactual-continuation'
        self.calls.append(copy.deepcopy(self.continuation.calls[-1]))
        self.charge()
        return response


def make_training_agent(backend, cfg, ocr):
    from policy_owned_harness import install_classes
    from submission.delegation import DelegationConfig
    from submission.llm_interface import LLMConfig
    base = install_classes(ocr=ocr)[0]
    class TrainingAgent(base):
        def bind_clock(self):
            if hasattr(self, 'toolbox') and hasattr(self.toolbox, 'skills'):
                self.toolbox.skills.clock = lambda: float(getattr(self.toolbox.scene.obs, 'elapsed_s', 0))
        def _reset(self):
            super()._reset()
            self.bind_clock()
        def build_agent_request(self, *args, **kwargs):
            request = super().build_agent_request(*args, **kwargs)
            self.bind_clock()
            return request
    agent = TrainingAgent(backend, LLMConfig(model='local', max_tokens=192, max_images=1),
                          DelegationConfig(**cfg['rollout']['runtime']))
    agent.clock = lambda: 0.
    agent.diagnostic_decision_id = None
    return agent


def env_for(game, seed, cfg):
    from tower_environment import constrain
    game=constrain(game)
    if cfg['branch'].get('call_frames', 0):
        from branch_timing import timed_env
        return timed_env(game, seed, cfg)
    from training.env import BrowserEnv
    return BrowserEnv(game, seed=seed, max_seconds=cfg['branch']['train_seconds'],
                      step_frames=cfg['branch']['step_frames'])


def factual_replay_config(cfg,factual):
    """Reconstruct the recorded episode budget, including public remaining_s.

    Extending the new collection budget must not change any old prefix request.
    Never remove remaining_s from fingerprints or relax pixel/input checks.
    """
    import math
    initial=factual.get('initial',{});info=initial.get('info',{})
    if 'remaining_s' not in info:return cfg
    remaining=info['remaining_s'];frame=initial.get('frame',0)
    if type(remaining) not in (int,float) or not math.isfinite(remaining) or remaining<=0:
        raise ValueError('recorded episode remaining time is invalid')
    if type(frame) is not int or frame<0:raise ValueError('recorded initial frame is invalid')
    if info.get('fps',20)!=20:raise ValueError('recorded episode clock differs')
    if info.get('grid_frames',cfg['branch']['step_frames'])!=cfg['branch']['step_frames']:
        raise ValueError('recorded input frame interval differs')
    result=copy.deepcopy(cfg)
    # Old episodes keep their old raster/boot/codec. New episodes pin all
    # three. A renderer upgrade is never permission to waive old pixel checks.
    profile=factual.get('timing',{}).get('render_profile',{})
    for key in ['lossless_capture','deterministic_raster','boot_frames']:
        result['branch'].pop(key,None)
        if key in profile:result['branch'][key]=profile[key]
    result['branch']['train_seconds']=(round(remaining*20)+frame)/20
    return result


def collect_factual(policy, game, seed, sampling_seed, cfg, ocr):
    """Only this trajectory supplies decision points and PPO actor samples."""
    policy.torch.manual_seed(sampling_seed)
    policy.torch.cuda.manual_seed_all(sampling_seed)
    backend = CaptureBackend(policy, cfg=cfg)
    agent = make_training_agent(backend, cfg, ocr)
    steps = []
    public_actions=[];image_blobs={}
    started = time.monotonic()
    with env_for(game, seed, cfg) as env:
        result = env.reset()
        if cfg['branch'].get('call_frames', 0):
            backend.env = env
        initial = fingerprint(result)
        while not (result.terminated or result.truncated):
            if time.time()>cfg.get('collection_deadline_unix',float('inf')):
                raise InterruptedError('collection wall-time cap before next factual step')
            backend.calls.clear()
            backend.step_index = len(steps)
            before = fingerprint(result)
            from branch_timing import RolloutBoundary
            try:
                action = agent.step(result.observation, env.tools())
                if backend.env is not None and env.at_limit():
                    raise RolloutBoundary('time ended during the last call')
            except (RolloutBoundary, __import__('grounded_teacher').NoGroundedAction):
                result = env.latest
                steps.append({'before': before, 'action': None, 'after': fingerprint(result),
                              'trace': copy.deepcopy(agent.last_trace), 'unexecuted': True})
                break
            saved=None
            if cfg.get('collection_optimization',{}).get('save_controller_observations') and not backend.calls and action.tool!='skip':
                # Keep the actual public image at an automatic physical input.
                # No hypothetical model request or actor probability is invented.
                import base64
                obs=result.observation;key=hashlib.sha256(obs.image).hexdigest()
                image_blobs.setdefault(key,base64.b64encode(obs.image).decode())
                saved={'step':len(steps),'image_sha256':key,'frame':obs.frame,'elapsed_s':obs.elapsed_s,
                    'info':copy.deepcopy(obs.info),'held':copy.deepcopy(obs.held),
                    'last_action':copy.deepcopy(obs.last_action),'program':copy.deepcopy(obs.program),
                    'program_left_s':obs.program_left_s,'reading_before':copy.deepcopy(result.info['reading']),
                    'action':{'tool':action.tool,'params':copy.deepcopy(action.params)},
                    'source':'public controller observation','ppo_eligible':False,'model_request_recorded':False}
            normalize_training_timing(agent)
            result = env.step(action)
            if saved:
                saved['reading_after']=copy.deepcopy(result.info['reading']);public_actions.append(saved)
            steps.append({'before': before, 'action': {'tool': action.tool, 'params': action.params},
                          'after': fingerprint(result), 'trace': copy.deepcopy(agent.last_trace)})
    return {'game': game.spec.id, 'seed': seed, 'sampling_seed': sampling_seed,
            'version': policy.version, 'initial': initial, 'steps': steps,
            'source': ('public-teacher' if getattr(policy, 'is_public_teacher', False) else
                'model-demonstration' if getattr(policy,'curriculum_enabled',False) else 'policy'),
            'calls': backend.records, 'final_reading': result.info['reading'],
            'outcome': task_value(result.info['reading'], game.spec.scoring, cfg, game.spec.id),
            'wall_s': time.monotonic()-started, 'native_timeline': getattr(env, 'readings', []),
            'timing': {'call_frames': cfg['branch'].get('call_frames', 0),
                       'environment_contract': ('tower-one-x-wave-v1' if game.spec.id=='general_tower_v2' else None),
                       'training_clock_rate': __import__('training_clock').rate_for(cfg,game.spec.id),
                       'render_profile':{k:cfg['branch'][k] for k in ['lossless_capture','deterministic_raster','boot_frames'] if k in cfg['branch']}},
            'controller_observations':public_actions,'public_image_blobs':image_blobs}


def fork(policy, game, factual, target, value, suffix_seed, cfg, ocr, *, continuation=None):
    """Exactly one intervention; ordinary frozen-policy continuation, no search."""
    requested_episode_seconds=cfg['branch']['train_seconds']
    if game.spec.id=='general_tower_v2' and factual.get('timing',{}).get('environment_contract')!='tower-one-x-wave-v1':
        raise ValueError('old Tower replay has no1x contract; recollect rather than reuse its score')
    cfg=factual_replay_config(cfg,factual)
    if policy.version != factual['version']:
        raise ValueError('fork policy changed since factual collection')
    if continuation is None and cfg['branch'].get('inference_only_suffix', False):
        from eval_inference import EvaluationPolicyView
        continuation = EvaluationPolicyView(policy, suffix_seed)
        continuation.next_id = policy.next_id+1000000
    backend = ReplayBackend(policy, factual['calls'], target, value, suffix_seed, cfg=cfg, continuation=continuation)
    agent = make_training_agent(backend, cfg, ocr)
    target_step = factual['calls'][target]['step']
    import math
    max_steps = math.ceil(cfg['branch']['train_seconds']*20/cfg['branch']['step_frames'])
    horizon = min(max_steps, target_step+cfg['branch']['horizon_steps'])
    start = time.monotonic()
    with env_for(game, factual['seed'], cfg) as env:
        result = env.reset()
        timed = bool(cfg['branch'].get('call_frames', 0))
        if timed:
            backend.env = env
        verify_fingerprint(fingerprint(result), factual['initial'], 'reset environment')
        start_frame = factual['steps'][target_step]['before']['frame']
        if timed:
            start_frame = factual['calls'][target]['clock_before']['frame']
            env.stop_frame = min(env.max_frames, start_frame+round(cfg['branch']['horizon_seconds']*20))
        start_value = task_value(factual['steps'][target_step]['before']['reading'],
                                 game.spec.scoring, cfg, game.spec.id)
        if timed:
            start_value = task_value(factual['calls'][target]['clock_before']['reading'], game.spec.scoring, cfg, game.spec.id)
            horizon = max_steps
        actions = []
        wave_target=None
        if game.spec.id=='general_tower_v2' and cfg['branch'].get('tower_wave_episode'):
            start_reading=factual['calls'][target]['clock_before']['reading'] if timed else factual['steps'][target_step]['before']['reading']
            d=start_reading.get('details',{})
            if start_reading.get('state')!='playing' or d.get('phase')!='prep':
                raise ValueError('Tower wave forks must begin in a real preparation interval')
            wave_target=d['wave']+1
            if timed:env.stop_frame=min(env.max_frames,start_frame+round(cfg['branch'].get('wave_max_seconds',120)*20))
        for step in range(horizon):
            if time.time()>cfg.get('collection_deadline_unix',float('inf')):
                raise InterruptedError('collection wall-time cap before next fork step')
            if result.terminated or result.truncated or (timed and env.at_limit()):
                break
            if step <= target_step:
                verify_fingerprint(fingerprint(result), factual['steps'][step]['before'], 'environment prefix step '+str(step))
            backend.calls.clear()
            if continuation is not None:
                continuation.step_index = step
            from branch_timing import RolloutBoundary
            try:
                action = agent.step(result.observation, env.tools())
                if timed and env.at_limit():
                    raise RolloutBoundary('horizon ended while reasoning')
            except RolloutBoundary:
                result = env.latest
                break
            normalize_training_timing(agent)
            if step < target_step and {'tool': action.tool, 'params': action.params} != factual['steps'][step]['action']:
                raise ReplayMismatch('physical prefix input differs')
            result = env.step(action)
            if step >= target_step:
                decisions=[]
                for call in backend.calls:
                    try:decisions.append({'sample_id':call.get('sample_id'), 'value':choice(call['response'])})
                    except (ValueError,KeyError,TypeError):pass
                actions.append({'step': step, 'frame': result.observation.frame, 'action': {'tool': action.tool, 'params': action.params},
                                'reading': result.info['reading'], 'last_action':copy.deepcopy(result.observation.last_action),
                                'model_decisions':decisions,
                                'trace': copy.deepcopy(agent.last_trace)})
                if wave_target is not None:
                    d=result.info['reading'].get('details',{})
                    if d.get('wave')==wave_target and d.get('phase') in {'prep','win','over'}:break
        if not backend.intervened:
            raise ReplayMismatch('target call not reached')
        finish = task_value(result.info['reading'], game.spec.scoring, cfg, game.spec.id)
        reward = finish-start_value
        if timed and not cfg['branch'].get('final_outcome_only',False):
            from branch_timing import native_return
            reward = native_return(env.readings, start_frame, start_value, game, cfg)
    return {'task_return': reward,
            'replay_episode_seconds':cfg['branch']['train_seconds'],
            'requested_episode_seconds':requested_episode_seconds,
            'training_clock_rate': __import__('training_clock').rate_for(cfg,game.spec.id),
            'cost': min(cfg['branch']['cost_cap'], backend.suffix_calls*cfg['rollout']['call_cost']),
            'valid': True, 'replay_verified': True, 'final_reading': result.info['reading'],
            'end_frame': result.observation.frame, 'suffix_calls': backend.suffix_calls,
            'suffix_seed': suffix_seed, 'wall_s': time.monotonic()-start,
            'horizon_steps': cfg['branch']['horizon_steps'], 'recursive_branching': False,
            'continuation_source': 'public-teacher' if getattr(continuation, 'is_public_teacher', False) else 'policy',
            'wave_target':wave_target,
            'actions': actions}


def select_nodes(factual, count, min_remaining_steps=0):
    # Stratify over time/roles; never select points from a counterfactual suffix.
    eligible = [i for i, c in enumerate(factual['calls'])
                if c['response']['choices'][0].get('finish_reason') == 'stop'
                and (not min_remaining_steps or c['step'] <= len(factual['steps'])-min_remaining_steps)]
    if len(eligible) <= count:
        return eligible
    indices = [round(j*(len(eligible)-1)/(count-1)) for j in range(count)] if count > 1 else [len(eligible)//2]
    return [eligible[j] for j in indices]


def collect_nodes(policy, game, factual, cfg, ocr, on_node=None, on_records=None):
    from structured_actions import validate_target
    ppo, corrections, reports = [], [], []
    if cfg['branch'].get('failure_sampling'):
        from failure_sampling import select_failures
        selection = select_failures(factual, cfg['branch']['nodes_per_episode'], cfg)
    else:
        selection = [{'index': i, 'kind': 'time_stratified'} for i in select_nodes(factual, cfg['branch']['nodes_per_episode'], cfg['branch']['horizon_steps'])]
    for selected in selection:
        index = selected['index']
        if time.time() > cfg.get('deadline_unix', float('inf'))-600:
            raise InterruptedError('reserve time before the next branch node')
        node = factual['calls'][index]
        request = node['request']
        try:
            original = choice(node['response'])
            validate_target(original, request['response_schema'])
            draws, raw_draws, root_samples = [], [], []
            for draw in range(cfg['branch']['policy_draws']):
                seed = cfg['sampling_seed']+100000+index*100+draw
                policy.torch.manual_seed(seed)
                policy.torch.cuda.manual_seed_all(seed)
                draws.append(choice(policy.complete(copy.deepcopy(request))))
                root_samples.append(policy.samples[-1])
                policy.samples[-1].collection_origin = 'auxiliary'
                raw_draws.append({'sampling_seed': seed, 'value': draws[-1],
                    'tokens': policy.samples[-1].tokens.tolist(),
                    'behavior_logps': policy.samples[-1].old_logps.tolist(), 'policy_version': policy.version})
                # Auxiliary samples are evidence for V, not actor experience.
                policy.samples.pop()
            candidates = make_candidates(request, original, draws,
                                         count=cfg['branch']['candidates'], seed=factual['seed']+index, ocr=ocr)
            outcomes = {}
            for c in candidates:
                outcomes[c.key] = []
                for rep in range(cfg['branch']['suffix_repeats']):
                    if time.time() > cfg.get('deadline_unix', float('inf'))-600:
                        raise InterruptedError('reserve time before the next suffix rollout')
                    start_samples = len(policy.samples)
                    try:
                        outcomes[c.key].append(fork(policy, game, factual, index, c.value,
                            cfg['sampling_seed']+200000+index*100+rep, cfg, ocr))
                    finally:
                        del policy.samples[start_samples:]
            credit = monte_carlo_credit(candidates, outcomes, min_margin=cfg['branch']['min_margin'])
            if credit['accepted']:
                import statistics
                values = [credit['candidate_values'][c.key] for c in candidates for _ in c.policy_draws]
                scale = max(.02, statistics.pstdev(values))
                credit['advantage_scale'] = scale
                credit['normalized_advantage'] = max(-5., min(5., credit['advantage']/scale))
            report = {'call_index': index, 'step': node['step'], 'role': node['sample'].role,
                      'source': 'factual-trajectory-only', 'credit': credit,
                      'selection': selected,
                      'candidates': [asdict(c) for c in candidates], 'outcomes': outcomes,
                      'policy_draws_raw': raw_draws}
            if credit['accepted'] and cfg['branch'].get('train_sampled_roots'):
                from branch_credit import root_advantages
                advantages = root_advantages(candidates, outcomes, draws, margin=cfg['branch']['min_margin'])
                report['root_advantages'] = advantages
                for j, (sample, advantage) in enumerate(zip([node['sample'], *root_samples], advantages)):
                    if abs(advantage) <= 1e-8:
                        continue
                    origin = 'factual' if j == 0 else 'policy-root'
                    if j:
                        sample.collection_origin = 'policy-root'
                    ppo.append(ppo_record(sample, game.spec.id, advantage, origin=origin, root_verified=True))
            elif credit['accepted'] and abs(credit['advantage']) > 1e-8:
                ppo.append(ppo_record(node['sample'], game.spec.id, credit['normalized_advantage'], origin='factual'))
            if credit['accepted'] and credit['correction_key']:
                winner = next(c for c in candidates if c.key == credit['correction_key'])
                corrections.append({'request': copy.deepcopy(request), 'target': winner.value,
                                    'game': game.spec.id, 'seed': factual['seed'],
                                    'origin': 'forced-counterfactual', 'ppo_eligible': False,
                                    'parent_call_index': index, 'evidence': credit})
        except ReplayMismatch as error:
            report = {'call_index': index, 'accepted': False, 'reason': str(error), 'replay_mismatch': True}
        except ValueError as error:
            report = {'call_index': index, 'accepted': False, 'reason': str(error)}
        reports.append(report)
        if on_node:
            on_node(report)
        if on_records:
            on_records(list(ppo))
    return ppo, corrections, reports
