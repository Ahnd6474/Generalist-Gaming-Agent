"""Real-time collection using the existing controllers/repair/context harness."""
import copy
import json
import os
import time
from pathlib import Path
from contextlib import contextmanager


class DisabledStartupReward:
    """Explicit zero-reward implementation for the legacy rollout interface.

    The pinned legacy constructor requires strictly positive coefficients. This
    experiment uses native team returns only, so no lifecycle reward is created.
    """
    def __init__(self,cfg):
        if set(cfg)!={'wait_cost_per_second','success_bonus','failure_penalty'} or any(v!=0 for v in cfg.values()):
            raise ValueError('disabled startup tracker requires explicit zero coefficients')
    def initialize(self,reading):pass
    def transition(self,before,after,duration_s,elapsed_s,*,final=False):
        import math
        if not math.isfinite(duration_s) or duration_s<0:raise ValueError('invalid native startup interval')
        return 0.,[]
    def summary(self):return {'enabled':False,'training_only':True,'lifecycle_reward_used':False}


@contextmanager
def native_only_startup(rollout,cfg):
    original=rollout.StartupReward
    DisabledStartupReward(cfg)  # Validate before replacing the runtime binding.
    rollout.StartupReward=DisabledStartupReward
    try:yield
    finally:rollout.StartupReward=original


def telemetry_agent(base,episode_seconds):
    class Agent(base):
        def step(self,obs,tools):
            self.value_wall=time.monotonic();return super().step(obs,tools)
        def build_agent_request(self,obs,tools,frame,elapsed):
            request=super().build_agent_request(obs,tools,frame,elapsed)
            timed=bool(getattr(self.backend,'cfg',{}).get('branch',{}).get('call_frames'))
            wall=0. if timed else max(0.,time.monotonic()-getattr(self,'value_wall',time.monotonic()))
            remaining=obs.info.get('remaining_s')
            if not isinstance(remaining,(int,float)):remaining=max(0.,episode_seconds-obs.elapsed_s)
            request.setdefault('metadata',{})['critic_state']={'episode_seconds':episode_seconds,
                'public_elapsed_s':obs.elapsed_s+wall,'remaining_s':max(0.,remaining-wall),
                'program_left_s':obs.program_left_s,'depth':len(self.stack),'frame_actions':frame.actions,
                'held_count':len(obs.held.get('keys',[]))+len(obs.held.get('buttons',[])),
                'internal_elapsed_s':0. if timed else elapsed,'frame_id':frame.id,
                'parent_frame_id':self.stack[-2].id if len(self.stack)>1 else None}
            return request
    return Agent


def mc_reward_validity(points,game,scoring,cfg):
    """Validate the ledger actually consumed by MC, independently of old delta PPO."""
    from call_advantage import native_ledger
    try:
        if not points:raise ValueError('no native score probes')
        if any(p['reading'].get('metric_valid') is False and p['reading'].get('state')!='menu' for p in points):
            raise ValueError('native score reader explicitly invalid')
        ledger=native_ledger(points,game,scoring,cfg)
    except ValueError as error:
        return {'source':'native-mc-ledger-v1','valid':False,'error':str(error)}
    return {'source':'native-mc-ledger-v1','valid':True,'points':len(points),
        'native_total':ledger['total'],'score_total':ledger['score_total'],
        'terminal_score_added_again':False,'restart_reward':'only increases above the previous best are paid'}


def repair_lifecycle_reader(game):
    """Keep recoverable Pixel Hop deaths/level transitions out of terminal latch.

    Only the pinned score-state expression changes; no inputs, score values,
    physics or assets on disk are changed. Repair before the JS input guard
    observes the reader, otherwise its terminal latch would block respawning.
    """
    from tower_environment import constrain
    game=constrain(game)
    if game.spec.id != 'independent_pixel_hop_v1':
        return game
    from dataclasses import replace
    from gga.state import Hook
    path = 'src/main.js'
    expected = '6db3d5d203d6bee201ae4cc19e0cb405e9af3f03d5f577bf1269d237a56e823b'
    if game.provenance['assets_sha256'].get(path) != expected or any(h.path == path for h in game.reader.hooks):
        raise ValueError('Pixel Hop lifecycle repair requires the pinned original reader')
    old = "(['dead','gameOver','levelComplete'].includes(game._state)?'terminal':'playing')"
    new = "((game._state==='gameOver'||(game._state==='dead'&&game._lives<=0))?'terminal':'playing')"
    hook = Hook(path, expected, replace=((old, new),))
    return replace(game, reader=replace(game.reader, hooks=(*game.reader.hooks, hook)))


@contextmanager
def native_lifecycle_readers(rollout,*,credit=False):
    original = rollout.get_game
    from training import delta_telemetry
    from tower_environment import compose_hooks
    original_delta=delta_telemetry.instrument_delta
    def instrument(game):
        if credit:
            from memory_credit_environment import instrument as memory_instrument
            game=memory_instrument(game)
        return compose_hooks(original_delta(game))
    delta_telemetry.instrument_delta=instrument
    rollout.get_game = lambda *args, **kwargs: repair_lifecycle_reader(original(*args, **kwargs))
    try:
        yield
    finally:
        rollout.get_game = original
        delta_telemetry.instrument_delta=original_delta


class TrainingPointerView:
    supports_tool_ppo=True
    def __init__(self,parent):object.__setattr__(self,'parent',parent)
    def __getattr__(self,name):return getattr(self.parent,name)
    def __setattr__(self,name,value):
        if name in {'calls','samples','next_id','context_episode_blocked'}:setattr(self.parent,name,value)
        else:object.__setattr__(self,name,value)
    def complete(self,request):
        from restored_point_head import as_action
        response=self.parent.complete(request)
        try:action=as_action(json.loads(response['choices'][0]['message']['content']))
        except ValueError:action=None
        self.point_context={'request':copy.deepcopy(request),'action':action,'call':self.calls[-1]} if action else None
        return response
    def refine(self,action,obs):
        from restored_point_head import refine
        return refine(self.parent,action,obs,getattr(self,'point_context',None))
    def predict_target_motion(self,action,obs):
        # Same predictor/ack estimate as the fixed1194 evaluation view.
        from target_motion_mse import predict
        ack=obs.last_action;previous=getattr(self,'last_target_basis',None);key=(ack.get('received_frame'),ack.get('frame'))
        if previous is not None and ack.get('tool')=='click' and ack.get('ok') and key!=getattr(self,'last_target_ack',None):
            delay=(ack['frame']-previous)/obs.info.get('fps',20)
            if .05<=delay<=1.5:self.target_effect_delay=.4*getattr(self,'target_effect_delay',delay)+.6*delay
            self.last_target_ack=key
        delay=getattr(self,'target_effect_delay',action.meta.get('public_motion',{}).get('estimated_dispatch_delay_s',.2)+obs.info.get('grid_frames',4)/obs.info.get('fps',20))
        action.meta.setdefault('public_motion',{})['estimated_effect_delay_s']=delay;self.last_target_basis=obs.frame
        return predict(self.parent,action,obs)


def play(policy,rollout,cfg,out,case,label,ocr,*,learn):
    os.environ['GGA_CONTEXT_RECOVERY_DIR']=str(out/label/'context-recovery')
    from pipeline_common import dump,episode_metrics
    from game_pipeline import objective_score
    from policy_owned_harness import install_classes
    base,box=install_classes(ocr=ocr)
    seconds=case.get('seconds',cfg['eval_seconds_by_game'].get(case['game'],cfg['eval_seconds']))
    Agent=telemetry_agent(base,seconds)
    rollout.MotorDelegatingAgent=Agent
    if learn:view=TrainingPointerView(policy)
    else:
        import eval_inference
        view=eval_inference.EvaluationPolicyView(policy,case['sampling_seed'])
    view.context_episode_blocked=False;points=[];active={};BaseGame=rollout.Game
    class AuditedGame(BaseGame):
        def __init__(self,game_id):super().__init__(game_id);active['game']=self;self.audit_episode_ready=False
        def initialize(self,*args,**kwargs):
            result=super().initialize(*args,**kwargs);self.audit_episode_ready=True;return result
        def is_terminal(self):return bool(view.context_episode_blocked) or super().is_terminal()
        def get_score(self):
            value=super().get_score()
            if (learn or cfg.get('execution_mode')=='all_game_rounds' or case['game']=='general_tower_v2') and self.reading:
                if case['game']=='general_tower_v2' and self.audit_episode_ready:
                    from tower_environment import check_reading
                    check_reading(self.reading)
                frame=getattr(getattr(self,'_browser',None),'episode_frame',points[-1]['frame'] if points else 0)
                if points and frame<points[-1]['frame']:
                    if getattr(self,'_browser',None) is None:return value
                    raise ValueError('native browser clock reset during an episode')
                point={'elapsed_s':frame/20,'frame':frame,'reading':copy.deepcopy(self.reading)}
                if not points or points[-1]!=point:points.append(point)
            return value
    rollout.Game=AuditedGame
    runtime=getattr(policy,'critic_runtime',None);old_probe=runtime.probe if runtime else None
    def probe():
        g=active['game'];g.get_score()
        if not points:raise ValueError('no native reward probe')
        return {'point':len(points)-1,'elapsed_s':points[-1]['elapsed_s']}
    if runtime:runtime.probe=probe if learn else None
    ecfg={**cfg['rollout'],'seconds':seconds,'train_games':cfg['train_games'],'heldout_games':cfg['eval_games'],
        'train_seeds':[case['seed']] if learn else [],'eval_seeds':[] if learn else [case['seed']],
        'sampling_seed':case['sampling_seed'],'save_rollout_tensors':False}
    try:
        with native_lifecycle_readers(rollout,credit=bool(cfg.get('credit_assignment'))), native_only_startup(rollout,ecfg['startup_reward']):
            ep,samples,_=rollout.play_aligned_episode(view,out,ecfg,game_id=case['game'],seed=case['seed'],label=label,learn=learn)
    except Exception:
        if not view.context_episode_blocked:raise
        ep=json.loads((out/label/'episode.json').read_text());samples=list(policy.samples) if learn else []
    finally:
        rollout.Game=BaseGame
        if runtime:runtime.probe=old_probe
    if view.context_episode_blocked:ep.update(status='context_unrecoverable',reward_valid=False)
    elif ep['status']!='complete':raise ValueError('native driver failed: '+label)
    rows=[json.loads(s) for s in (out/label/'transitions.jsonl').read_text().splitlines()]
    if cfg.get('reward_repair'):
        from repair_rewards import decorate
        points,proof=decorate(points,rows,cfg['reward_repair'])
        ep['repair_reward']=proof
        dump(out/label/'repair-reward.json',proof)
    ep['objective_score']=objective_score(ep,out/label,cfg)
    if cfg.get('execution_mode')=='all_game_rounds':
        from training.registry import get_game
        game=get_game(case['game'],store=Path(cfg['runtime'])/'data/games')
        proof=mc_reward_validity(points,case['game'],game.spec.scoring,cfg)
        if ep['status']!='complete' or view.context_episode_blocked:
            proof.update(valid=False,error='episode incomplete or context unrecoverable')
        ep['mc_reward_validity']=proof
    dump(out/label/'episode.json',ep)
    rows=[json.loads(s) for s in (out/label/'transitions.jsonl').read_text().splitlines()]
    metric=episode_metrics(out/label)
    from policy_owned_harness import audit_actions,VERSION
    metric['action_ownership']=audit_actions(rows);metric['action_policy']=VERSION
    if case['game']=='general_tower_v2':
        from tower_environment import CONTRACT
        from tower_wave_data import split_waves
        metric['environment_contract']=CONTRACT
        dump(out/label/'tower-waves.json',split_waves(rows))
    dump(out/label/'action-ownership.json',metric['action_ownership'])
    if learn or cfg.get('execution_mode')=='all_game_rounds' or case['game']=='general_tower_v2':dump(out/label/'native-points.json',points)
    policy.samples.clear();policy.calls.clear()
    return metric,samples,points,rows
