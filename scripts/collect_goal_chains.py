"""Collect executed repair successors, with native kill/playing outcome gates.

Original failures stay in audit, never as positive targets. Tower's existing
privileged expert proposes training-only labels, never student observations.
Target selects only visible pixels and actual find_ui output coordinates.
"""
import argparse
from collections import Counter
import copy
from functools import partial
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from human_sft_data import sha,lines
from pipeline_common import dump
from goal_chain_teacher import GroundedTeacher,TeacherAbstain,tool,tap,target_center

OUT=ROOT/'.tools/goal-chain-sft-v1/collection-v1'
STORE=ROOT/'.tools/ui-expansion-training-v1/game-runtime/data/games'


def success(game,reading):
    d=reading.get('details',{})
    if reading.get('metric_valid') is not True:return False
    if game=='general_tower_v2':
        return d.get('towers',0)>=2 and d.get('kill_points',0)>=120 and d.get('lives',0)>=18 and d.get('wave',0)>=2 and d.get('phase')=='prep'
    return d.get('hits',0)>=8 and reading.get('value',0)>=500


def collect(game,seed,split,viewport,scenario,out,ocr):
    from training.env import BrowserEnv
    from training import success_demonstrations as demos
    from training.registry import get_game
    from agent_runtime import make_agent
    from rendered_teacher import capture
    demos.get_game=partial(get_game,store=STORE)
    definition=demos.teacher_game(game,out,tuple(viewport)) if game=='general_tower_v2' else get_game(game,store=STORE)
    if game!='general_tower_v2':
        from dataclasses import replace
        definition=replace(definition,spec=replace(definition.spec,viewport=tuple(viewport)))
    folder=out/'episodes'/f'{game}-{seed}';folder.mkdir(parents=True,exist_ok=True);(folder/'images').mkdir(exist_ok=True)
    teacher=GroundedTeacher(folder,game,seed,split);agent=make_agent(teacher,interaction=True,ocr=ocr)
    events=[];injected=False;remaining=[];deferred=None;failure_context=[];last_point=None;repaired=False
    interval=20 if game=='general_tower_v2' else 4
    with BrowserEnv(definition,seed=seed,max_seconds=200 if game=='general_tower_v2' else 30,step_frames=interval) as env:
        result=env.reset();planner=demos.Planner(env,game) if game=='general_tower_v2' else None
        augmentation=None
        if game=='general_target_v1':
            dx=[-65,-25,0,30,65][seed%5];dy=[-45,-15,20,45][seed%4]
            env._runner.run(env.browser.page.evaluate('([x,y])=>{const e=document.querySelector("#startBtn");if(e)e.style.transform=`translate(${x}px,${y}px)`}',[dx,dy]))
            from gga.protocol import Action
            result=env.step(Action('skip',{},{}));augmentation={'start_button_translate_px':[dx,dy],'visible_collection_only':True}
        initial=copy.deepcopy(result.info['reading']);post_start_verify=None
        for step in range(200 if game=='general_tower_v2' else 140):
            if result.terminated or result.truncated or (success(game,result.info['reading']) and (scenario=='clean' or (injected and not remaining and repaired))):break
            before=copy.deepcopy(result.info['reading']);private=planner.state() if planner else None
            kind='';target=None;query=None;snapshot=None;verify=None;bad=False
            if remaining:
                plan=remaining.pop(0);kind=plan['kind'];target=plan.get('target');query=plan.get('query');bad=True
            elif game=='general_tower_v2':
                if not injected and private['started'] and ((scenario=='repeat_click' and not private['towers']) or (scenario in {'restart','sell'} and len(private['towers'])>=2)):
                    injected=True
                    if scenario=='repeat_click':remaining=[{'kind':'injected_repeated_no_effect','target':tool('click',x=viewport[0]//2,y=viewport[1]//2)}]*3
                    elif scenario=='restart':remaining=[{'kind':'injected_wrong_restart','query':'Restart'}]
                    else:
                        tower=private['towers'][0];x,y=planner.canvas(private,tower['x'],tower['y'])
                        remaining=[{'kind':'injected_select_to_sell','target':tool('click',x=round(x),y=round(y))},
                            {'kind':'injected_wrong_sale','query':'Sell'}]
                    plan=remaining.pop(0);kind=plan['kind'];target=plan.get('target');query=plan.get('query');bad=True
                elif not private['started']:
                    kind='grounded_start';query='Start Game';snapshot=f'start_{step}';post_start_verify={'snapshot_id':snapshot,'kind':'text_disappeared','query':'Start Game'}
                else:
                    if deferred is not None:planned=deferred;deferred=None
                    else:
                        planned=planner.plan(private)
                        if planned['action']['tool']=='press_key' and planned['action']['params'].get('key')=='1':
                            deferred=planned;planned={'action':{'tool':'press_key','params':{'key':'Escape'}}}
                    action=planned['action'];key=action.get('params',{}).get('key')
                    if action['tool']=='press_key':target=tap(key);kind='select_tower' if key=='1' else 'cancel_stale_selection' if key=='Escape' else 'start_defended_wave'
                    elif action['tool']=='click':target=tool('click',**action['params']);kind='place_before_combat'
                    else:target=tool('sequence',steps=[{'keys':[],'buttons':[],'duration_ms':500}]);kind='observe_defended_combat'
                    verify=post_start_verify;post_start_verify=None
                    if key in {'n','N'}:
                        snapshot=f'wave_{step}';post_start_verify={'snapshot_id':snapshot,'kind':'text_disappeared','query':'Send Wave'}
            else:
                view=capture(env)
                menu=any('start'==e['text'].strip().lower() for e in view['elements'] if e['tag']=='button')
                if not injected and menu and scenario in {'repeat_click','held_pointer','ignored_ui_result'}:
                    injected=True;point=[viewport[0]//2,round(viewport[1]*.44)]
                    remaining=([{'kind':'injected_repeated_no_effect','target':tool('click',x=point[0],y=point[1])}]*3 if scenario=='repeat_click' else
                        [{'kind':'injected_ignored_ui','target':tool('click',x=point[0],y=point[1]),'query':'START'}] if scenario=='ignored_ui_result' else
                        [{'kind':'injected_held_pointer','target':tool('sequence',steps=[{'x':point[0],'y':point[1],'keys':[],'buttons':['left'],'duration_ms':100}])}])
                    plan=remaining.pop(0);kind=plan['kind'];target=plan['target'];query=plan.get('query');bad=True
                elif not injected and scenario=='stale_target' and before['details'].get('hits',0)>=2 and last_point:
                    injected=True;target=tool('click',x=last_point[0],y=last_point[1]);kind='injected_stale_target';bad=True
                    remaining=[{'kind':kind,'target':target}]*2
                elif menu:
                    kind='grounded_start';query='START';snapshot=f'start_{step}';post_start_verify={'snapshot_id':snapshot,'kind':'text_disappeared','query':'START'}
                else:
                    point=target_center(result.observation.image)
                    if point is None:
                        from gga.protocol import Action
                        result=env.step(Action('skip',{},{}));continue
                    last_point=point;target=tool('click',x=point[0],y=point[1]);kind='fresh_visible_target';verify=post_start_verify;post_start_verify=None
            teacher.prepare(step,kind,target,query=query,snapshot=snapshot,verify=verify,injected=bad)
            first=len(teacher.records)
            try:action=agent.step(result.observation,env.tools())
            except TeacherAbstain as error:
                events.append({'step':step,'abstained':str(error)});break
            trace=copy.deepcopy(agent.last_trace);result=env.step(action);after=copy.deepcopy(result.info['reading'])
            if not result.observation.last_action.get('ok'):raise ValueError('executed input rejected')
            if trace.get('status')!='complete':
                dump(folder/'rejected-runtime.json',{'step':step,'kind':kind,'trace':trace,'recent_targets':[r['target'] for r in teacher.records[-5:]]})
                raise ValueError('collector runtime fallback is not a teacher label: '+str(trace.get('status')))
            if bad:failure_context.append({'step':step,'kind':kind,'action':{'tool':action.tool,'params':action.params}})
            elif injected and not remaining:repaired=True
            event={'step':step,'kind':kind,'injected_failure':bad,'action':{'tool':action.tool,'params':action.params},
                'before':before,'after':after,'execution':result.observation.last_action,'trace':trace}
            events.append(event)
            for row in teacher.records[first:]:
                row['failure_context_kind']=scenario;row['failure_prefix_observed']=bool(failure_context)
                row['execution_proof']={'physical_tool':action.tool,'physical_params':action.params,'native_before':before,'native_after':after}
                row['sft_weight']=.25 if kind=='observe_defended_combat' else 1.
            if len(events)%20==0:print('GOAL_CHAIN_PROGRESS',game,seed,step,after['details'],flush=True)
        final=copy.deepcopy(result.info['reading']);passed=success(game,final)
        (folder/'final.jpg').write_bytes(result.observation.image)
    rows=[]
    if passed:
        executed={e['step']:e for e in events if 'after' in e}
        for row in teacher.records:
            if row['collector_injected_failure']:continue
            event=executed[row['source_step']]
            if row['kind']=='observe_defended_combat' and event['after']['details'].get('kill_points',0)<=event['before']['details'].get('kill_points',0):continue
            row.update(native_event_verified=True,ppo_eligible=False,source_kind='executed-successor-correction',
                supervision={'future_results_in_prompt':False,'native_success_verified':True,'injected_failures_are_positive_targets':False,
                    'teacher_private_state_in_prompt':False,'tower_planner_uses_training_only_native_state':game=='general_tower_v2',
                    'individual_call_causal_credit_claimed':False},verification={'final':final,'whole_episode_accepted':True})
            rows.append(row)
    summary={'game':game,'seed':seed,'split':split,'viewport':viewport,'scenario':scenario,'accepted':passed,'rows':len(rows),
        'initial':initial,'final':final,'injected_failure_observed':bool(failure_context),'augmentation':augmentation,
        'teacher_state_in_student_messages':False,'fixed_step_teacher_not_model_score':True}
    (folder/'rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    dump(folder/'audit.json',{'summary':summary,'events':events,'injected_failure_context':failure_context});print('GOAL_CHAIN_EPISODE',json.dumps(summary),flush=True)
    return summary


def export(out):
    rows=[];episodes=[];seen={};duplicate=0
    for path in sorted((out/'episodes').glob('*/audit.json')):
        audit=json.loads(path.read_text());episodes.append(audit['summary'])
        for row in lines(path.parent/'rows.jsonl'):
            key=(row['game'],row['id'])
            if key in seen:
                if seen[key]['target']!=row['target']:raise ValueError('same public request has conflicting teacher targets')
                duplicate+=1;continue
            seen[key]=row
            for m in row['messages']:
                if not isinstance(m['content'],list):continue
                for p in m['content']:
                    if p['type']=='image':
                        source=path.parent/p['path'];dest=out/p['path'];dest.parent.mkdir(exist_ok=True)
                        if not dest.exists():dest.write_bytes(source.read_bytes())
            rows.append(row)
    for split in ['train','validation']:(out/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows if r['split']==split),encoding='utf-8')
    files={p.relative_to(out).as_posix():sha(p) for p in [out/'train.jsonl',out/'validation.jsonl',*sorted((out/'images').glob('*'))]}
    spec={'schema':'gga-goal-chain-correction-v1','rows':sum(r['split']=='train' for r in rows),'validation_rows':sum(r['split']=='validation' for r in rows),
        'games':dict(Counter(r['game'] for r in rows if r['split']=='train')),'validation_games':dict(Counter(r['game'] for r in rows if r['split']=='validation')),
        'files_sha256':files,'episodes':episodes,'duplicates_removed':duplicate,'ppo_enabled':False,
        'injected_bad_actions_excluded':True,'source_kind':'executed expert repair successor + complete native success'}
    dump(out/'manifest.json',spec);return spec


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--smoke',action='store_true');args=p.parse_args()
    out=args.out.resolve()
    if not out.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools collection directory required')
    out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir(exist_ok=True)
    identity={'collector_sha256':sha(Path(__file__)),'teacher_sha256':sha(ROOT/'kaggle/goal_chain_teacher.py'),'smoke':args.smoke}
    if (out/'collection-lock.json').exists() and json.loads((out/'collection-lock.json').read_text())!=identity:raise ValueError('collector changed; fresh output required')
    dump(out/'collection-lock.json',identity)
    from offline_ocr import OCRProcess
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    scenarios={'general_tower_v2':['clean','repeat_click','restart','sell'],'general_target_v1':['clean','repeat_click','held_pointer','ignored_ui_result']}
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr, \
        patch('ui_grounding.public_ui',lambda raw,frame:{'frame':frame,'rectangles':[],'status':'not_computed_for_rendered_expert'}), \
        patch('ui_grounding.refine_click',lambda action,obs:action):
        for gi,game in enumerate(scenarios):
            for split,count in [('train',1 if args.smoke else (16 if gi==0 else 32)),('validation',0 if args.smoke else (6 if gi==0 else 8))]:
                for i in range(count):
                    seed=3061000+gi*1000+(100000 if split=='validation' else 0)+i
                    viewport=([800,900] if args.smoke else [[800,900],[960,720],[1024,768]][i%3]) if split=='train' else [[880,920],[900,700]][i%2]
                    path=out/'episodes'/f'{game}-{seed}'/'audit.json'
                    if not path.exists():collect(game,seed,split,viewport,scenarios[game][i%4],out,ocr)
                    spec=export(out);print('GOAL_CHAIN_COUNTS',spec['rows'],spec['validation_rows'],flush=True)


if __name__=='__main__':main()
