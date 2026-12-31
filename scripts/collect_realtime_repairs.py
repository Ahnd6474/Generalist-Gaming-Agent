"""Actual unpaused Tower repairs and complete30s Target demonstrations."""
import argparse
import copy
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime,RUNTIME
configure_runtime();sys.path.insert(0,str(RUNTIME))
from human_sft_data import sha
from pipeline_common import dump
from goal_chain_teacher import tool
from realtime_repair_teacher import RealtimeTeacher
from realtime_repair_harness import install_repair_agent,pointer_state
from scripts.collect_goal_chains import export,success

OUT=ROOT/'.tools/realtime-repair-sft-v1/collection'


def arrow_macro():
    return tool('sequence',steps=[{'keys':['Escape'],'buttons':[],'duration_ms':50},
        {'keys':[],'buttons':[],'duration_ms':50},{'keys':['1'],'buttons':[],'duration_ms':50},
        {'keys':[],'buttons':[],'duration_ms':50}])


class DelayedTeacher(RealtimeTeacher):
    def complete(self,request):
        if not self.injected:time.sleep(self.delay)
        return super().complete(request)


def collect(game,seed,split,viewport,scenario,out,ocr,delay):
    from training import success_demonstrations as demos
    from training.registry import get_game
    from training.env import TrainingBrowser
    from gga.game import Game
    from gga.protocol import EpisodeEnded
    from skill_runtime import install_classes
    from training.runtime_rollout import fresh_after_effect,reward_boundary
    from training.graph_workflow import public_obs,image_file
    from target_native_labels import labelled_browser,TARGET_EXPORT
    demos.get_game=partial(get_game,store=RUNTIME/'data/games')
    if game=='general_target_v1':demos.EXPORTS[game]=TARGET_EXPORT
    definition=demos.teacher_game(game,out,tuple(viewport))
    definition=replace(definition,spec=replace(definition.spec,viewport=tuple(viewport)))
    folder=out/'episodes'/f'{game}-{seed}';folder.mkdir(parents=True,exist_ok=True);(folder/'images').mkdir(exist_ok=True)
    backend=DelayedTeacher(folder,game,seed,split);backend.delay=delay
    from submission.llm_interface import LLMConfig
    from submission.delegation import DelegationConfig
    cls=install_repair_agent(install_classes(ocr=ocr,preserve_controllers=True)[0],allow_injected=True)
    agent=cls(backend,LLMConfig(model='local-public-expert',max_tokens=512,max_images=1),DelegationConfig(max_calls=4,max_tokens=512,max_time_s=30))
    from gga.spec import load_games
    g=Game(game if game in load_games() else 'off_line');g.spec,g.reader=definition.spec,definition.reader
    g._browser=(labelled_browser(TrainingBrowser) if game=='general_target_v1' else TrainingBrowser)(definition,seed)
    planner=demos.Planner(SimpleNamespace(_runner=SimpleNamespace(run=g._run),browser=g._browser),game) if game=='general_tower_v2' else None
    events=[];injected=False;pending=[];deferred=[];started_at=None;last_point=None;complete=False
    initial=None;final=None;obs=None;final_elapsed=0.
    try:
        g.initialize({'minutes':2 if planner else 1,'wall_s':240});obs=g.get_observation();g.get_score();initial=copy.deepcopy(g.reading)
        if not planner:
            offset=([-40,0,40][seed%3] if split=='train' else [-65,65][seed%2])
            g._run(g._browser.page.evaluate('(x)=>{document.querySelector("#startBtn").style.transform=`translateX(${x}px)`}',offset))
            obs=g.get_observation()
        for step in range(700):
            if g.is_terminal() or obs.info['remaining_s']==0:complete=True;break
            g.get_score();before=copy.deepcopy(g.reading)
            if before['state']=='terminal':complete=True;break
            if before['state']=='playing' and started_at is None:started_at=obs.elapsed_s
            if planner and success(game,before):complete=True;break
            bad=False;query=None;target=None;tracking=False;kind=''
            if pending:
                target=pending.pop(0);kind='injected_failure';bad=True
            elif before['state']=='menu':query='Start Game' if planner else 'START';kind='grounded_start'
            elif planner:
                private=planner.state()
                if not injected and scenario!='clean' and ((scenario=='no_gold_loop' and private['gold']<50) or (scenario!='no_gold_loop' and not private['towers'])):
                    injected=True;bad=True;kind='injected_failure'
                    if scenario=='held_escape':target=tool('sequence',steps=[{'keys':['Escape'],'buttons':[],'duration_ms':50}])
                    elif scenario=='cancel_selection':target=tool('sequence',steps=[{'keys':['1'],'buttons':[],'duration_ms':50},{'keys':['Escape'],'buttons':[],'duration_ms':50},{'keys':[],'buttons':[],'duration_ms':50}])
                    else:
                        target=tool('click',x=viewport[0]//2,y=viewport[1]//2);pending=[copy.deepcopy(target) for _ in range(4)]
                else:
                    planned=planner.plan(private)['action'];p=planned.get('params',{})
                    if planned['tool']=='press_key' and p['key']=='1':target=arrow_macro();kind='select_arrow_complete_macro'
                    elif planned['tool']=='press_key':target=tool('press_key',**p);kind='send_defended_wave'
                    elif planned['tool']=='click':target=tool('click',**p);kind='verified_placement'
                    else:target=tool('sequence',steps=[{'keys':[],'buttons':[],'duration_ms':200}]);kind='observe_defended_combat'
            else:
                public=pointer_state(agent,obs);objects=public['objects'] if public else []
                safe=[o for o in objects if o['associated']]
                if not injected and scenario!='clean' and started_at is not None and obs.elapsed_s-started_at>=(14 if scenario=='late_failure' else 3):
                    injected=True;bad=True;kind='injected_stale_pointer';point=last_point or [viewport[0]//2,viewport[1]//2]
                    target=tool('sequence',steps=[{'x':point[0],'y':point[1],'keys':[],'buttons':['left'],'duration_ms':50},{'keys':[],'buttons':[],'duration_ms':50}])
                elif not safe:
                    target=tool('sequence',steps=[{'keys':[],'buttons':[],'duration_ms':50}]);tracking=True;kind='tracking_failure_observe_reacquire'
                else:
                    obj=max(safe,key=lambda o:(o['box'][2]-o['box'][0])*(o['box'][3]-o['box'][1]));b=obj['box'];point=[round((b[0]+b[2])/2),round((b[1]+b[3])/2)]
                    target=tool('click',x=point[0],y=point[1]);kind='tracked_target_proposal';last_point=point;tracking=bool(public['uncertain_count'])
            backend.prepare(step,kind,target,query=query,injected=bad,read_tracking=tracking)
            native_picture=g._browser.label_for_image(obs.image,obs.frame) if not planner else None
            public_observation=public_obs(folder,obs)
            history=[(t,raw) for t,raw in [*(getattr(obs,'history',[]) or []),*(getattr(obs,'frames',[]) or [])] if .04<=obs.elapsed_s-t<=.3]
            previous=None
            if history:
                t,raw=min(history,key=lambda item:abs(obs.elapsed_s-item[0]-.1))
                previous={'image':image_file(folder,raw),'elapsed_s':t,'frame':round(t*20)}
            first=len(backend.records);action=agent.step(obs,g.tools());reward_boundary(g,obs);before=copy.deepcopy(g.reading)
            if g.is_terminal() or before['state']=='terminal':complete=True;break
            if agent.last_trace.get('status')!='complete':
                dump(folder/'rejected-runtime.json',{'step':step,'kind':kind,'trace':agent.last_trace,'recent_targets':[r['target'] for r in backend.records[-6:]]})
                raise ValueError('teacher runtime fallback cannot become a positive label')
            execution=g.handle_tool(action.tool,action.params);post=fresh_after_effect(g,execution);g.get_score();after=copy.deepcopy(g.reading)
            event={'step':step,'kind':kind,'injected_failure':bad,'action':{'tool':action.tool,'params':copy.deepcopy(action.params)},
                'action_meta':copy.deepcopy(action.meta),'observation':public_observation,'previous_public_observation':previous,
                'training_only_native_picture':native_picture,
                'before':before,'after':after,'execution':execution,'trace':copy.deepcopy(agent.last_trace),
                'public_pointer':pointer_state(agent,obs),'elapsed_s':post.elapsed_s,'observation_elapsed_s':obs.elapsed_s}
            events.append(event)
            current=backend.records[first:]
            for row in current:
                row.update(failure_context_kind=scenario,failure_prefix_observed=injected,
                    execution_proof={'physical_tool':action.tool,'physical_params':copy.deepcopy(action.params),'native_before':before,'native_after':after},
                    sft_weight=.25 if kind=='observe_defended_combat' else 1.,realtime_unpaused=True)
            if action.meta.get('source')=='planning_yield':deferred=list(current)
            elif deferred:
                for row in deferred:row['deferred_execution_proof']={'physical_tool':action.tool,'physical_params':action.params,'native_before':before,'native_after':after,'executed_step':step,'public_frame':obs.frame}
                deferred=[]
            obs=post
            if step%25==0:print('REALTIME_REPAIR_PROGRESS',game,seed,step,round(obs.elapsed_s,1),after['details'],flush=True)
        g.get_score();final=copy.deepcopy(g.reading);final_elapsed=g._browser.episode_frame/20
    except EpisodeEnded:
        complete=True;final=copy.deepcopy(g.reading);final_elapsed=g._browser.episode_frame/20
    finally:
        if obs is not None:(folder/'final.jpg').write_bytes(obs.image)
        if not planner:
            dump(folder/'target-native.json',{'training_only':True,'vstart':g._browser._vstart,
                'frames':g._browser.native_frames,'dispatches':g._browser.native_dispatches,
                'never_in_student_observations':True})
        g.stop()
    final=final or initial or {};duration=(final_elapsed-started_at) if started_at is not None else 0
    accepted=complete and success(game,final) and (planner is not None or (final['state']=='terminal' and duration>=28.5))
    rows=[]
    if accepted:
        valid_steps={e['step']:e for e in events}
        for row in backend.records:
            if row['collector_injected_failure'] or row['source_step'] not in valid_steps:continue
            e=valid_steps[row['source_step']]
            if row['kind']=='observe_defended_combat' and e['after']['details'].get('kill_points',0)<=e['before']['details'].get('kill_points',0):continue
            if row['kind']=='tracked_target_proposal' and row['target'].get('name')=='click':
                proof=row.get('deferred_execution_proof')
                if not proof or proof['physical_tool']!='click' or proof['native_after']['details']['hits']<=proof['native_before']['details']['hits']:continue
            row.update(native_event_verified=True,ppo_eligible=False,source_kind='unpaused-executed-repair',
                supervision={'future_results_in_prompt':False,'teacher_private_state_in_prompt':False,'individual_call_causal_credit_claimed':False},
                verification={'final':final,'whole_episode_accepted':True,'full_target_round':not bool(planner),'round_duration_s':duration})
            rows.append(row)
    spec={'game':game,'seed':seed,'split':split,'viewport':viewport,'scenario':scenario,'accepted':accepted,'rows':len(rows),
        'initial':initial,'final':final,'realtime_unpaused':True,'round_duration_s':duration,'teacher_response_delay_s':delay,
        'teacher_state_in_student_messages':False,'full_target_round':not bool(planner)}
    (folder/'rows.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    dump(folder/'audit.json',{'summary':spec,'events':events});print('REALTIME_REPAIR_EPISODE',json.dumps(spec),flush=True)
    return spec


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=OUT);p.add_argument('--smoke',action='store_true');p.add_argument('--game');a=p.parse_args()
    out=a.out.resolve()
    if not out.is_relative_to(ROOT/'.tools'):raise ValueError('project .tools required')
    out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir(exist_ok=True)
    lock={'collector_sha256':sha(Path(__file__)),'teacher_sha256':sha(ROOT/'kaggle/realtime_repair_teacher.py'),
        'harness_sha256':sha(ROOT/'kaggle/realtime_repair_harness.py'),
        'native_labels_sha256':sha(ROOT/'kaggle/target_native_labels.py'),'smoke':a.smoke}
    if (out/'collection-lock.json').exists() and load(out/'collection-lock.json')!=lock:raise ValueError('fresh collection output required for source changes')
    dump(out/'collection-lock.json',lock)
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    from offline_ocr import OCRProcess
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr:
        for gi,game in enumerate(['general_tower_v2','general_target_v1']):
            if a.game and game!=a.game:continue
            for split,count in [('train',1 if a.smoke else (8 if gi==0 else 12)),('validation',0 if a.smoke else 4)]:
                scenarios=['clean','held_escape','cancel_selection','no_gold_loop'] if gi==0 else ['clean','tracking_failure','stale_pointer','late_failure']
                for i in range(count):
                    seed=3211000+gi*1000+(100000 if split=='validation' else 0)+i
                    viewport=([800,900] if i%2==0 else [960,720]) if split=='train' else ([880,920] if i%2==0 else [900,800])
                    if gi:viewport=[800,900]
                    if not (out/'episodes'/f'{game}-{seed}'/'audit.json').exists():collect(game,seed,split,viewport,scenarios[i%4],out,ocr,1.)
                    spec=export(out);print('REALTIME_REPAIR_COUNTS',spec['rows'],spec['validation_rows'],flush=True)


def load(path):return json.loads(path.read_text())
if __name__=='__main__':main()
