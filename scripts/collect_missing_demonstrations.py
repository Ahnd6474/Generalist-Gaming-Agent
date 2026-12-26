"""Collect the10 missing games using visible-state experts and strict native gates."""
from __future__ import annotations
import argparse,copy,hashlib,json,os,sys
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT),str(ROOT/'.tools/official-relay-check/site')]
from collect_diverse_demonstrations import dump,export,digest


def accepted(gid,reading):
    if not reading.get('metric_valid'):return False
    value=reading['value'];d=reading.get('details',{})
    if 'sliding' in gid:return d.get('solved') is True and value==1
    if 'connect' in gid:return d.get('won') is True and value==1
    if 'snake' in gid:return value>=4
    if 'flappy' in gid:return value>=5
    if 'tetris' in gid:return value>=2
    if 'lunar' in gid:return value>=1
    if 'piano' in gid:return value>=10
    if 'whack' in gid:return value>=8 and d.get('misses',0)==0
    if 'catch' in gid:return value>=80 and d.get('lives',0)>=2
    return False


def collect(gid,seed,split,store,out,ocr,max_steps):
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.env import BrowserEnv
    from training.registry import get_game
    from agent_runtime import make_agent
    from missing_teachers import MissingTeacher
    from diversity_teacher import UncertainPixels,WaitForPixels
    from rendered_teacher import capture
    from gga.protocol import Action
    from correction_data import context_key
    from model_harness import public_request
    from skill_runtime import VERSION
    teacher=MissingTeacher(gid,seed,ocr,max_inputs=500)
    agent=make_agent(teacher,interaction=True,ocr=ocr)
    steps=[];reason=None;waits=0
    with BrowserEnv(get_game(gid,store),seed=seed,max_seconds=300 if 'bowling' in gid else 100,step_frames=1) as env:
        result=env.reset();initial=copy.deepcopy(result.info['reading'])
        for index in range(max_steps):
            teacher.step=index;teacher.view=capture(env)
            try:
                action=agent.step(result.observation,env.tools());trace=copy.deepcopy(agent.last_trace);waits=0
            except WaitForPixels as error:
                waits+=1
                if waits>120:reason='bounded public wait: '+str(error);break
                action=Action('skip',{},{});trace={'status':'collector_wait','events':[],'reason':str(error)}
            except UncertainPixels as error:reason=str(error);break
            before=result.info['reading'];result=env.step(action)
            steps.append({'step':index,'action':asdict(action),'trace':trace,'execution':result.observation.last_action,
                          'before':before,'after':result.info['reading']})
            if action.tool=='click':
                # A DOM click handler runs on button-up; do not replace the
                # program at another target while that button is still held.
                for released in range(3):
                    if not result.observation.held.get('buttons') or result.terminated or result.truncated:break
                    before_release=result.info['reading'];result=env.step(Action('skip',{},{}))
                    steps.append({'step':index,'action':{'tool':'skip','params':{},'meta':{}},
                        'trace':{'status':'collector_release_wait','events':[]},'execution':result.observation.last_action,
                        'before':before_release,'after':result.info['reading']})
            if index%60==0:print('MISSING_PROGRESS',json.dumps({'game':gid,'seed':seed,'step':index,'reading':result.info['reading'],'inputs':teacher.inputs}),flush=True)
            if accepted(gid,result.info['reading']) and (not hasattr(teacher,'success_ready') or teacher.success_ready()):reason='native_success_gate';break
            if result.terminated or result.truncated:reason='episode_boundary';break
        final=copy.deepcopy(result.info['reading'])
        final_path=out/'audit-images'/f'{gid}-{seed}.jpg';final_path.parent.mkdir(exist_ok=True);final_path.write_bytes(result.observation.image)
    passed=(accepted(gid,final) and (not hasattr(teacher,'success_ready') or teacher.success_ready())
            and not any(s['execution'].get('ok') is not True for s in steps))
    events={e.get('sample_id'):(s,e) for s in steps for e in s['trace'].get('events',[])};rows=[]
    for rec in teacher.records:
        pair=events.get(rec['sample_id'])
        if not passed or not pair:continue
        step,event=pair
        if step['trace'].get('status')!='complete' or event.get('operation')=='invalid' or event.get('tool_result',{}).get('status')=='tool_error':continue
        req=public_request(rec['request'],out)
        rows.append({'id':context_key(rec['request']),'game':gid,'seed':seed,'role':req['metadata']['agent_role'],
            'kind':rec['kind'],'split':split,'messages':req['messages'],'target':rec['target'],'response_schema':req['response_schema'],
            'request_metadata':req['metadata'],'interaction_harness':VERSION,'native_event_verified':True,'sft_weight':1.,
            'source_episode':f'{gid}-{seed}','source_step':rec['step'],'ppo_eligible':False,
            'supervision':{'kind':'rendered-state-expert-demonstration','tool_call_verified':True,'source_native_event_verified':True,
              'scope':'actual success gate; teacher uses rendered pixels/text/geometry, not native variables; individual call causality not established'},
            'verification':{'initial':initial,'final':final},'public_evidence':rec['public_evidence']})
    summary={'game':gid,'seed':seed,'split':split,'accepted':bool(passed and rows),'rows':len(rows),'steps':len(steps),
        'initial':initial,'final':final,'ended_reason':reason,'runtime_fallbacks':sum(s['trace'].get('status')=='fallback' for s in steps),
        'fixed_step':True,'neural_policy_evaluated':False,'teacher_uses_visible_dom_geometry':True,
        'teacher_success_ready':teacher.success_ready() if hasattr(teacher,'success_ready') else None,
        'teacher_inputs':teacher.inputs}
    return {'summary':summary,'rows':rows,'audit_steps':steps,
            'teacher_decisions':[{k:v for k,v in r.items() if k!='request'} for r in teacher.records]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'.tools/missing-demonstrations-v1')
    p.add_argument('--store',type=Path,default=ROOT/'external_games/diversity-v1/games');p.add_argument('--games',nargs='+')
    p.add_argument('--train-seeds',type=int,default=2);p.add_argument('--validation-seeds',type=int,default=1)
    p.add_argument('--seed-base',type=int,default=2170000);p.add_argument('--max-steps',type=int,default=1800)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);(a.out/'images').mkdir(exist_ok=True)
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(Path(os.environ['LOCALAPPDATA'])/'ms-playwright'))
    tax=json.loads((ROOT/'config/game_taxonomy.json').read_text(encoding='utf-8'));games=a.games or list(tax['success_collection_targets'])
    if set(games)-tax['success_collection_targets'].keys():raise ValueError('unknown missing game')
    files=['scripts/collect_missing_demonstrations.py','scripts/collect_diverse_demonstrations.py','kaggle/missing_teachers.py','kaggle/rendered_teacher.py','config/game_taxonomy.json','kaggle/agent_runtime.py','kaggle/skill_runtime.py','submission/public_tools.py','kaggle/decision_guard.py','kaggle/ui_grounding.py']
    lock={'games':games,'seed_base':a.seed_base,'train_seeds':a.train_seeds,'validation_seeds':a.validation_seeds,'max_steps':a.max_steps,
          'source_sha256':{n:digest(ROOT/n) for n in files},'games_sha256':{g:digest(a.store/g/'game.json') for g in games}}
    path=a.out/'collection-lock.json'
    if path.exists() and json.loads(path.read_text())!=lock:raise ValueError('identity changed; choose a new output')
    dump(path,lock)
    for n in files:
        dst=a.out/'provenance'/n;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/n).read_bytes())
    from offline_ocr import OCRProcess
    episodes=[]
    from unittest.mock import patch
    # Teacher coordinates are measured on the current rendered frame. Avoid the
    # model-only rectangle proposal pass and its heuristic coordinate snapping.
    # Mark proposals as uncomputed rather than pretending a detector found none.
    def no_proposals(raw,frame):return {'frame':frame,'rectangles':[],'status':'not_computed_for_rendered_expert'}
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as ocr, patch('ui_grounding.public_ui',no_proposals),patch('ui_grounding.refine_click',lambda action,obs:action):
        for gid in games:
            offset=int(hashlib.sha256(gid.encode()).hexdigest()[:6],16)%1000*100
            for split,count,delta in [('train',a.train_seeds,0),('validation',a.validation_seeds,1000000)]:
                for j in range(count):
                    seed=a.seed_base+offset+delta+j;path=a.out/'episodes'/f'{gid}-{seed}.json'
                    if path.exists():episode=json.loads(path.read_text(encoding='utf-8'))
                    else:
                        try:episode=collect(gid,seed,split,a.store,a.out,ocr,a.max_steps)
                        except Exception as error:episode={'summary':{'game':gid,'seed':seed,'split':split,'accepted':False,'rows':0,'error':repr(error)},'rows':[],'audit_steps':[]}
                        dump(path,episode)
                    episodes.append(episode);proof=export(episodes,a.out)
                    proof.update(teacher='rendered public-pixel/text/geometry experts',limitations='successful finite games or declared bounded positive segments; fixed-step; not learned policy scores',target_games=games)
                    dump(a.out/'manifest.json',proof);print('MISSING_EPISODE',json.dumps(episode['summary']),flush=True)


if __name__=='__main__':main()
