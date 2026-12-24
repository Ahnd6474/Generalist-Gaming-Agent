"""Real-browser public-tool instruction trajectories plus balanced retention.

The scripted teacher uses public pixels/controls/tool results. Native readings
are verification metadata only, and never enter model messages. Fixed-step
interaction is pretraining evidence, not a realtime game-performance claim.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,random,re,shutil,sys
from collections import Counter,defaultdict,deque
from dataclasses import asdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


def tool(tool_name,**args):return {'op':'tool','name':tool_name,'args':args}


class Teacher:
    def __init__(self):self.queue=deque();self.records=[];self.step=0;self.current_kind=''
    def add(self,kind,*items):
        for item in items:self.queue.append((kind,item))
    def complete(self,request):
        from structured_actions import order_required,validate_target
        from agent_runtime import payloads
        kind,item=self.queue.popleft() if self.queue else ('collection_boundary',tool('release_inputs'))
        state,_,_=payloads(request['messages'])
        target=item(state) if callable(item) else copy.deepcopy(item)
        target=order_required(target,request['response_schema']);validate_target(target,request['response_schema'])
        sid=len(self.records)+1
        self.records.append({'sample_id':sid,'request':copy.deepcopy(request),'target':target,'kind':kind,'step':self.step})
        return {'_sample_id':sid,'choices':[{'message':{'content':json.dumps(target,separators=(',',':'))},'finish_reason':'stop'}],
            'usage':{'completion_tokens':len(json.dumps(target)),'prompt_tokens':0}}


def returned(state,name):
    return next((r.get('result',{}) for r in reversed(state.get('returned_results',[])) if r.get('tool')==name),{})


def choose_track(tracks,info):
    visible=[t for t in tracks if t.get('visible') and t.get('actionable')]
    for kind in ('controlled_paddle','card','target','ball','colored_region'):
        choices=[t for t in visible if t['kind']==kind and t.get('selectable',True)]
        if choices:
            # Geometry is an explicit selection criterion, independent of list order.
            return min(choices,key=lambda t:(math.dist(t['center'],[info['width']/2,info['height']/2]),t['track_id']))
    return None


def continue_action(state):
    from submission.public_tools import documented_key
    available=state['response_contract']['allowed_tools'];info=state['game']
    if 'track_paddle' in available:return tool('track_paddle',duration_ms=500)
    if 'navigate_maze' in available:return tool('navigate_maze',max_cells=2)
    objects=returned(state,'track_objects').get('tracks',[])
    candidate=choose_track(objects,info)
    if candidate and candidate['kind'] in {'card','target'}:
        x,y=map(round,candidate['center']);return tool('click',x=x,y=y)
    controls=info.get('controls','')
    if documented_key('Space',controls) and any(w in controls.lower() for w in ('fire','shoot')):
        return tool('input_program',keys=['Space'],duration_ms=300)
    for key in ('ArrowRight','ArrowDown','ArrowLeft','ArrowUp'):
        if documented_key(key,controls):return tool('press_key',key=key,hold_ms=100)
    if state.get('program_left_s',0)>0:return tool('skip')
    # Explicitly end a bounded demonstration; never label this as task success.
    return tool('release_inputs')


def collect_episode(game_id,seed,out,ocr):
    import training  # noqa: F401 -- Registers the official protocol import path.
    from training.env import BrowserEnv
    from training.registry import get_game
    from agent_runtime import make_agent,start_hint
    from pipeline_common import dump
    from model_harness import public_request
    from skill_runtime import VERSION
    game=get_game(game_id,store=ROOT/'.tools/game-pipeline-v1/runtime/data/games')
    teacher=Teacher();agent=make_agent(teacher,interaction=True,ocr=ocr)
    states=[];native=[];steps=0;accepted=0
    with BrowserEnv(game,max_seconds=40,seed=seed) as env:
        result=env.reset();obs=result.observation
        def drive(limit=80):
            nonlocal result,obs,steps,accepted
            for _ in range(limit):
                box=agent.toolbox
                leased=(box.pending_track is not None or box.tracker is not None or box.pending_maze is not None
                    or box.pending_object is not None or box.wait is not None or agent.motor.remaining>0)
                if not teacher.queue and not agent.pending_pointer and not box.skills.active and not leased:return
                teacher.step=steps;action=agent.step(obs,env.tools());trace=copy.deepcopy(agent.last_trace)
                result=env.step(action);obs=result.observation
                meaningful=action.tool in {'click','move','press_key','scroll'} or (action.tool=='sequence'
                    and any(s.get('keys') or s.get('buttons') for s in action.params.get('steps',[])))
                accepted+=bool(obs.last_action.get('ok') and meaningful)
                states.append({'step':steps,'action':asdict(action),'trace':trace,'execution':obs.last_action})
                native.append({'step':steps,'state':result.info['reading']['state'],'value':result.info['reading'].get('value')})
                steps+=1
                if result.terminated or result.truncated:teacher.queue.clear();return
            raise RuntimeError('demonstration control budget exhausted')
        if result.info['reading']['state']=='menu':
            readings=ocr(obs.image)
            labels=[r['text'] for r in readings if r['score']>=.8 and re.match(r'^(start|play|begin|new game)\b',r['text'],re.I)]
            query=min(labels,key=lambda s:(len(s),s)) if labels else 'Start'
            chosen={}
            def start_input(state):
                ui=returned(state,'find_ui')
                if ui.get('status')=='unique':
                    chosen['text']=ui['target']['text'];x,y=map(round,ui['target']['center'])
                    return tool('click',x=x,y=y)
                hint=start_hint(state['game']['controls']) or {}
                if 'candidate' in hint:return hint['candidate']
                return tool('release_inputs')
            teacher.add('ui_grounding',tool('scene_snapshot',name='before_start',include_texts=True),
                tool('find_ui',query=query),start_input)
            drive()
            if result.info['reading']['state']=='playing' and chosen.get('text'):
                teacher.add('ui_postcondition',tool('verify_transition',snapshot_id='before_start',
                    kind='text_disappeared',query=chosen['text']),continue_action)
                drive()
        if not result.terminated and not result.truncated and result.info['reading']['state']=='playing':
            selected={}
            def probe_input(state):
                target=choose_track(returned(state,'track_objects').get('tracks',[]),state['game'])
                selected['target']=target
                if not target:return continue_action(state)
                kind=target['kind'];x,y=map(round,target['center'])
                if kind=='controlled_paddle':
                    y=min(state['game']['height']-1,y+25);return tool('move',x=x,y=y)
                if kind in {'card','target'} and target.get('object_id'):
                    return tool('object_action',object_id=target['object_id'],mode='click')
                if kind in {'card','target'}:return tool('click',x=x,y=y)
                return continue_action(state)
            teacher.add('tracking_input',tool('scene_snapshot',name='before_probe'),tool('track_objects'),probe_input)
            drive()
            target=selected.get('target')
            if target and not result.terminated and not result.truncated:
                kind='object_state_changed' if target['kind']=='card' else 'object_displaced'
                def verify_current(state):
                    if 'verify_transition' not in state['response_contract']['allowed_tools']:
                        return continue_action(state)
                    return tool('verify_transition',snapshot_id='before_probe',kind=kind,query=target['track_id'])
                teacher.add('tracking_verification',verify_current,tool('track_objects'),continue_action)
                drive()
        if not accepted:return [],{'game':game_id,'seed':seed,'rows':0,'reason':'no accepted input'}
    # Keep exact public prompts and labels only for successfully completed decisions.
    events={e.get('sample_id'):(s,e) for s in states for e in s['trace'].get('events',[]) if e.get('sample_id') is not None}
    rows=[]
    for record in teacher.records:
        if record['kind']=='collection_boundary' or record['target'].get('name')=='release_inputs':continue
        pair=events.get(record['sample_id'])
        if pair is None:continue
        step,event=pair
        if step['trace'].get('status')!='complete' or event.get('tool_result',{}).get('status')=='tool_error':continue
        request=public_request(record['request'],out)
        image_ids=[p['path'] for m in request['messages'] if isinstance(m['content'],list)
            for p in m['content'] if p.get('type')=='image']
        rid=hashlib.sha256(f"{game_id}:{seed}:{record['sample_id']}".encode()).hexdigest()
        rows.append({'id':rid,'game':game_id,'seed':seed,'role':request['metadata']['agent_role'],'kind':record['kind'],
            'split':'train','messages':request['messages'],'target':record['target'],'response_schema':request['response_schema'],
            'request_metadata':request['metadata'],'interaction_harness':VERSION,'native_event_verified':False,
            'sft_weight':2.,'supervision':{'kind':'public_tool_replay','tool_call_verified':True,
                'source_native_event_verified':True,'scope':'acknowledged input plus actual public tool result; no game-win label'},
            'source_episode':f'{game_id}-{seed}','source_step':record['step'],'image_ids':image_ids})
    verified=[e['tool_result'] for s in states for e in s['trace'].get('events',[])
        if e.get('tool_call',{}).get('name')=='verify_transition' and e.get('tool_result',{}).get('status')=='succeeded']
    summary={'game':game_id,'seed':seed,'rows':len(rows),'accepted_inputs':accepted,
        'started':any(r['state']=='playing' for r in native),'verified_public_predicates':len(verified),
        'verified_predicates':verified,'fixed_step':True,'whole_game_success_claimed':False}
    dump(out/f'episodes/{game_id}-{seed}.json',{'summary':summary,'steps':states,'native_verification_not_in_prompt':native})
    return rows,summary


def main():
    from pipeline_common import TRAIN_GAMES,dump,sha
    from offline_ocr import OCRProcess
    from interaction_supervision import prepare_rows
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'.tools/interaction-teachers-v1')
    p.add_argument('--seeds',type=int,default=6);p.add_argument('--games',nargs='+',default=TRAIN_GAMES)
    args=p.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);(out/'images').mkdir(exist_ok=True)
    if set(args.games)-set(TRAIN_GAMES):raise ValueError('heldout/unknown teacher game')
    all_rows=[];summaries=[];cache={}
    with OCRProcess(ROOT/'.tools/perception/venv/Scripts/python.exe',ROOT/'.tools/perception/bundle') as worker:
        def ocr(image):
            key=hashlib.sha256(image).hexdigest()
            if key not in cache:
                cache[key]=worker(image)
                while len(cache)>64:cache.pop(next(iter(cache)))
            return copy.deepcopy(cache[key])
        for gi,game in enumerate(args.games):
            for j in range(args.seeds):
                seed=1941000+gi*100+j
                try:rows,summary=collect_episode(game,seed,out,ocr)
                except Exception as error:
                    rows=[];summary={'game':game,'seed':seed,'rows':0,'error':repr(error)}
                all_rows+=rows;summaries.append(summary)
                dump(out/'collection-progress.json',{'episodes':summaries,'rows':len(all_rows)})
                print('TOOL_TEACHER_EPISODE',json.dumps(summary),flush=True)
    # A bounded, explicit retention subset, covering all15 games and old roles.
    oldroot=ROOT/'.tools/longtrain-data-v2-curated/final-data-v2'
    old=[json.loads(l) for l in (oldroot/'train.jsonl').read_text().splitlines()]
    buckets=defaultdict(list)
    for row in old:
        if row['game'] in args.games:buckets[row['game'],row['role']].append(row)
    retained=[];rng=random.Random(1940001)
    for (game,role),values in sorted(buckets.items()):
        rng.shuffle(values);quota=64 if role=='main' else 12
        retained+=values[:quota]
    rejected=[];retained=prepare_rows(retained,root=oldroot,rejected=rejected)
    for row in retained:
        row['sft_weight']=1.
        for message in row['messages']:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part.get('type')=='image':
                    source=(oldroot/part['path']).resolve();assert source.is_relative_to(oldroot.resolve())
                    name='images/'+sha(source)+'.image';shutil.copyfile(source,out/name);part['path']=name
    if not all_rows:raise ValueError('no new public-tool demonstrations; retention alone is not sufficient')
    all_rows+=retained
    if not all_rows:raise ValueError('no teacher rows')
    (out/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in all_rows),encoding='utf-8')
    proof={'schema':'gga-rendered-sft-v2','rows':len(all_rows),'games':dict(Counter(r['game'] for r in all_rows)),
        'roles':dict(Counter(r['role'] for r in all_rows)),'new_tool_rows':len(all_rows)-len(retained),'retention_rows':len(retained),
        'tools':dict(Counter(r['target'].get('name') for r in all_rows if r['target'].get('op')=='tool')),
        'training_seeds':[1941000+i*100+j for i in range(len(args.games)) for j in range(args.seeds)],
        'evaluation_seeds_excluded':[1955001,1955002],
        'scope':'fixed-step public-tool instruction plus declared-game native-verified retention; not whole-game expert demonstrations',
        'files_sha256':{'train.jsonl':sha(out/'train.jsonl'),**{p.relative_to(out).as_posix():sha(p) for p in (out/'images').iterdir() if p.is_file()}}}
    dump(out/'manifest.json',proof);dump(out/'rejected-retention.json',rejected)
    print('TOOL_TEACHERS_READY',json.dumps({k:v for k,v in proof.items() if k!='files_sha256'}),flush=True)


if __name__=='__main__':main()
