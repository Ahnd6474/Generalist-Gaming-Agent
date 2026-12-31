"""Quality/game/phase sampling and locally verified main execution chains."""
from collections import Counter,defaultdict
import copy
import json
from pathlib import Path
import random

FOCAL=['general_tower_v2','general_memory_v1','general_target_v1','asteroid_capitalist']
DIRECT={'click','press_key','move','drag','hold_keys','hold_pointer','sequence','input_program','key_down','key_up'}


def canonical_action(value):
    v=copy.deepcopy(value);v.pop('memory',None)
    if v.get('op')=='act':v={'op':'tool','name':v['tool'],'args':v.get('params',{})}
    if v.get('args',{}).get('button')=='left':v['args'].pop('button')
    return json.dumps(v,sort_keys=True,separators=(',',':'))


def phase(row):
    k=row.get('kind','')
    if any(s in k for s in ['startup','start_','choose_difficulty','visible_ui']):return 'startup'
    if row['target'].get('op') in ['call','return']:return 'delegation'
    return 'progress'


def pools(cfg):
    from repair_learning_data import unsafe_target
    from ppo_preflight import request_from_row
    from agent_runtime import payloads
    from novel_skill_cycle import materialize
    from human_repair_data import load,request
    _,_,held,_=materialize(cfg);protected={r['id'] for r in held}
    root=Path(cfg['retention_data']);raw=[json.loads(l) for l in (root/'train.jsonl').read_text().splitlines()]
    retain=defaultdict(list);progress=defaultdict(list);reject=Counter()
    rng=random.Random(cfg['sampling_seed']);rng.shuffle(raw)
    for r in raw:
        if r['id'] in protected or r['game'] not in cfg['train_games'] or not r.get('native_event_verified') or unsafe_target(r['target']):continue
        if 'cancel' in r.get('kind','') or '"Escape"' in json.dumps(r['target']):continue
        req=request_from_row(r,root);state,_,_=payloads(req['messages'])
        if r['game']=='general_memory_v1':
            reject['legacy_card_memory']+=1;continue
        returned=state.get('returned_results',[])
        latest=returned[-1].get('result',{}).get('action') if returned else None
        if r['role']=='main' and r['target'].get('name') in DIRECT and latest and canonical_action(latest)!=canonical_action(r['target']):
            reject['main_action_disagrees_with_latest_return']+=1;continue
        item={'id':r['id'],'game':r['game'],'role':r['role'],'kind':r.get('kind',''),
            'target':copy.deepcopy(r['target']),'request':req,'origin':'native-retention','source_weight':1.,'ppo_eligible':False,'phase':phase(r)}
        if (r.get('source') or {}).get('decision')==0 and r['target'].get('name')=='press_key' and r['target'].get('args',{}).get('key')=='Enter':
            item['phase']='startup'
        if len(retain[r['game']])<12:retain[r['game']].append(item)
        verification=r.get('verification') or {};final=verification.get('final',{});initial=verification.get('initial',{})
        achieved=(final.get('metric_valid') and isinstance(final.get('value'),(int,float)) and final['value']>max(0,initial.get('value') or 0))
        declared=verification.get('native_event_verified') and 'complete episode' in verification.get('scope','')
        if r['role']=='main' and r['target'].get('name') in DIRECT and item['phase']=='progress' and (achieved or declared):
            if returned:
                if latest:item['kind']='verified-main-after-return'
            item['origin']='verified-episode-progress';item['proof']={'episode_goal_verified':True,'individual_action_causality_claimed':False}
            if len(progress[r['game']])<32:progress[r['game']].append(item)
    human_root=Path(cfg['human_data']);data,_=load(human_root)
    for row in data['train']:
        if row['game'] not in FOCAL[:2] or row['origin']!='human-observed-outcome':continue
        r=copy.deepcopy(row)
        if r['game']=='general_tower_v2' and not r['proof'].get('tower_chain_evidence'):continue
        geom=r['proof']['joint_image_and_coordinate_transform'];scale=geom['scale'];dx,dy=geom['padding']
        for text in (r['state'].get('past_public_observation') or {}).get('texts',[]):
            if len(text.get('box',[]))==4:
                x1,y1,x2,y2=text['box'];text['box']=[x1*scale+dx,y1*scale+dy,x2*scale+dx,y2*scale+dy]
        is_start=bool(r['proof'].get('manual_ui_review'))
        item={**r,'request':request(r,human_root),'origin':'verified-human-progress','phase':'startup' if is_start else 'progress','panel':'human-train'}
        (retain if is_start else progress)[r['game']].append(item)
        if r['game']=='general_memory_v1' and len(retain[r['game']])<12:retain[r['game']].append(item)
    if cfg.get('model_progress'):
        from novel_skill_data import sha
        modelroot=Path(cfg['model_progress']).resolve();spec=json.loads((modelroot/'manifest.json').read_text())
        for name,digest in spec['files_sha256'].items():
            p=(modelroot/name).resolve()
            if not p.is_relative_to(modelroot) or sha(p)!=digest:raise ValueError('model progress data changed')
        for r in json.loads((modelroot/'rows.json').read_text()):
            progress[r['game']].append({**r,'request':request_from_row(r,modelroot)})
    p=[r for rows in progress.values() for r in rows];r=[r for rows in retain.values() for r in rows]
    if len({x['game'] for x in r})<35 or not all(any(x['game']==g and x['role']=='main' for x in p) for g in FOCAL[:2]):raise ValueError('balanced progress/main coverage missing')
    return p,r,held,{'progress_by_game':dict(Counter(x['game'] for x in p)),'retention_by_game':dict(Counter(x['game'] for x in r)),
        'progress_roles':dict(Counter(x['role'] for x in p)),'rejections':dict(reject),'startup_only_not_progress':True}


def objective(reading,game):
    if not reading.get('metric_valid'):return 0.
    key={'general_tower_v2':'kill_points','general_memory_v1':'pairs','general_target_v1':'hits'}.get(game)
    value=reading.get('details',{}).get(key) if key else reading.get('value')
    if not isinstance(value,(int,float)):raise ValueError('missing native task objective')
    return float(value)


def progress_rows(records,actions,game,seed,evidence,initial_reading):
    """Only a local task gain and its observed call→return→main-input window.

    Episode success alone never labels every idle/failed call as correct.
    """
    if game=='general_tower_v2':
        from tower_wave_data import wave_sft_rows
        return wave_sft_rows(records,actions,game,seed,evidence,initial_reading)
    from correction_data import correction_row
    from repair_learning_data import unsafe_target
    if not actions:return []
    values=[objective(initial_reading,game),*[objective(a['reading'],game) for a in actions]]
    positive=[]
    for i,a in enumerate(actions):
        # Reject gains erased by a later reset in this observed suffix.
        if values[i+1]>values[i] and min(values[i+1:])>=values[i+1]:positive.append(i)
    selected={};by_sample={r['sample_id']:r for r in records}
    for i in positive:
        # A preceding failed physical action is not made correct by a later
        # hit. Calls inside THIS successful input decision retain their chain.
        window=[actions[i]]
        if any(objective(a['reading'],game)<values[max(0,i-2)] for a in window):continue
        if not any(a.get('action',{}).get('tool') in DIRECT and a.get('last_action',{}).get('ok') and a.get('trace',{}).get('status')=='complete' for a in window):continue
        ids=[e.get('sample_id') for a in window for e in a.get('trace',{}).get('events',[])]
        covered=[by_sample[s] for s in ids if s in by_sample]
        executed_main=any(r['request']['metadata']['agent_role']=='main' and r['target'].get('name') in DIRECT|{'run_skill'} for r in covered)
        if not executed_main:continue
        for row in covered:
            if unsafe_target(row['target']):continue
            item=correction_row(row['request'],row['target'],game,seed,kind='local-progress-main-chain',
                evidence={**evidence,'native_before':values[i],'native_after':values[i+1],
                    'window_steps':[a['step'] for a in window],'individual_call_causality_claimed':False})
            item.update(source_weight=1.,origin='verified-model-progress',kind='local-progress-main-chain',phase='progress')
            selected[item['id']]=item
    return list(selected.values())


def return_chain_rows(records,actions,game,seed,evidence):
    """Paired winner: preserve a real call/return/main-input bridge, not a plan alone."""
    from agent_runtime import payloads
    from correction_data import correction_row
    from repair_learning_data import unsafe_target
    by_id={r['sample_id']:r for r in records}
    for action in actions:
        if not action.get('last_action',{}).get('ok') or action.get('trace',{}).get('status')!='complete':continue
        chain=[by_id[e['sample_id']] for e in action['trace'].get('events',[]) if e.get('sample_id') in by_id]
        for main in chain:
            if main['request']['metadata']['agent_role']!='main' or main['target'].get('name') not in DIRECT:continue
            state,_,_=payloads(main['request']['messages']);returned=state.get('returned_results',[])
            recommendation=(returned[-1].get('result',{}).get('action') if returned else None)
            if not recommendation or canonical_action(recommendation)!=canonical_action(main['target']):continue
            if not any(r['target'].get('op')=='return' for r in chain):continue
            rows=[]
            for r in chain:
                if unsafe_target(r['target']):continue
                row=correction_row(r['request'],r['target'],game,seed,kind='paired-main-return-chain',
                    evidence={**evidence,'main_input_executed':True,'matches_observed_child_return':True,
                        'individual_child_causality_claimed':False})
                row.update(source_weight=1.,origin='paired-model-main-chain',kind='paired-main-return-chain',phase='progress');rows.append(row)
            return rows
    return []


class BalancedSampler:
    def __init__(self,corrections,progress,retention,seed):
        from tower_wave_data import eligible
        self.quarantined_tower_rows=[r for pool in [corrections,progress,retention] for r in pool if not eligible(r)]
        corrections,progress,retention=([r for r in pool if eligible(r)] for pool in [corrections,progress,retention])
        if not corrections or not progress or not retention:raise ValueError('three nonempty curriculum pools required')
        self.pools=[corrections,progress,retention];self.seed=seed;self.uses=Counter();self.game_cursor=Counter()
    def draw(self,step):
        rng=random.Random(self.seed+step);out=[]
        for pi,count in enumerate([4,4,2]):
            for slot in range(count):
                groups=defaultdict(list)
                for r in self.pools[pi]:
                    if r.get('phase')=='startup' and self.uses[r['id']]>=2:continue
                    groups[r['game']].append(r)
                games=sorted(groups)
                if not games:raise ValueError('curriculum pool exhausted')
                focus=[g for g in games if g in FOCAL]
                broad=[g for g in games if g not in FOCAL]
                choices=(focus if slot<2 else broad) if pi==1 and focus and broad else games
                cursor=(pi,'focus' if pi==1 and focus and broad and slot<2 else 'broad')
                game=choices[self.game_cursor[cursor]%len(choices)];self.game_cursor[cursor]+=1
                pool=groups[game];least=min(self.uses[r['id']] for r in pool)
                row=rng.choice([r for r in pool if self.uses[r['id']]==least]);self.uses[row['id']]+=1;out.append(row)
        return out
