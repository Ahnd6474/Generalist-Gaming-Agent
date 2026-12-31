"""Mine verified public-outcome human units; derived recall labels are separate."""
import argparse
from collections import Counter,defaultdict
import copy
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
from PIL import Image

from human_play.paths import ROOT,HOME,RUNTIME,configure_runtime
configure_runtime()
from game_unit_data import load_game_units

FOCAL={'general_tower_v2','general_target_v1','general_memory_v1'}
SIZE=(800,900)


def tower_chain_rows(data):
    """Mine original UI gestures and conservative kill-score witnesses.

    In the pinned game score only increases on an enemy kill or by 50*wave.
    A positive delta not divisible by50 therefore contains kill points. This
    labels an observed trajectory, never a particular tower's causal credit.
    """
    from human_play.tower_bursts import Recording,make_row,screen_counters
    asset=RUNTIME/'data/games/general_tower_v2/assets/71-tower-defense/index.html'
    if re.findall(r'G\.score\s*\+=\s*([^;]+);',asset.read_text(encoding='utf-8'))!=['e.score','50 * G.wave']:
        raise ValueError('Tower public-score inference requires the pinned two score increments')
    segments=[json.loads(s) for s in (HOME/'sft/tower-bursts-v7/segments.jsonl').read_text().splitlines()]
    manual=json.loads((HOME/'annotations/tower_start_review.json').read_text())['reviews']
    reports=[]
    for split,rows in data.items():
        rec_ids={r['source_recording'] for r in rows if r['game']=='general_tower_v2'}
        for rec_id in sorted(rec_ids):
            rec=Recording(HOME/'recordings'/rec_id,ROOT/'.tools/tower-burst-evidence-cache-v1')
            reads=[]
            for o in rec.ocr:
                v=screen_counters(o['texts']);v.update(frame=o['frame_seq'],time_s=o['active_s'])
                if isinstance(v.get('score'),(int,float)) and isinstance(v.get('wave'),(int,float)):reads.append(v)
            witnesses=[]
            for a,b,c in zip(reads,reads[1:],reads[2:]):
                delta=b['score']-a['score']
                ep=rec.episode(rec.frame_by_id[a['frame']]);ep2=rec.episode(rec.frame_by_id[c['frame']])
                if not (ep and ep2 and ep['id']==ep2['id'] and 0<delta<1000 and delta%50!=0
                        and a['wave']<=b['wave']<=c['wave'] and b['score']<=c['score'] and c['time_s']-a['time_s']<=20):continue
                between=[g for g in rec.units if a['time_s']<=g['start_s']<=c['time_s']]
                if any(re.search(r'Restart',rec.ui(g),re.I) for g in between):continue
                witnesses.append({'before':a,'after':b,'corroboration':c,'minimum_kill_points':delta%50,'episode':ep['id'],
                    'scoring_asset_sha256':digest(asset),
                    'basis':'pinned game: enemy kill points or multiples-of-50 wave-clear bonus only',
                    'native_event_verified':False,'individual_tower_causality_claimed':False})
            placed=[s for s in segments if s['source_recording']==rec_id and s['evidence']['persistent_new_blue_ring_towers']]
            def later(t):
                f=rec.before(t);ep=rec.episode(f) if f else None
                for w in witnesses:
                    if not (ep and w['episode']==ep['id'] and t<=w['before']['time_s'] and w['after']['time_s']<=t+60):continue
                    if any(t<g['start_s']<w['after']['time_s'] and re.search(r'Restart|Start Game',rec.ui(g),re.I) for g in rec.units):continue
                    return w
                return None
            existing={r['source_events'][0] for r in rows if r['source_recording']==rec_id and r['source_events']}
            tagged=0;extra=[]
            for r in rows:
                if r['source_recording']!=rec_id:continue
                w=later(r['supervision']['observed_end_s'])
                if w:r['supervision']['tower_chain_evidence']=w;tagged+=1
            reviewed={m['first_event_id']:m for m in manual if m['recording']==rec_id}
            starts=[g for g in rec.units if g['closed'] and (re.search(r'Start Game',rec.ui(g),re.I) or g['events'][0]['event_id'] in reviewed)]
            first_placement=min((s['start_s'] for s in placed),default=-1)
            last_start=next(iter(sorted([g for g in starts if g['end_s']<first_placement],key=lambda g:g['start_s'],reverse=True)),None)
            for g in rec.units:
                if not g['closed'] or g['events'][0]['event_id'] in existing:continue
                ui=rec.ui(g);w=later(g['end_s'])
                if not w:continue
                before=rec.before(g['start_s'])
                if not before:continue
                ep=rec.episode(before)
                if not ep:continue
                candidate_placements=[s for s in placed if g['end_s']<=s['start_s']<=g['end_s']+15]
                selection=bool(re.search(r'\b(Archer|Mortar|Frost)\b',ui,re.I)) and any(
                    not any(g['end_s']<other['start_s']<s['start_s'] and
                            (re.search(r'\b(Archer|Mortar|Frost|Cancel)\b',rec.ui(other),re.I)
                             or other['events'][0].get('key')=='Escape' or other['events'][0].get('button')==2)
                            for other in rec.units) for s in candidate_placements)
                wave=bool(re.search(r'Send Wave',ui,re.I)) and any(s['end_s']<g['start_s'] for s in placed)
                start=g is last_start
                if not (selection or wave or start):continue
                kind='observed Start Game preceding placed towers and later kill-score evidence' if start else 'observed selection preceding placement and later kill-score evidence' if selection else 'observed wave input followed by kill-score evidence'
                try:r=make_row(rec,g,split,rec_id+':chain:'+str(g['events'][0]['event_id']),kind,
                              lambda rec,f:{'type':'image','path':str((rec.folder/f['image']).resolve())})
                except ValueError:continue
                if g['events'][0]['event_id'] in reviewed:
                    from human_input_program import project_pointer
                    m=reviewed[g['events'][0]['event_id']]
                    if before['seq']!=m['before_frame']:raise ValueError('manual UI review refers to different input frame')
                    p=project_pointer(g['events'][0]['pointer'],g['events'][0]['viewport'],before['image_size']);x1,y1,x2,y2=m['button_box_recorded_pixels']
                    if not (x1<=p['x']<=x2 and y1<=p['y']<=y2):raise ValueError('recorded Start click outside reviewed public button')
                    r['supervision']['manual_ui_review']={**m,'before_sha256':digest(rec.folder/before['image']),
                        'after_sha256':digest(rec.folder/rec.frame_by_id[m['after_frame']]['image'])}
                r['supervision']['tower_chain_evidence']=w;extra.append(r);existing.add(g['events'][0]['event_id'])
            rows.extend(extra)
            reports.append({'recording':rec_id,'split':split,'public_kill_witnesses':len(witnesses),'existing_units_with_later_kill_evidence':tagged,
                            'additional_verified_UI_units':len(extra),'additional_kinds':dict(Counter(r['supervision']['selection'] for r in extra))})
    return reports


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(size):
    scale=min(SIZE[0]/size[0],SIZE[1]/size[1]);w,h=[round(v*scale) for v in size]
    return scale,(SIZE[0]-w)//2,(SIZE[1]-h)//2,(w,h)


def transform(value,size):
    scale,dx,dy,_=geometry(size)
    if isinstance(value,list):return [transform(v,size) for v in value]
    if not isinstance(value,dict):return value
    result={k:transform(v,size) for k,v in value.items()}
    for x,y in [('x','y'),('x2','y2'),('cx','cy')]:
        if x in result and y in result:
            result[x]=min(SIZE[0]-1,max(0,round(result[x]*scale+dx)))
            result[y]=min(SIZE[1]-1,max(0,round(result[y]*scale+dy)))
    if isinstance(result.get('pointer'),list) and len(result['pointer'])==2:
        x,y=result['pointer'];result['pointer']=[round(x*scale+dx),round(y*scale+dy)]
    return result


def public_state(row):
    return json.loads(next(p['text'] for p in row['messages'][0]['content'] if p.get('type')=='text'))


def build(out,source=HOME/'sft/game-outcomes-v4/actor'):
    out=out.resolve()
    if not out.is_relative_to(HOME/'sft') or out.exists():raise ValueError('fresh human_play/sft output required')
    rows,manifest=load_game_units(source,allow_human_observed_inputs=True)
    tower_report=tower_chain_rows(rows)
    out.mkdir(parents=True);images=out/'images';images.mkdir();cache={};frames={};result={'train':[],'validation':[]};review=[]
    units=[json.loads(s) for s in (source.parent/'units.jsonl').read_text(encoding='utf-8').splitlines()]
    unit_map={u['id']:u for u in units}
    by_recording=defaultdict(list)
    for u in units:by_recording[u['source_recording']].append(u)
    for us in by_recording.values():us.sort(key=lambda u:u['start_s'])

    def picture(path):
        path=path.resolve()
        if path not in cache:
            with Image.open(path) as im:
                size=im.size;scale,dx,dy,scaled=geometry(size)
                name=hashlib.sha256(path.read_bytes()).hexdigest()+'.jpg';dest=images/name
                previous=HOME/'sft/repair-curriculum-v1/images'/name
                if previous.is_file():shutil.copyfile(previous,dest)
                else:
                    canvas=Image.new('RGB',SIZE,(230,232,236));canvas.paste(im.convert('RGB').resize(scaled,Image.Resampling.LANCZOS),(dx,dy))
                    canvas.save(dest,quality=92)
            cache[path]=('images/'+name,size)
        return cache[path]

    for split in result:
        for row in rows[split]:
            if row['kind']=='tower_observed_idle_prefix':
                review.append({'id':row['id'],'reason':'idle is retained in original record, not a positive actor answer'});continue
            state=public_state(row);pictures=[p for p in row['messages'][0]['content'] if p.get('type')=='image']
            current,size=picture(source/pictures[-1]['path']);state=transform(state,size)
            state['game'].update(width=SIZE[0],height=SIZE[1]);state['frame']=int(row['source_view_seq'])
            # Keep actual prior inputs/held state, never a future result/board identity.
            state.pop('human_observation_context',None)
            transformed=transform(row['target'],size);proof=copy.deepcopy(row['supervision'])
            key=row['source_recording']
            if key not in frames:
                raw=[json.loads(s) for s in (HOME/'recordings'/key/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
                frames[key]={f['seq']:f for f in raw}
            fs=frames[key];current_id=row['source_view_seq'];now=proof['observed_start_s']
            available=[]
            for fid,f in sorted(fs.items()):
                end=f.get('active_elapsed_s',f['elapsed_wall_s'])+max(0,(f['capture_after']['performance_ms']-f['capture_before']['performance_ms'])/1000)
                if fid<current_id and end<=proof['prompt_capture_completed_s'] and end>=proof.get('split_context_lower_s',0):
                    available.append({'frame':fid,'elapsed_s':end})
            available=available[-128:];ids={f['frame'] for f in available};recalled=[]
            if row['game']=='general_memory_v1':
                selected=[i for i in proof.get('past_card_observation_frames',[]) if i in ids][-4:]
                if not selected:
                    # Earlier public image already included by the curated human row.
                    for p in pictures[:-1][-1:]:
                        match=next((f for f in available if Path(fs[f['frame']]['image']).name==Path(p['path']).name),None)
                        if match:selected.append(match['frame'])
                if not selected:
                    review.append({'id':row['id'],'reason':'no retained, split-safe prior public observation for recall lesson'});continue
                for fid in selected:
                    path,_=picture(HOME/'recordings'/key/fs[fid]['image']);f=next(f for f in available if f['frame']==fid)
                    recalled.append({'frame':fid,'elapsed_s':f['elapsed_s'],'path':path})
            subtype=row['supervision'].get('selection',row['supervision'].get('evidence_type',row['kind']))
            unit=unit_map.get(row.get('outcome_evidence_id'))
            if row['game']=='general_target_v1' and unit:
                us=by_recording[key];previous=[u for u in us if u['start_s']<unit['start_s']]
                if previous:
                    prev=previous[-1];b=prev.get('before_numbers',{}).get('misses');a=prev.get('after_numbers',{}).get('misses')
                    if isinstance(a,(int,float)) and isinstance(b,(int,float)) and a>b and unit['start_s']-prev['end_s']<3:
                        subtype='verified_hit_after_observed_miss'
            base={'id':row['id']+':actor','source_id':row['id'],'game':row['game'],'seed':row['seed'],'role':'main',
                  'split':split,'split_group':row['split_group'],'source_recording':key,'source_view_seq':current_id,
                  'current_image':current,'state':state,'archive':available,'recalled':recalled,
                  'target':transformed,'source_weight':row['sft_weight'],'origin':'human-observed-outcome',
                  'kind':subtype,'native_verified':False,'ppo_eligible':False,'human_used_agent_tools':False,
                  'proof':{'capture_completed_s':proof['prompt_capture_completed_s'],'action_start_s':now,
                           'source_outcome_id':row.get('outcome_evidence_id'),'future_results_in_prompt':False,
                           'joint_image_and_coordinate_transform':{'source_size':list(size),'target_size':list(SIZE),'scale':geometry(size)[0],
                                                                  'padding':[geometry(size)[1],geometry(size)[2]]},
                           'terminal_state_persists':proof.get('terminal_state_persists',False)}}
            if proof.get('tower_chain_evidence'):base['proof']['tower_chain_evidence']=proof['tower_chain_evidence']
            if proof.get('manual_ui_review'):base['proof']['manual_ui_review']=proof['manual_ui_review']
            if recalled:
                query=copy.deepcopy(base);query.update(id=row['id']+':recall',recalled=[],origin='derived-public-recall-supervision',
                    kind='choose_previously_observed_frames',target={'op':'tool','name':'recall_observation','args':{'frame_ids':[r['frame'] for r in recalled]}})
                result[split].append(query)
            result[split].append(base)
    # Bound dense recordings; keep complete recall -> actor groups together.
    for split in result:
        if split=='validation':continue
        groups=defaultdict(list)
        for row in result[split]:groups[(row['game'],row['source_id'])].append(row)
        selected=[];rng=random.Random(9721001)
        for game in sorted({g for g,_ in groups}):
            units=[v for (g,_),v in groups.items() if g==game];rng.shuffle(units)
            units.sort(key=lambda u:u[0]['kind']!='verified_hit_after_observed_miss')
            cap=64 if game in FOCAL else 24
            for group in units[:cap]:selected.extend(group)
        result[split]=selected
    if {r['split_group'] for r in result['train']} & {r['split_group'] for r in result['validation']}:raise ValueError('split leakage')
    for split,rs in result.items():
        for r in rs:
            if r['proof']['capture_completed_s']>r['proof']['action_start_s']:raise ValueError('future current screen')
            if any(v['frame']>=r['source_view_seq'] or v['elapsed_s']>r['proof']['capture_completed_s'] for v in r['archive']):raise ValueError('future/purged archive')
        (out/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8')
    (out/'review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'schema':'gga-human-repair-curriculum-v1','source_manifest_sha256':digest(source/'manifest.json'),
            'tower_chain_mining':tower_report,
            'counts':{s:dict(Counter(r['game'] for r in rs)) for s,rs in result.items()},
            'origins':{s:dict(Counter(r['origin'] for r in rs)) for s,rs in result.items()},
            'subtypes':{s:dict(Counter(r['kind'] for r in rs)) for s,rs in result.items()},
            'human_tool_use_claimed':False,'controller_added':False,'public_recall_only':True,
            'files_sha256':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='files_sha256'},ensure_ascii=False))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HOME/'sft/repair-curriculum-v1');a=p.parse_args();build(a.out)
