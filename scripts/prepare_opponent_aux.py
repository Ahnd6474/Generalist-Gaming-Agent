"""Mine real opponent paddle trajectories, with past-only model inputs.

Future measured positions are prediction labels, never fabricated key presses.
No reflection or image generation is used. Existing public-pixel tracker only.
"""
from bisect import bisect_left
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from human_play.paths import ROOT,HOME,configure_runtime
configure_runtime()
from human_sft_data import lines,sha,inside
from human_play.mine_learning import dump,write_rows
from submission.grounded_tools import paddle_scene

OUT=ROOT/'.tools/curated-followup-sft-v1'
SOURCE=HOME/'recordings/20261226T043344-03b5357acd'


def measured_target(current,future,dt):
    if not .12<=dt<=.4:raise ValueError('invalid prediction horizon')
    a=current['opponent_box'];b=future['opponent_box']
    dy=(b[1]+b[3]-a[1]-a[3])/2
    return {'direction':'hold' if abs(dy)<4 else 'down' if dy>0 else 'up',
        'delta_y_px':round(dy),'next_center_px':[round((b[0]+b[2])/2),round((b[1]+b[3])/2)],
        'horizon_s':round(dt,3)}


def prepare(out=OUT/'opponent'):
    if out.exists():raise FileExistsError('retain existing opponent dataset')
    meta=json.loads((SOURCE/'session.json').read_text(encoding='utf-8'))
    frames=lines(SOURCE/'frames.jsonl');times=[f.get('active_elapsed_s',f['elapsed_wall_s']) for f in frames]
    episodes=lines(HOME/'annotations'/meta['id']/'episodes.jsonl')
    raw_proofs={n:sha(SOURCE/n) for n in ['session.json','frames.jsonl','events.jsonl']}
    cache_dir=OUT/'pixel-cache';cache_dir.mkdir(parents=True,exist_ok=True)
    code_sha=sha(ROOT/'submission/grounded_tools.py')+sha(ROOT/'submission/visual_motor.py')
    cache={};skips=Counter();groups=defaultdict(list)
    def scene(frame):
        path=inside(SOURCE,frame['image']);digest=sha(path)
        key=hashlib.sha256((digest+code_sha).encode()).hexdigest();file=cache_dir/(key+'.json')
        if key not in cache:
            if file.is_file():cache[key]=json.loads(file.read_text())
            else:
                value=paddle_scene(SimpleNamespace(image=path.read_bytes(),info={'description':meta['description'],'controls':meta['controls']}))
                cache[key]=value;dump(file,value)
        return cache[key]
    last=-99
    for i,frame in enumerate(frames):
        t=times[i]
        if t<3 or t-last<1.2:continue
        last=t
        j=bisect_left(times,t-.2);k=bisect_left(times,t+.2)
        if j>=i or k>=len(frames):continue
        sequence=[frames[j],frame,frames[k]]
        ep=next((e for e in episodes if e['start_frame']<=frames[j]['seq'] and frames[k]['seq']<=e['end_frame']),None)
        if not ep or ep['boundary']['confidence']=='provisional' or len({f.get('active_segment',0) for f in sequence})!=1:
            skips['episode_or_pause_boundary']+=1;continue
        values=[scene(f) for f in sequence]
        if not all(v and v.get('opponent_box') and v.get('axis')=='vertical' for v in values):
            skips['unresolved_public_scene']+=1;continue
        if any(sum((a-b)**2 for a,b in zip(values[n]['ball'],values[n+1]['ball']))**.5>300 for n in [0,1]):
            skips['ball_discontinuity_or_reset']+=1;continue
        target=measured_target(values[1],values[2],times[k]-t)
        if abs(target['delta_y_px'])>meta['viewport'][1]*.5:
            skips['opponent_discontinuity']+=1;continue
        from PIL import Image
        with Image.open(SOURCE/frame['image']) as im:w,h=im.size
        state={'game':{'width':w,'height':h,'description':meta['description'],'controls':meta['controls']},
            'frame':frame['seq'],'elapsed_s':t,'memory':{},'active_agent':'coach','allowed_callees':[],
            'remaining_internal_calls':0,'task':'Predict the right opponent paddle movement over the next approximately 0.2 seconds, using only these earlier and current screenshots. Return direction and approximate next centre in original pixels; this is a prediction, not a player input.'}
        parts=[{'type':'text','text':json.dumps(state)}]
        for f in sequence[:2]:
            parts+=[{'type':'text','text':f'Screenshot at game time {times[f["seq"]]:.3f}s (observed)'},
                    {'type':'image','path':f'images/{Path(f["image"]).name}'}]
        x,y=target['next_center_px']
        summary=f'Predicted opponent: {target["direction"]}, dy={target["delta_y_px"]:+d}px, centre=({x},{y}) at +{target["horizon_s"]:.2f}s.'
        row={'id':f'{meta["id"]}:{frame["seq"]}:opponent-prediction','game':meta['game'],'seed':meta['seed'],
            'role':'coach','split':'train','split_group':meta['id'],'source_recording':meta['id'],'source_episode':ep['id'],
            'kind':'opponent-visual-motion-prediction','messages':[{'role':'user','content':parts}],
            'target':{'op':'return','result':{'summary':summary}},'opponent_observation':True,
            'human_observed_input':False,'native_event_verified':False,'ppo_eligible':False,
            'supervision':{'future_results_in_prompt':False,'input_frames':[frames[j]['seq'],frame['seq']],
                'future_label_frame':frames[k]['seq'],'future_position_label':target,
                'detected_scene_current':values[1],'actual_opponent_keys_recorded':False,
                'visual_pseudo_label':True,'human_used_agent_tools':False}}
        groups[target['direction']].append(row)
        if sum(map(len,groups.values()))%40==0:print('OPPONENT_CANDIDATES',dict((k,len(v)) for k,v in groups.items()),flush=True)
    selected=[]
    for direction,pool in sorted(groups.items()):
        if len(pool)<=48:selected+=pool
        else:selected += [pool[round(n*(len(pool)-1)/47)] for n in range(48)]
    if len(selected)<24:raise ValueError('not enough verified visual trajectory candidates')
    out.mkdir(parents=True);files={}
    for row in selected:
        for part in row['messages'][0]['content']:
            if part['type']!='image' or part['path'] in files:continue
            name=part['path'];dst=out/name;dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(inside(SOURCE,name),dst);files[name]=sha(dst)
    write_rows(out/'train.jsonl',selected);files['train.jsonl']=sha(out/'train.jsonl')
    spec={'schema':'gga-opponent-visual-sft-v1','rows':len(selected),'files_sha256':files,
        'source_recording':meta['id'],'source_seed':meta['seed'],'source_raw_files_sha256':raw_proofs,
        'label_kind':'future-visible-motion-prediction-not-recorded-input',
        'direction_counts':dict(Counter(r['supervision']['future_position_label']['direction'] for r in selected)),
        'skips':dict(skips),'native_event_verified':False,'ppo_eligible':False,
        'future_image_in_prompt':False,'preparer_sha256':sha(Path(__file__))}
    assert all(sha(SOURCE/n)==v for n,v in raw_proofs.items())
    dump(out/'manifest.json',spec);print('OPPONENT_PREPARED',json.dumps({k:v for k,v in spec.items() if k!='files_sha256'}),flush=True)
    return spec


if __name__=='__main__':prepare()
