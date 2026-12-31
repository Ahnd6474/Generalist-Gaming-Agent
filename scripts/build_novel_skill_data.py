"""Frozen predictor outputs + native future labels; no oracle region in inputs."""
from collections import Counter,defaultdict
import copy
import json
import math
import random
from types import SimpleNamespace

from human_play.paths import ROOT,configure_runtime
configure_runtime()
from novel_skill_data import sha
from scripts.prepare_critic_ppo import dump

OUT=ROOT/'.tools/novel-skill-sft-v1'
SOURCE=ROOT/'.tools/human-repair-sft-v2/output/checkpoints/native-control-final'
MOTION=ROOT/'.tools/repair-learning-v2/input/motion-data'


def build():
    from target_motion_mse import TargetMotionHead,image_path
    from learned_pointer_tool import predict
    from safetensors.torch import load_file
    import torch
    torch.set_num_threads(2)
    data_root=OUT/'curriculum'
    if (data_root/'manifest.json').exists() or (OUT/'launch-intent.json').exists():raise ValueError('use a fresh immutable curriculum directory')
    data_root.mkdir(parents=True,exist_ok=True)
    head=TargetMotionHead();head.load_state_dict(load_file(SOURCE/'target_motion_head.safetensors'))
    policy=SimpleNamespace(motion_head=head,motion_head_enabled=True)
    all_rows={};rejections={}
    for split,limit in [('train',96),('validation',24)]:
        raw=[json.loads(l) for l in (MOTION/(split+'.jsonl')).read_text().splitlines()]
        random.Random(9831001).shuffle(raw);candidates=defaultdict(list);direct=[];review=Counter();seen=set()
        for row in raw:
            p=row['input'];label=row['label'];key=(row['episode'],p['current_image'])
            if key in seen:continue
            if not label['observable_alive'] or not label.get('xy') or not .05<=p['horizon_s']<=.6:review['no_short_observable_truth']+=1;continue
            current=image_path(MOTION,p['current_image']).read_bytes()
            previous=image_path(MOTION,p['previous_image']).read_bytes() if p.get('previous_image') else None
            frame=row['provenance']['picture_absolute_frame'];now=row['provenance']['native_future_elapsed_s']-p['horizon_s']
            obs=SimpleNamespace(info={'width':p['width'],'height':p['height']},elapsed_s=now,frame=frame,image=current)
            args={'box':p['box'],'horizon_s':p['horizon_s']}
            prediction=predict(policy,obs,args,(now-p['dt_s'],previous) if previous else None)
            b=p['box'];center=[round((b[0]+b[2])/2),round((b[1]+b[3])/2)]
            error=math.dist(prediction['xy'],label['xy']);center_error=math.dist(center,label['xy']);radius=label['radius']
            kind='tool' if not prediction['uncertain'] and error<radius*.55 and center_error>radius else 'direct' if center_error<radius*.4 else None
            if kind is None:review['no_clear_tool_gain_or_direct_margin']+=1;continue
            seen.add(key)
            item=(row,args,prediction,current,center,error,center_error)
            if kind=='tool':candidates[row['episode']].append(item)
            else:direct.append(item)
        # Spread lessons across episodes; one current screenshot has one initial
        # answer and its post-tool sibling, never contradictory CE labels.
        chosen=[]
        while len(chosen)<limit and any(candidates.values()):
            for episode in sorted(candidates):
                if candidates[episode] and len(chosen)<limit:chosen.append(candidates[episode].pop())
        result=[]
        for item in chosen+direct:
            row,args,prediction,current,center,error,center_error=item;p=row['input'];label=row['label']
            is_tool=item in chosen
            name='images/'+sha(image_path(MOTION,p['current_image']))+'.jpg'
            target_file=data_root/name;target_file.parent.mkdir(exist_ok=True);target_file.write_bytes(current)
            now=row['provenance']['native_future_elapsed_s']-p['horizon_s']
            state={'game':{'description':'Click visible moving circular targets accurately.',
                'controls':'Click visible targets. Avoid empty or stale locations. Each miss reduces accuracy.',
                'width':p['width'],'height':p['height']},'frame':row['provenance']['picture_absolute_frame'],
                'elapsed_s':now,'active_agent':'main','held':{'keys':[],'buttons':[]},'memory':{},
                'allowed_callees':['perceive','coach','critic','skill'],'remaining_internal_calls':4,'returned_results':[]}
            base={'source_id':row['id'],'episode':row['episode'],'game':'general_target_v1','seed':row['episode'],'role':'main',
                'split':split,'current_image':name,'state':state,'source_weight':1.,'origin':'native-labelled-new-region-skill',
                'native_verified':True,'ppo_eligible':False,'proof':{'native_truth_in_prompt':False,'actual_play_success_claimed':False,
                    'source_native_provenance':row['provenance'],'labelled_radius':label['radius'],
                    'actual_predictor_error':error,'center_error':center_error,'native_future_xy':label['xy'],
                    'frozen_predictor_sha256':sha(SOURCE/'target_motion_head.safetensors'),
                    'scope':'geometric future-frame label, not a real executed shot or latency guarantee'}}
            if is_tool:
                query=copy.deepcopy(base);query.update(id=row['id']+':region',kind='select_region',target={'op':'tool','name':'predict_point','args':args})
                actor=copy.deepcopy(base);actor.update(id=row['id']+':use',kind='use_prediction',target={'op':'tool','name':'click','args':dict(zip(['x','y'],prediction['xy']))})
                actor['state']['remaining_internal_calls']=3;actor['state']['returned_results']=[{'tool':'predict_point','result':prediction}]
                result.extend([query,actor])
            else:
                base.update(id=row['id']+':direct',kind='direct_action',target={'op':'tool','name':'click','args':dict(zip(['x','y'],center))});result.append(base)
        print('NOVEL_COVERAGE',split,'tool_chains',len(chosen),'direct',len(direct),flush=True)
        if len(chosen)<(32 if split=='train' else 8):raise ValueError('insufficient new skill coverage')
        all_rows[split]=result;rejections[split]=dict(review)
        (data_root/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in result),encoding='utf-8')
    report={'schema':'gga-novel-region-sft-v1','initial_policy':200180,'new_skill':'unprompted visible region selection followed by actual predictor-output use',
        'counts':{s:dict(Counter(r['kind'] for r in rs)) for s,rs in all_rows.items()},
        'episodes':{s:sorted({r['episode'] for r in rs}) for s,rs in all_rows.items()},'rejections':rejections,
        'source_splits_used_in_motion_head_training_and_selection':True,
        'validation_scope':'language-adapter held-out episodes; not an independent holdout for the pre-existing motion head',
        'new_human_or_model_rollouts_collected':False,'automatic_controller_added':False,
        'files_sha256':{p.relative_to(data_root).as_posix():sha(p) for p in data_root.rglob('*') if p.is_file()}}
    dump(data_root/'manifest.json',report)
    from novel_skill_data import load
    load(data_root)
    print(json.dumps({k:v for k,v in report.items() if k!='files_sha256'}),flush=True)


if __name__=='__main__':build()
