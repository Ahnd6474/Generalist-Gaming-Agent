"""Paired native validation hit geometry; never runs or fits a game policy."""
import argparse
import json
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'kaggle')]


def audit(out):
    import torch
    from safetensors.torch import load_file
    from target_motion_mse import TargetMotionHead,encode_public,image_path
    from pipeline_common import sha,dump
    torch.set_num_threads(2);data=out/'input/motion-data';ckpt=out/'output/checkpoints/sft-final'
    meta=json.loads((ckpt/'target_motion_head.json').read_text());weights=ckpt/'target_motion_head.safetensors'
    if sha(weights)!=meta['file_sha256']:raise ValueError('motion head weights changed')
    head=TargetMotionHead().eval();head.load_state_dict(load_file(weights));cfg=json.loads((out/'deployment.json').read_text())['config']
    rows=[json.loads(l) for l in (data/'validation.jsonl').read_text().splitlines()]
    random.Random(cfg['sampling_seed']).shuffle(rows);rows=rows[:1024];items=[]
    for row in rows:
        p=row['input'];current=image_path(data,p['current_image']).read_bytes();previous=image_path(data,p['previous_image']).read_bytes() if p.get('previous_image') else None
        images,scalar,base=encode_public(current,previous,p);l=row['label'];xy=l['xy'] or [0,0]
        items.append((images,scalar,base,torch.tensor([xy[0]/(p['width']-1),xy[1]/(p['height']-1)]),
            torch.tensor([p['width']-1,p['height']-1]),bool(l['observable_alive']),bool(p['associated']),float(p['horizon_s']),float(l.get('radius') or 0)))
    predictions=[];confidence=[]
    with torch.no_grad():
        for offset in range(0,len(items),64):
            b=items[offset:offset+64];xy,logits=head(*(torch.stack([r[i] for r in b]) for i in range(3)))
            predictions.append(xy);confidence.append(logits.sigmoid())
    predicted=torch.cat(predictions);safe=torch.cat(confidence);truth=torch.stack([r[3] for r in items]);size=torch.stack([r[4] for r in items])
    base=torch.stack([r[2] for r in items]);radius=torch.tensor([r[8] for r in items]);alive=torch.tensor([r[5] for r in items])
    uncertain=alive & ~torch.tensor([r[6] for r in items]) & torch.tensor([.3<=r[7]<=.6 for r in items])
    result={}
    for name,mask in [('all_observable_alive',alive),('uncertain_short_horizon',uncertain),('accepted_uncertain_short_horizon',uncertain & (safe>=.75))]:
        stats={'rows':int(mask.sum())}
        for label,p in [('head',predicted),('classical',base)]:
            distance=((p-truth)*size).square().sum(-1).sqrt()
            stats[label]={'mse':float((p[mask]-truth[mask]).square().mean()) if mask.any() else None,
                'median_pixel_error':float(distance[mask].median()) if mask.any() else None,
                'inside_actual_target_radius_rate':float((distance[mask]<=radius[mask]).float().mean()) if mask.any() else None}
        result[name]=stats
    expected=meta['stats']['after']['mse']
    if abs(result['all_observable_alive']['head']['mse']-expected)>1e-6:raise ValueError('CPU validation does not reproduce saved head metrics')
    value={'kind':'offline paired native-label validation; not live game hit rate','head_enabled':meta['enabled'],
        'head_sha256':meta['file_sha256'],'same1024_validation_rows_as_training_report':True,'metrics':result,
        'does_not_establish_live_head_causal_effect':True}
    dump(out/'target-head-validation-audit.json',value);print(json.dumps(value,ensure_ascii=False))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not a.out.resolve().is_relative_to(ROOT):raise ValueError('project output required')
    audit(a.out.resolve())
