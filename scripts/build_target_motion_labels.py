"""Derive real native future-position labels; censor intervening-hit futures."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from target_native_labels import matched_target,future_label


def build(collection,destination):
    collection=Path(collection);destination=Path(destination);destination.mkdir(parents=True,exist_ok=False)
    (destination/'images').mkdir();rows={'train':[],'validation':[]};counts=Counter()
    for path in sorted((collection/'episodes').glob('general_target_v1-*/audit.json')):
        audit=json.loads(path.read_text());summary=audit['summary'];folder=path.parent
        if not summary.get('full_target_round') or summary['final']['state']!='terminal':continue
        native=json.loads((folder/'target-native.json').read_text());frames={int(k):v for k,v in native['frames'].items()}
        for event in audit['events']:
            snap=event.get('training_only_native_picture');public=event.get('public_pointer')
            if not snap or not public or not snap['truth']['running']:continue
            current=event['observation'];previous=event.get('previous_public_observation')
            if snap['episode_frame']!=current['frame']:counts['late_public_picture_censored']+=1;continue
            pframe=previous['frame']+native['vstart'] if previous else None
            previous_truth=frames.get(pframe,{})
            for obj in public['objects']:
                target=matched_target(obj['box'],snap['truth'])
                horizons=[(h,frames.get(snap['absolute_frame']+round(h*20)),'native_future_frame') for h in [.2,.4,.8,1.2]]
                if event['action']['tool']=='click' and event.get('action_meta',{}).get('box')==obj['box']:
                    requested=event['action']['params'];expected=event['execution'].get('frame')
                    dispatch=[d for d in native['dispatches'] if d['pointer']==[requested['x'],requested['y']] and expected is not None and abs(d['absolute_frame']-(expected+native['vstart']))<=2]
                    if dispatch:
                        found=min(dispatch,key=lambda d:abs(d['absolute_frame']-(expected+native['vstart'])))
                        horizons.append(((found['absolute_frame']-snap['absolute_frame'])/20,found['truth_before_input'],'actual_input_dispatch'))
                for horizon,future,kind in horizons:
                    if future is None or not .01<=horizon<=1.5:counts['unavailable_future']+=1;continue
                    label=future_label(target,snap['truth'],future)
                    if not label['valid']:counts[label['reason']]+=1;continue
                    observed_previously=target is not None and not target.get('ambiguous') and any(t['id']==target['id'] for t in previous_truth.get('targets',[]))
                    alive=label['alive'];observable_alive=bool(alive and observed_previously)
                    features={'current_image':current['image'].replace('\\','/'),'previous_image':previous['image'].replace('\\','/') if previous else None,
                        'box':obj['box'],'width':summary['viewport'][0],'height':summary['viewport'][1],
                        'dt_s':current['elapsed_s']-previous['elapsed_s'] if previous else 0.,'horizon_s':horizon,
                        'velocity_px_s':obj['velocity_px_s'],'associated':obj['associated']}
                    identity=f"{summary['seed']}:{snap['absolute_frame']}:{obj['box']}:{horizon}:{kind}"
                    row={'id':hashlib.sha256(identity.encode()).hexdigest(),'split':summary['split'],'episode':folder.name,
                        'input':features,'label':{'xy':label['xy'],'alive':alive,'observable_alive':observable_alive,
                            'safe_to_aim':observable_alive,'radius':target.get('r') if target else None},
                        'provenance':{'native_target_id':target.get('id') if target else None,'picture_absolute_frame':snap['absolute_frame'],
                            'label_kind':kind,'native_future_elapsed_s':future['native_elapsed_s'],'native_truth_in_features':False,
                            'source_audit_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}
                    for image in [features['current_image'],features['previous_image']]:
                        if not image:continue
                        source=folder/image;dest=destination/image
                        if not source.resolve().is_relative_to(folder.resolve()):raise ValueError('unsafe input image path')
                        if not dest.exists():shutil.copyfile(source,dest)
                    rows[summary['split']].append(row);counts[kind]+=1;counts['observable_alive' if observable_alive else 'observe_or_expired']+=1
    for split,values in rows.items():(destination/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in values),encoding='utf-8')
    if {r['episode'] for r in rows['train']} & {r['episode'] for r in rows['validation']}:raise ValueError('motion episode leakage')
    manifest={'schema':'gga-native-target-future-v1','rows':len(rows['train']),'validation_rows':len(rows['validation']),
        'counts':dict(counts),'source':'actual private training object positions, never human click labels',
        'future_missing_after_intervening_actions':'censored, not reconstructed',
        'files_sha256':{p.relative_to(destination).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.rglob('*') if p.is_file()}}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2));return manifest


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--collection',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.collection,a.out),indent=2))
