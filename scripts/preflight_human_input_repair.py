"""Check training representation/integrity; no gameplay audit or success filtering."""
import json
from collections import Counter
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from human_sft_data import load_human
from observed_rehearsal import load_rehearsal
from train_multigame import load_data
from ppo_preflight import request_from_row
from structured_actions import validate_target
from agent_runtime import canonical_target
from scripts.prepare_human_input_repair import OUT,HUMAN


def main():
    d=json.loads((OUT/'deployment.json').read_text());teacher_root=ROOT/'.tools/ui-expansion-training-v1/data'
    teacher,_=load_data(teacher_root);human,_=load_human(HUMAN,allow_human_observed_inputs=True,
        expected_manifest_sha=d['human_manifest_sha256'])
    rehearsal_root=OUT/'rehearsal';rehearsal,_=load_rehearsal(rehearsal_root,d['config']['rehearsal_manifest_sha256'])
    rejected=[]
    for origin,rows,root in [('teacher',teacher,teacher_root),('human',human,HUMAN),('rehearsal',rehearsal,rehearsal_root)]:
        for row in rows:
            try:
                request=request_from_row(row,root)
                validate_target(canonical_target(row['target']),request['response_schema'])
            except Exception as error:rejected.append({'origin':origin,'id':row['id'],'error':str(error)[:600]})
    if set(r['seed'] for r in teacher+human+rehearsal)&set(d['config']['eval_seeds']):
        rejected.append({'error':'evaluation seed leakage'})
    pong=[r for r in human if r['game']=='general_pong_v1']
    proof={'passed':not rejected,'rejected':rejected,'teacher_rows':len(teacher),'human_rows':len(human),
        'rehearsal_rows':len(rehearsal),'human_native_verified':sum(r['native_event_verified'] for r in human),
        'human_manifest_sha256':d['human_manifest_sha256'],'notebook_sha256':d['notebook_sha256'],
        'pong_sources':dict(Counter(r['supervision']['raw_event_kind'] for r in pong)),
        'pong_targets':dict(Counter(r['target']['name'] for r in pong)),
        'observed_release_programs':sum(r['supervision'].get('timing',{}).get('release_observed',False) for r in human),
        'scope':'format/grammar/provenance only; no native gameplay audit, no success filtering'}
    (OUT/'preflight.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(proof,ensure_ascii=False,indent=2))
    if rejected:raise SystemExit(1)


if __name__=='__main__':main()
