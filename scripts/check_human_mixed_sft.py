"""Check the exact inference grammar and provenance before allocating a GPU."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]
from human_play.paths import configure_runtime
configure_runtime()
from human_sft_data import load_human,sha,lines
from agent_runtime import format_request,canonical_target
from structured_actions import order_required,validate_target


def main():
    from scripts.prepare_human_mixed_sft import OUT,HUMAN
    deployment=json.loads((OUT/'deployment.json').read_text(encoding='utf-8'))
    human,spec=load_human(HUMAN,allow_human_observed_inputs=True,expected_manifest_sha=deployment['human_manifest_sha256'])
    teacher=lines(ROOT/'.tools/ui-expansion-training-v1/data/train.jsonl')
    rejected=[]
    for origin,rows in [('teacher',teacher),('human',human)]:
        for row in rows:
            try:
                if row.get('interaction_harness'):request={'response_schema':row['response_schema']}
                else:request=format_request({'messages':row['messages'],'metadata':{'agent_role':row['role']}})
                target=order_required(canonical_target(row['target']),request['response_schema'])
                validate_target(target,request['response_schema'])
            except Exception as error:rejected.append({'id':row['id'],'origin':origin,'game':row['game'],'error':str(error)[:500]})
    nb=json.loads((OUT/'deploy/human-mixed-sft.ipynb').read_text(encoding='utf-8'))
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    report={'passed':not rejected,'teacher_rows':len(teacher),'human_rows':len(human),'rejected':rejected,
        'human_native_verified':sum(bool(r.get('native_event_verified')) for r in human),
        'human_games':dict(Counter(r['game'] for r in human)),
        'human_manifest_sha256':sha(HUMAN/'manifest.json'),'notebook_sha256':sha(OUT/'deploy/human-mixed-sft.ipynb'),
        'scope':'training format/provenance/grammar; no native replay or success filtering'}
    (OUT/'preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print({k:v for k,v in report.items() if k!='rejected'},'rejected_count',len(rejected),flush=True)
    if rejected:raise SystemExit(1)


if __name__=='__main__':main()
