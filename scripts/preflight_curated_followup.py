"""Validate real data and concrete notebook before the conditional SFT launch."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from human_play.paths import configure_runtime
configure_runtime()
from scripts.prepare_curated_followup import OUT,CURATED,REHEARSAL,config,render,dump,sha
from curated_followup_cycle import load_records
from agent_runtime import format_request,canonical_target
from structured_actions import validate_target


def check(final=False,root=OUT):
    root=Path(root)
    base=json.loads((ROOT/'.tools/grounded-resume-source-v1/source/checkpoints/sft-final/policy.json').read_text())
    selection=json.loads((root/'selection.json').read_text()) if final else {
        'policy_version':base['policy_version'],'trainable_sha256':base['trainable_sha256']}
    cfg=config(selection)
    cfg.update(retention_data=str(ROOT/'.tools/ui-expansion-training-v1/data'),curated_data=str(CURATED),
        opponent_data=str(OUT/'opponent'),rehearsal_data=str(REHEARSAL))
    records,validation,plan=load_records(cfg);errors=[];seen=set()
    for row,data_root,*_ in records+validation:
        key=(row['id'],str(data_root))
        if key in seen:continue
        seen.add(key)
        try:
            if row.get('interaction_harness'):request={'response_schema':row['response_schema']}
            else:request=format_request({'messages':row['messages'],'metadata':{'agent_role':row['role']}})
            validate_target(canonical_target(row['target']),request['response_schema'])
        except Exception as error:errors.append({'id':row['id'],'reason':str(error)[:300]})
    if final:
        deployment=json.loads((root/'deployment.json').read_text());notebook=root/'deploy'/deployment['notebook_name']
        nb=json.loads(notebook.read_text());sources=ast.literal_eval(next(''.join(c['source']).splitlines()[0].split(' = ',1)[1]
            for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = ')))
        if sha(notebook)!=deployment['notebook_sha256']:raise ValueError('notebook changed')
        if any(hashlib.sha256(sources[n].encode()).hexdigest()!=h for n,h in deployment['source_files_sha256'].items()):
            raise ValueError('embedded code changed')
        input_dir=Path(deployment.get('input_directory',OUT/'input'))
        for relative,digest in json.loads((input_dir/'followup-input-manifest.json').read_text())['files_sha256'].items():
            path=(input_dir/relative).resolve()
            if not path.is_relative_to(input_dir.resolve()) or sha(path)!=digest:raise ValueError('input changed')
        notebook_sha=sha(notebook)
    else:nb,_=render(cfg,selection,'pending-selection','pending-selection');notebook_sha=None
    for cell in nb['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell.get('id','cell'),'exec')
    proof={'passed':not errors,'rejected':errors,'training_plan':plan,'validation_rows':len(validation),
        'planned_optimizer_steps':(len(records)+cfg['minibatch_calls_per_rank']-1)//cfg['minibatch_calls_per_rank'],
        'human_manifest_sha256':sha(CURATED/'actor/manifest.json'),'notebook_sha256':notebook_sha,
        'scope':'data integrity, source provenance, split, grammar and notebook compilation; no GPU training',
        'selection_final':final,'ppo_enabled':False}
    dump(root/('preflight.json' if final else 'preparation-check.json'),proof)
    print(json.dumps(proof,ensure_ascii=False,indent=2),flush=True)
    if errors:raise ValueError('followup preflight failed')
    return proof


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');p.add_argument('--root',type=Path,default=OUT)
    a=p.parse_args();check(a.final,a.root)
