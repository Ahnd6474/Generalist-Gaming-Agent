"""Replace synthetic post-read skips using their verified same-frame source labels."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'kaggle'), str(ROOT / 'generalist-gaming-agent')]
from agent_runtime import supervised_rows
from multigame_data import continue_after_tool


def parts(row):
    return [p for m in row['messages'] if isinstance(m['content'],list) for p in m['content']]


def curate(source, out):
    if out.exists():
        raise FileExistsError('preserve previous curated data; choose a new output')
    rows = [json.loads(s) for s in (source/'train.jsonl').read_text(encoding='utf-8').splitlines()]
    indexed = {r['id']:r for r in rows}
    decisions, candidates, quarantined = [], [], []
    for row in rows:
        target = row['target']
        is_skip = target.get('tool') == 'skip' or target.get('name') == 'skip'
        if not (row.get('kind','').startswith('public_tool_replay:') and is_skip):
            candidates.append(copy.deepcopy(row))
            continue
        try:
            parent = indexed[row['supervision']['source_row']]
            images = lambda r:[p['path'] for p in parts(r) if p.get('type')=='image']
            if images(row) != images(parent):
                raise ValueError('source pixels differ')
            tool = row['supervision']['tool']
            results = []
            for p in parts(row):
                if p.get('type') != 'text':
                    continue
                try: state = json.loads(p['text'])
                except ValueError: continue
                if isinstance(state,dict):
                    results.extend(r for r in state.get('returned_results',[]) if r.get('tool')==tool)
            if len(results) != 1:
                raise ValueError('one actual public-tool result required')
            fixed = continue_after_tool(parent, results[0]['result'], tool, target.get('memory'))
            candidates.append(fixed)
            decisions.append({'old_id':row['id'],'new_id':fixed['id'],'source_id':parent['id'],
                'game':row['game'],'old_target':target,'new_target':fixed['target'],
                'basis':'verified source operation on identical pixels; not an actual after-query native trace'})
        except (KeyError,ValueError) as error:
            quarantined.append({'id':row['id'],'reason':str(error),'target':target})
    rejected = []
    valid = supervised_rows(candidates,rejected=rejected,structured=True)
    valid_ids = {r['id'] for r in valid}
    retained = [r for r in candidates if r['id'] in valid_ids]
    quarantined.extend(rejected)
    out.mkdir(parents=True)
    for row in retained:
        for p in parts(row):
            if p.get('type')=='image':
                src=(source/p['path']).resolve()
                if not src.is_relative_to(source.resolve()):
                    raise ValueError('image outside source')
                dst=out/p['path']
                dst.parent.mkdir(parents=True,exist_ok=True)
                if not dst.exists():shutil.copyfile(src,dst)
    (out/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in retained),encoding='utf-8')
    report={'schema':'gga-post-tool-label-curation-v1','input_rows':len(rows),'output_rows':len(retained),
        'source_manifest_sha256':hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
        'audited_post_tool_skip_rows':len(decisions)+sum(x['id'] in {r['id'] for r in rows if r.get('kind','').startswith('public_tool_replay:')} for x in quarantined if 'id' in x),
        'reconstructed':decisions,'quarantined':quarantined,
        'reconstructed_retained':sum(d['new_id'] in valid_ids for d in decisions),
        'original_train_data_changed':False,'evaluation_rows_used':False,
        'games':dict(Counter(r['game'] for r in retained))}
    (out/'curation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    manifest={'schema':'gga-rendered-sft-v2','rows':len(retained),'games':report['games'],
        'files_sha256':{p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob('*')) if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in {'reconstructed','quarantined'}},ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=ROOT/'.tools/longtrain-data-v1/data')
    parser.add_argument('--out',type=Path,default=ROOT/'.tools/longtrain-data-v2-curated/final-data-v2')
    args=parser.parse_args()
    curate(args.source.resolve(),args.out.resolve())
