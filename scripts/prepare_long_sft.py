"""Export all old verified labels plus fresh successful teachers, no eval traces."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def prepare():
    sys.path.insert(0,str(ROOT/'kaggle'))
    from train_multigame import load_data, inside, sha
    source=ROOT/'.tools/kaggle-multigame-v1/data-v3'
    out=ROOT/'.tools/longtrain-data-v1/data'
    out.mkdir(parents=True,exist_ok=False)
    (out/'images').mkdir()
    originals,old_sha=load_data(source)
    rows=[]
    success_cases=[]

    def image(source_root, name):
        path=inside(source_root,str(name).replace('\\','/'))
        digest=sha(path)
        relative='images/'+digest+'.image'
        if not (out/relative).exists():shutil.copyfile(path,out/relative)
        return relative

    for original in originals:
        row=copy.deepcopy(original)
        for message in row['messages']:
            if isinstance(message['content'],list):
                for part in message['content']:
                    if part.get('type')=='image':part['path']=image(source,part['path'])
        rows.append(row)
    for root in [ROOT/'.tools/long-sft-v1',ROOT/'.tools/long-sft-invaders-v1']:
        for summary in sorted(root.glob('episodes/*/summary.json')):
            proof=json.loads(summary.read_text(encoding='utf-8'))
            if not proof.get('success'):continue
            folder=summary.parent
            values=[json.loads(s) for s in (folder/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
            if len(values)!=proof['rows']:raise ValueError('teacher count differs')
            success_cases.append({k:proof[k] for k in ['game','seed','rows','native_final']})
            for original in values:
                if not original['verification']['native_event_verified'] or original['split']!='train':
                    raise ValueError('teacher is not verified training data')
                row=copy.deepcopy(original)
                pictures=iter(row.pop('images'))
                messages=[]
                for message in row['messages']:
                    if not isinstance(message['content'],str):raise ValueError('unexpected raw teacher message')
                    parts=[]
                    for i,text in enumerate(message['content'].split('<image>')):
                        if i:parts.append({'type':'image','path':image(folder,next(pictures))})
                        if text:parts.append({'type':'text','text':text})
                    if any(p['type']=='image' for p in parts):
                        content=parts
                    else:content=message['content']
                    messages.append({'role':message['role'],'content':content})
                if next(pictures,None) is not None:raise ValueError('unconsumed teacher screenshot')
                row.update(messages=messages,native_event_verified=True,seed=row['source']['seed'])
                if row['seed'] in {1775001,1775002} or row['game']=='cavebots':
                    raise ValueError('evaluation game/seed entered SFT')
                rows.append(row)
    # Keep all raw successes; deduplicate only identical complete prompt/target.
    unique={}
    for row in rows:
        key=hashlib.sha256(json.dumps([row['messages'],row['target']],sort_keys=True).encode()).hexdigest()
        row['id']=key
        unique.setdefault(key,row)
    rows=sorted(unique.values(),key=lambda r:r['id'])
    (out/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf-8')
    coverage={'rows':len(rows),'original_rows':len(originals),'fresh_teacher_cases':success_cases,
        'games':dict(Counter(r['game'] for r in rows)),'roles':dict(Counter(r['role'] for r in rows)),
        'source_manifest_sha256':old_sha,'evaluation_traces_used':False,
        'teacher_states_in_student_input':False,'partial_invaders_goal':'at least200 points while alive, not a cleared wave'}
    (out/'coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    manifest={'schema':'gga-rendered-sft-v2','rows':len(rows),'games':coverage['games'],
              'files_sha256':{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    load_data(out)
    upload=out.parent/'upload';upload.mkdir()
    archive=upload/'longtrain-data.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())
    (upload/'dataset-metadata.json').write_text(json.dumps({'id':'dannyahn/gga-longtrain-data-v1',
        'title':'GGA verified long-training demonstrations v1','licenses':[{'name':'other'}]},indent=2)+'\n')
    proof={'rows':len(rows),'games':coverage['games'],'roles':coverage['roles'],
           'fresh_successful_episodes':len(success_cases),'data_sha256':sha(out/'manifest.json'),
           'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,'evaluation_traces_used':False}
    (out.parent/'preparation.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__=='__main__':print(json.dumps(prepare(),indent=2))
