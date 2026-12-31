"""Preserve failed local preflight artifact, then pin the corrected loader before any upload."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    from scripts.watch_branch_sft_round import dump
    from scripts.run_human_mixed_sft import sha
    out=ROOT/'.tools/goal-chain-sft-v1'
    if any((out/name).exists() for name in ['dataset-upload-intent.json','launch-intent.json','run-upload.json']):
        raise ValueError('repair is only authorized before first upload/launch')
    d=json.loads((out/'deployment.json').read_text());nb_path=out/'deploy'/d['notebook_name']
    if sha(nb_path)!=d['notebook_sha256']:raise ValueError('unexpected notebook change')
    previous=out/'preflight-revisions/loader-return-contract-v1';previous.mkdir(parents=True,exist_ok=False)
    for path in [out/'deployment.json',nb_path,out/'isolated-controller/goal_chain_data.py',out/'preflight.log']:
        shutil.copyfile(path,previous/path.name)
    nb=json.loads(nb_path.read_text());cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    code=''.join(cell['source']);sources=ast.literal_eval(code.splitlines()[0].split(' = ',1)[1])
    fresh=(ROOT/'kaggle/goal_chain_data.py').read_text(encoding='utf-8')
    old=sources['goal_chain_data.py']
    if 'teacher,teacher_spec=load_data(retention)' not in old:raise ValueError('unexpected failed-loader revision')
    expected=old.replace('teacher,teacher_spec=load_data(retention)',"teacher,_=load_data(retention)\n    teacher_spec=json.loads((retention/'manifest.json').read_text())")
    if fresh!=expected:raise ValueError('repair must be limited to load_data return contract')
    sources['goal_chain_data.py']=fresh
    cell['source']=('SOURCES = '+repr(sources)+'\n'+code.split('\n',1)[1]).splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),c.get('id','cell'),'exec')
    dump(nb_path,nb);shutil.copyfile(nb_path,ROOT/'kaggle/goal_chain_sft.ipynb')
    (out/'isolated-controller/goal_chain_data.py').write_text(fresh,encoding='utf-8',newline='\n')
    d['notebook_sha256']=sha(nb_path);d['source_files_sha256']['goal_chain_data.py']=hashlib.sha256(fresh.encode()).hexdigest()
    dump(out/'deployment.json',d)
    dump(previous/'repair.json',{'reason':'load_data returns rows and manifest SHA, not manifest object',
        'input_archive_unchanged':sha(d['human_archive_path'])==d['human_archive_sha256'],
        'new_notebook_sha256':sha(nb_path),'requires_fresh_full_preflight':True,'GPU_launched':False})
    print('GOAL_LOADER_REPINNED_BEFORE_UPLOAD',flush=True)


if __name__=='__main__':main()
