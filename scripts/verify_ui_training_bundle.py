"""Verify the publishable ZIP, every target/image, splits and notebook bootstrap."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'kaggle'),str(ROOT)]


def main():
    from structured_actions import validate_target
    from multigame_data import unpack
    from pipeline_common import preflight
    from train_multigame import load_data
    from collect_diverse_demonstrations import dump
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,default=ROOT/'.tools/ui-expansion-training-v1')
    a=parser.parse_args();root=a.bundle.resolve()
    manifest=json.loads((root/'bundle-manifest.json').read_text(encoding='utf-8'))
    files=manifest['files_sha256']
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
    if actual!=set(files)|{'bundle-manifest.json'}:raise ValueError('bundle has missing or unexpected files')
    for name,digest in files.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('bundle SHA mismatch: '+name)
    load_data(root/'data')
    rows={split:[json.loads(line) for line in (root/'data'/(split+'.jsonl')).read_text(encoding='utf-8').splitlines()]
          for split in ['train','validation']}
    contexts={split:{(r['game'],r['id']) for r in values} for split,values in rows.items()}
    seeds={split:{(r['game'],r.get('seed')) for r in values} for split,values in rows.items()}
    if contexts['train']&contexts['validation'] or seeds['train']&seeds['validation']:raise ValueError('train/validation leakage')
    for split,values in rows.items():
        if len(contexts[split])!=len(values):raise ValueError('duplicate public contexts')
        for row in values:
            if row['split']!=split or row['game'] in {'cavebots','diverse_pixel_painter_v2'}:raise ValueError('wrong split/game')
            validate_target(row['target'],row['response_schema'])
            for message in row['messages']:
                if not isinstance(message['content'],list):continue
                for part in message['content']:
                    if part.get('type')=='image':
                        image=(root/'data'/part['path']).resolve()
                        if not image.is_relative_to(root/'data') or not image.is_file():raise ValueError('invalid image reference')
    cfg=json.loads((root/'config/sft-ui-expansion.template.json').read_text())
    proof=preflight(root/'game-runtime',cfg)
    nb=json.loads((root/'ui_expansion_learning.ipynb').read_text(encoding='utf-8'))
    for index,cell in enumerate(nb['cells']):
        if cell['cell_type']=='code':compile(''.join(cell['source']),f'cell-{index}','exec')
    source_cell=next(''.join(c['source']) for c in nb['cells'] if ''.join(c['source']).startswith('SOURCES = '))
    import ast
    assignment=ast.parse(source_cell).body[0]
    embedded=ast.literal_eval(assignment.value)
    for name in ['scene_tools.py','skill_runtime.py']:
        if embedded[name]!=(ROOT/'kaggle'/name).read_text(encoding='utf-8'):raise ValueError('notebook has stale '+name)
    code=next(''.join(c['source']) for c in nb['cells'] if '# Resolve this complete bundle' in ''.join(c['source']))
    start=code.index('# Resolve this complete bundle')
    fragment=code[start:code.index('\nif RUNTIME_INPUT is None:',start)]
    bootstrap=[]
    for path in [root,root.with_suffix('.zip')]:
        namespace={'BUNDLE_INPUT':path,'INPUT_ROOT':root.parent,'WORK':ROOT/'.tools/ui-notebook-bootstrap-v1',
                   'Path':Path,'unpack':unpack,'zipfile':zipfile}
        exec(compile(fragment,'bundle-bootstrap','exec'),namespace)
        if not (namespace['RUNTIME_INPUT']/'runtime-manifest.json').is_file():raise ValueError('notebook runtime resolution failed')
        if not (namespace['DATA_INPUTS'][0]/'train.jsonl').is_file():raise ValueError('notebook data resolution failed')
        bootstrap.append(path.suffix=='.zip' and 'ZIP' or 'folder')
    archive=root.with_suffix('.zip')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('ZIP CRC mismatch')
        if set(z.namelist())!=actual:raise ValueError('ZIP file list differs from bundle')
        for name,digest in files.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError('ZIP payload SHA mismatch: '+name)
    result={'status':'passed','files_verified':len(files),'rows_verified':sum(map(len,rows.values())),
            'training_rows':len(rows['train']),'validation_rows':len(rows['validation']),
            'context_split_overlap':0,'seed_split_overlap':0,'runtime':proof,
            'notebook_bootstrap':bootstrap,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
            'gpu_training_executed':False,'tokenized_model_context_tested':False}
    dump(root.parent/(root.name+'-verification.json'),result)
    print(json.dumps({k:v for k,v in result.items() if k!='runtime'}),flush=True)


if __name__=='__main__':main()
