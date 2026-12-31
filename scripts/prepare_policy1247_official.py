"""Build the completed1247 policy using the proven bounded official adapter."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.tools/official-policy1247-dannyahn-v1'
KERNEL='dannyahn/gga-policy1247-official-guarded'
DATASET='dannyahn/gga-policy1247-inference-v1'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def prepare():
    from scripts.prepare_official_submission import CONTROLLERS,RUNTIME_AGENTS
    if OUT.exists():raise FileExistsError('preserve pinned official deployment')
    original=ROOT/'.tools/official-submission-v4'
    old=json.loads((original/'deployment.json').read_text())
    archive=original/'upload/policy1110-submission.zip'
    if sha(archive)!=old['zip_sha256']:raise ValueError('original guarded package changed')
    goal=ROOT/'.tools/goal-chain-sft-v1'
    checkpoint=goal/'output/checkpoints/sft-final'
    cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        path=(checkpoint/name).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or sha(path)!=digest:raise ValueError('checkpoint changed: '+name)
    policy=json.loads((checkpoint/'policy.json').read_text())
    if policy['policy_version']!=1247 or policy['trainable_sha256']!='5ba3b633d378aebe461219947954d8991ecd6bf04fcee12ba917807e88309ba4':
        raise ValueError('not the completed1247 policy')
    notebook=goal/'deploy/goal-chain-sft.ipynb'
    pinned=json.loads((goal/'deployment.json').read_text())
    if sha(notebook)!=pinned['notebook_sha256']:raise ValueError('evaluated source notebook changed')
    nb=json.loads(notebook.read_text())
    source_cell=next(''.join(c.get('source',[])) for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '))
    sources=ast.literal_eval(source_cell.splitlines()[0].split(' = ',1)[1])
    bundle=OUT/'bundle';bundle.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('submission-manifest.json'))
        for name,digest in manifest['files_sha256'].items():
            raw=z.read(name)
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('old inference file changed')
        for name in z.namelist():
            path=(bundle/name).resolve()
            if not path.is_relative_to(bundle.resolve()):raise ValueError('unsafe inference archive')
        z.extractall(bundle)
    # Refresh public inference code from the exact notebook evaluated with1247.
    for name in CONTROLLERS:
        if name not in sources:raise ValueError('missing evaluated source: '+name)
        (bundle/name).write_text(sources[name],encoding='utf-8')
    shutil.copyfile(ROOT/'kaggle/official_agent.py',bundle/'official_agent.py')
    runtime=ROOT/'.tools/ui-expansion-training-v1/game-runtime'
    proof=json.loads((runtime/'runtime-manifest.json').read_text())['files_sha256']
    for relative in ['training/'+n for n in RUNTIME_AGENTS]+[
        'submission/'+p.name for p in (bundle/'submission').glob('*.py') if p.name!='__init__.py']:
        src=runtime/relative
        if sha(src)!=proof[relative]:raise ValueError('runtime changed: '+relative)
        shutil.copyfile(src,bundle/relative)
    pointer=runtime/'training/point_head.py'
    if sha(pointer)!=proof['training/point_head.py']:raise ValueError('pointer extraction source changed')
    function=next(n for n in ast.parse(pointer.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='pointer_slots')
    (bundle/'training/point_head.py').write_text(ast.unparse(function)+'\n',encoding='utf-8')
    for name in ['policy.json','adapter/adapter_config.json','adapter/adapter_model.safetensors','adapter/README.md']:
        shutil.copyfile(checkpoint/name,bundle/'checkpoint'/name)
    config=json.loads((bundle/'inference.json').read_text())
    config.update(policy=1247,max_tokens=512,source_kernel='flowkite/gga-goal-chain-correction-sft/1',
        policy_digest=policy['trainable_sha256'],source_notebook_sha256=sha(notebook),
        new_realtime_or_mse_heads_included=False,
        checkpoint_files_sha256={p.relative_to(bundle/'checkpoint').as_posix():sha(p) for p in (bundle/'checkpoint').rglob('*') if p.is_file()})
    dump(bundle/'inference.json',config)
    for p in bundle.rglob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    manifest={'schema':'gga-official-inference-v1','policy':1247,'training_or_games_included':False,
        'files_sha256':{p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file() and p.name!='submission-manifest.json'}}
    dump(bundle/'submission-manifest.json',manifest)
    manifest_sha=sha(bundle/'submission-manifest.json')
    upload=OUT/'upload';upload.mkdir()
    package=upload/'policy1247-submission.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(bundle))
    dump(upload/'dataset-metadata.json',{'id':DATASET,'title':'GGA Policy1247 Inference',
        'licenses':[{'name':'other'}],'description':'Private completed1247 own SFT LoRA and public inference runtime. '
        'No game assets, native labels, optimizer, training data or new untrained heads. Original licenses retained.'})
    nb=json.loads((original/'deploy/official-policy1110.ipynb').read_text())
    for c in nb['cells']:
        text=''.join(c['source']).replace(old['package_manifest_sha256'],manifest_sha).replace(old['zip_sha256'],sha(package))
        text=text.replace('1110','1247')
        text=text.replace("dataset('gga-policy1247-submission-v1')","dataset('gga-policy1247-inference-v1')")
        if c['cell_type']=='code':
            if 'START=time.time()' in text:
                text=text.replace('START=time.time()',"START=time.time()\nimport torch\nassert torch.cuda.is_available()\nassert 'RTX PRO 6000' in torch.cuda.get_device_name(0).upper()")
            compile(text,c['id'],'exec');c.update(outputs=[],execution_count=None)
        c['source']=text.splitlines(keepends=True)
    nb['cells'][0]['source']=['# Completed policy1247 official submission\n',
        'Frozen completed SFT1247, evaluated public harness, 45s relay guard, offline RTX Pro6000. '
        'Normal Save & Run is readiness only; the separate scored rerun determines the official score. '
        'New realtime/MSE training is separate and its unfinished weights are excluded.\n']
    name='official-policy1247.ipynb';dump(OUT/'deploy'/name,nb)
    km=json.loads((original/'deploy/kernel-metadata.json').read_text())
    km.update(id=KERNEL,title='GGA Policy1247 Official Guarded',code_file=name,kernel_sources=[],
        dataset_sources=[DATASET,'dannyahn/gga-loss-audit-wheels-v1','dannyahn/bitsandbytes','dannyahn/gga-perception-offline-v1'])
    dump(OUT/'deploy/kernel-metadata.json',km)
    dump(OUT/'deployment.json',{'kernel':KERNEL,'dataset':DATASET,'policy':1247,'notebook_name':name,
        'model_source':config['model_source'],'package_manifest_sha256':manifest_sha,'zip_sha256':sha(package),
        'notebook_sha256':sha(OUT/'deploy'/name),'private':True,'internet':False,'submission_filename':'submission.parquet',
        'submitted':False,'policy_digest':config['policy_digest'],'new_realtime_or_mse_heads_included':False})
    print('POLICY1247_OFFICIAL_PREPARED',json.dumps({'kernel':KERNEL,'bytes':package.stat().st_size,'manifest':manifest_sha}))


if __name__=='__main__':prepare()
