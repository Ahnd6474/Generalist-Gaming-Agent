"""Build a private, offline inference notebook for policy1110; never submits."""
import argparse
import ast
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path
from scripts.build_game_pipeline import ROOT,sha
sys.path.insert(0,str(ROOT/'kaggle'))
from pipeline_common import dump
from grounded_budget import verify_checkpoint

CONTROLLERS=['agent_runtime.py','skill_runtime.py','scene_tools.py','goal_skills.py','ui_grounding.py',
    'action_audit.py','decision_guard.py','context_budget.py','context_feedback.py','context_interventions.py',
    'structured_actions.py','eval_inference.py','frozen_policy.py','offline_ocr.py','offline_dependencies.py']
RUNTIME_AGENTS=['grounded_tool_agent.py','tool_namespace.py','tool_agent.py','motor_agent.py','behavior_feedback.py']


def prepare(out,reuse_package=None):
    out=out.resolve()
    if not out.is_relative_to(ROOT) or (out/'deploy').exists():raise ValueError('new project deployment required')
    published=ROOT/'.tools/grounded-budget-v4/published/gga-grounded-budget-continuation.ipynb'
    old=json.loads(published.read_text(encoding='utf-8'))
    sources=ast.literal_eval(ast.parse(''.join(old['cells'][3]['source'])).body[0].value)
    checkpoint=ROOT/'.tools/grounded-budget-v4/output/gga-grounded-budget-results/checkpoints/sft-final'
    assert verify_checkpoint(checkpoint)['policy_version']==1110
    runtime=ROOT/'.tools/context-budget-v5/runtime'
    proof=json.loads((runtime/'runtime-manifest.json').read_text())
    bundle=out/'bundle';bundle.mkdir(parents=True,exist_ok=True)
    for name in CONTROLLERS:(bundle/name).write_text(sources[name],encoding='utf-8')
    shutil.copyfile(ROOT/'kaggle/official_agent.py',bundle/'official_agent.py')
    for package in ['training','submission']:
        (bundle/package).mkdir(exist_ok=True)
        (bundle/package/'__init__.py').write_text('"""Inference runtime only; no registry or privileged readers."""\n')
    for name in RUNTIME_AGENTS:
        path=runtime/'training'/name
        assert sha(path)==proof['files_sha256']['training/'+name]
        shutil.copyfile(path,bundle/'training'/name)
    pointer=runtime/'training/point_head.py'
    assert sha(pointer)==proof['files_sha256']['training/point_head.py']
    tree=ast.parse(pointer.read_text(encoding='utf-8'))
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='pointer_slots')
    (bundle/'training/point_head.py').write_text(ast.unparse(function)+'\n',encoding='utf-8')
    for path in (runtime/'submission').glob('*.py'):
        if path.name in {'agent.py','trained_agent.py','flat_agent.py','graph_agent.py','tool_entrypoint.py',
            'grounded_tool_entrypoint.py','tool_namespace_entrypoint.py','delegating_agent.py'}:continue
        assert sha(path)==proof['files_sha256']['submission/'+path.name]
        shutil.copyfile(path,bundle/'submission'/path.name)
    for name in ['policy.json','adapter/adapter_config.json','adapter/adapter_model.safetensors','adapter/README.md']:
        target=bundle/'checkpoint'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(checkpoint/name,target)
    config={'policy':1110,'model_source':'qwen-lm/qwen-3-vl/Transformers/4b-thinking/1',
        'temperature':.6,'max_pixels':65536,'max_context':8192,
        'official_request_budget_s':45,
        'checkpoint_files_sha256':{p.relative_to(bundle/'checkpoint').as_posix():sha(p) for p in (bundle/'checkpoint').rglob('*') if p.is_file()},
        'source_kernel':'dannyahn/gga-grounded-budget-continuation/1','optimizer_loaded':False,
        'perception_manifest_sha256':'f90a1d716be4275f5d97f4eda25ebf3bddb802e43ce6ca266f2cba3ba0015007'}
    dump(bundle/'inference.json',config)
    rows=json.loads((checkpoint.parents[1]/'correction-train.json').read_text())
    probes=[next(row['request'] for row in rows if row['role']==role) for role in ['main','skill']]
    dump(bundle/'public-probes.json',probes)
    dump(bundle/'submission-manifest.json',{'schema':'gga-official-inference-v1','policy':1110,
        'files_sha256':{p.relative_to(bundle).as_posix():sha(p) for p in bundle.rglob('*') if p.is_file()},
        'training_or_games_included':False})
    manifest_sha=sha(bundle/'submission-manifest.json')
    upload=out/'upload';upload.mkdir(exist_ok=True)
    with zipfile.ZipFile(upload/'policy1110-submission.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for path in bundle.rglob('*'):
            if path.is_file():archive.write(path,path.relative_to(bundle))
    if reuse_package:
        with zipfile.ZipFile(reuse_package) as archive:
            if hashlib.sha256(archive.read('submission-manifest.json')).hexdigest()!=manifest_sha:
                raise ValueError('existing package differs from prepared policy/code')
            for name,expected in json.loads(archive.read('submission-manifest.json'))['files_sha256'].items():
                if hashlib.sha256(archive.read(name)).hexdigest()!=expected:raise ValueError('existing package corrupt')
        shutil.copyfile(reuse_package,upload/'policy1110-submission.zip')
    dump(upload/'dataset-metadata.json',{'id':'dannyahn/gga-policy1110-submission-v1',
        'title':'GGA Policy1110 Inference','licenses':[{'name':'other'}],
        'description':'Private own policy1110 LoRA and public-observation inference runtime. '
        'Qwen base model is a separate original model source. Original licenses remain applicable.'})
    setup=f'''import os,sys,time,json,hashlib,subprocess,zipfile
from pathlib import Path
START=time.time()
INPUT_ROOT=Path('/kaggle/input');WORK=Path('/kaggle/working');CONTROL=WORK/'gga1110'
def dataset(name):
    candidates=[INPUT_ROOT/'datasets/dannyahn'/name,INPUT_ROOT/name]
    matches=[path for path in candidates if path.is_dir()]
    assert len(matches)==1,(name,matches)
    return matches[0]
PACKAGE_INPUT=dataset('gga-policy1110-submission-v1')
WHEEL_INPUT=dataset('gga-loss-audit-wheels-v1')
BNB_INPUT=dataset('bitsandbytes')
PERCEPTION_INPUT=dataset('gga-perception-offline-v1')
os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PIP_NO_INDEX='1',
    USE_TF='0',USE_FLAX='0',USE_HUB_KERNELS='0',WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1',
    TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
manifests=[p for p in PACKAGE_INPUT.rglob('submission-manifest.json') if sha(p)=='{manifest_sha}']
if not manifests:
    archives=[p for p in PACKAGE_INPUT.rglob('policy1110-submission.zip') if sha(p)=='{sha(upload/'policy1110-submission.zip')}']
    assert len(archives)==1,'connect policy1110 inference Dataset'
    CONTROL.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        assert sum(i.file_size for i in archive.infolist())<150*1024**2
        for name in archive.namelist():assert (CONTROL/name).resolve().is_relative_to(CONTROL.resolve())
        archive.extractall(CONTROL)
    manifests=[CONTROL/'submission-manifest.json']
assert len(manifests)==1 and sha(manifests[0])=='{manifest_sha}'
PACKAGE=manifests[0].parent
proof=json.loads(manifests[0].read_text());assert proof['policy']==1110
for name,expected in proof['files_sha256'].items():
    path=(PACKAGE/name).resolve()
    assert path.is_relative_to(PACKAGE.resolve()) and sha(path)==expected,name
sys.path.insert(0,str(PACKAGE))
os.environ['GGA_AGENT_PACKAGE']=str(PACKAGE)
MODEL_DIR=INPUT_ROOT/'models/qwen-lm/qwen-3-vl/transformers/4b-thinking/1'
assert (MODEL_DIR/'config.json').is_file()
assert json.loads((MODEL_DIR/'config.json').read_text())['model_type']=='qwen3_vl'
os.environ['GGA_MODEL_DIR']=str(MODEL_DIR)
print('OFFICIAL_INPUTS_VERIFIED',1110,proof['schema'],flush=True)
'''
    package_setup=''.join(old['cells'][2]['source']).replace("INPUT_ROOT.rglob(item['filename'])","WHEEL_INPUT.rglob(item['filename'])")
    json_setup=''.join(old['cells'][4]['source'])
    # Exact training dependency spec, without browser/game/runtime installers.
    assignments={node.targets[0].id:node.value for node in ast.parse(''.join(old['cells'][5]['source'])).body
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)}
    bnb_spec=next(ast.literal_eval(value) for name,value in assignments.items() if name=='BNB_WHEEL')
    final=f'''from offline_dependencies import install_bitsandbytes_from_input
install_bitsandbytes_from_input(BNB_INPUT,{bnb_spec!r})
from offline_ocr import prepare_input
bundle,site=prepare_input(PERCEPTION_INPUT,WORK/'gga1110-perception',manifest_sha256='{config['perception_manifest_sha256']}')
os.environ['GGA_OCR_BUNDLE']=str(bundle);os.environ['GGA_OCR_SITE']=str(site)
print('OFFICIAL_PHASE','dependencies ready',time.time()-START,flush=True)
roots=[INPUT_ROOT/'competitions/generalist-gaming-agent',INPUT_ROOT/'generalist-gaming-agent']
servers=[p/'kaggle_evaluation/gga/gga_inference_server.py' for p in roots if (p/'kaggle_evaluation/gga/gga_inference_server.py').is_file()]
assert len(servers)==1,servers
OFFICIAL_ROOT=servers[0].parents[2]
os.environ['GGA_ROOT']=str(OFFICIAL_ROOT)
sys.path.insert(0,str(OFFICIAL_ROOT))
(WORK/'agent.py').write_text('from official_agent import Agent\\n')
from kaggle_evaluation.gga import gga_inference_server as official
print('OFFICIAL_PHASE','server imported',time.time()-START,flush=True)
assert official.API_VERSION=='1.3'
server=official.GGAInferenceServer()
probes=json.loads((PACKAGE/'public-probes.json').read_text())
diagnostic=official._agent.preflight(probes)
(WORK/'readiness.json').write_text(json.dumps({{'policy':1110,'probe_responses':diagnostic,
    'startup_seconds':time.time()-START,'package_manifest_sha256':'{manifest_sha}',
    'official_protocol':official.API_VERSION,'request_budget_s':45,'training':False}},indent=2))
print('OFFICIAL_PREFLIGHT_PASSED',diagnostic,'startup_seconds',round(time.time()-START,1),flush=True)
assert time.time()-START<850,'startup exceeds safe official15min budget'
try:
    server.run()
finally:
    worker=getattr(official._agent,'ocr_worker',None)
    if worker:worker.close()
'''
    cells=[]
    for index,code in enumerate([setup,package_setup,json_setup,final]):
        compile(code,'official cell'+str(index),'exec')
        cells.append({'id':'official-'+str(index),'cell_type':'code','metadata':{},'execution_count':None,
            'outputs':[],'source':code.splitlines(keepends=True)})
    notebook={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
        'cells':[{'id':'official-info','cell_type':'markdown','metadata':{},'source':[
            '# Policy1110 official competition submission\n',
            'Frozen Qwen3-VL-4B-Thinking + own SFT1110 LoRA, Internet OFF, RTX Pro6000. '
            'Unmodified official inference server and protocol; no training/game assets/score readers. '
            'Save & Run emits the official placeholder; actual scores require competition submission and its scored rerun.\n']},*cells]}
    deploy=out/'deploy';dump(deploy/'official-policy1110.ipynb',notebook)
    dump(ROOT/'kaggle/official_policy1110.ipynb',notebook)
    meta=json.loads((ROOT/'config/branch_kaggle.json').read_text())
    meta.update(id='dannyahn/gga-policy1110-official',title='GGA Policy1110 Official',code_file='official-policy1110.ipynb',
        dataset_sources=['dannyahn/gga-policy1110-submission-v1','dannyahn/gga-loss-audit-wheels-v1',
            'dannyahn/bitsandbytes','dannyahn/gga-perception-offline-v1'])
    dump(deploy/'kernel-metadata.json',meta)
    dump(out/'deployment.json',{'kernel':meta['id'],'policy':1110,'model_source':config['model_source'],
        'package_manifest_sha256':manifest_sha,'zip_sha256':sha(upload/'policy1110-submission.zip'),
        'notebook_sha256':sha(deploy/'official-policy1110.ipynb'),'private':True,'internet':False,
        'submission_filename':'submission.parquet','submitted':False})
    print('OFFICIAL_SUBMISSION_PREPARED',deploy,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'.tools/official-submission-v4')
    parser.add_argument('--reuse-package',type=Path);args=parser.parse_args()
    prepare(args.out,args.reuse_package)
