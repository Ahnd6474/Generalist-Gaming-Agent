"""Mirror frozen offline assets and prepare the resumed PPO for another account."""
import json
from pathlib import Path
import shutil
from scripts.prepare_critic_ppo import ROOT, sha, dump
from scripts.notebook_source_archive import embedded_sources


BOOTSTRAP = '''import time,os,sys,json,subprocess
from pathlib import Path
STARTUP_PHASE_FILE=Path('/kaggle/working/startup-stages.jsonl')
def note_startup_phase(phase,**details):
    row={'phase':phase,'time_unix':time.time(),'pid':os.getpid(),**details}
    with STARTUP_PHASE_FILE.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row)+'\\n');stream.flush()
    print('STARTUP_PHASE',json.dumps(row),flush=True)
note_startup_phase('notebook-enter')
'''

GPU_PROBE = '''print('TORCH_IMPORT_BEGIN',flush=True)
import torch
print('TORCH_IMPORTED',torch.__version__,flush=True)
print('CUDA_CHECK_BEGIN',flush=True)
assert torch.cuda.is_available(), 'CUDA not available'
print('CUDA_DEVICE',torch.cuda.get_device_name(0),flush=True)
assert 'RTX PRO 6000' in torch.cuda.get_device_name(0).upper()
x=torch.ones(1,device='cuda');torch.cuda.synchronize()
print('CUDA_PROBE_OK',float(x.item()),flush=True)
'''


def prepare():
    prior=ROOT/'.tools/sequential-ppo-v3';out=ROOT/'.tools/sequential-ppo-dannyahn-v1'
    if out.exists():raise FileExistsError('preserve prepared account deployment')
    d=json.loads((prior/'deployment.json').read_text())
    nb=json.loads((prior/'deploy'/d['notebook_name']).read_text());sources=embedded_sources(nb)
    source_cfg=json.loads((prior/'startup-config.json').read_text())
    datasets={
        'hyeonsoo15/gga-ui-expansion-training-v1':'dannyahn/gga-ui-expansion-training-v1',
        'hyeonsoo15/gga-ui-expansion-dependencies-v1':'dannyahn/gga-sequential-dependencies-v1',
        'hyeonsoo15/gga-model-owned-policy1212-v1':'dannyahn/gga-sequential-policy1212-v1',
        'hyeonsoo15/gga-sequential-resume1212-v1':'dannyahn/gga-sequential-resume1212-v1'}
    assets=[('dependencies',ROOT/'.tools/ui-expansion-flowkite-v1/ui-expansion-dependencies-v1.zip',
             datasets['hyeonsoo15/gga-ui-expansion-dependencies-v1'],'c4f6ba1e7a4384902bde2f0e0d2985537f52fe29bbd676f7d00a543db1b09294'),
            ('checkpoint',ROOT/'.tools/policy-owned-ppo-v1/upload/critic-ppo-input.zip',
             datasets['hyeonsoo15/gga-model-owned-policy1212-v1'],'39028dc9bfeb912d34fabe96d05793f3fa287f08cc1835f49e68303989e6b001')]
    # Use the exact validated source archive digest rather than reconstructing it.
    assets[1]=(*assets[1][:3],json.loads((ROOT/'.tools/policy-owned-ppo-v1/deployment.json').read_text())['human_archive_sha256'])
    plan=[]
    for kind,source,dataset,expected in assets:
        if sha(source)!=expected:raise ValueError('offline Input changed: '+kind)
        folder=out/('upload-'+kind);folder.mkdir(parents=True)
        shutil.copyfile(source,folder/source.name)
        dump(folder/'dataset-metadata.json',{'id':dataset,'title':'GGA Sequential '+kind.title()+' V1',
            'licenses':[{'name':'other'}],'description':'Private authorized project assets; original bytes/licenses retained. No credentials. SHA256 '+expected})
        plan.append({'asset':kind,'dataset':dataset,'directory':str(folder),'filename':source.name,'sha256':expected})
    resume_archive=Path(d['human_archive_path']);resume_dir=out/'upload-resume';resume_dir.mkdir()
    if sha(resume_archive)!=d['human_archive_sha256']:raise ValueError('resume archive changed')
    shutil.copyfile(resume_archive,resume_dir/resume_archive.name)
    dataset=datasets['hyeonsoo15/gga-sequential-resume1212-v1']
    dump(resume_dir/'dataset-metadata.json',{'id':dataset,'title':'GGA Sequential Resume1212 V1',
        'licenses':[{'name':'other'}],'description':'Private preserved1212 checkpoint and audited two-game on-policy cache. Original bytes; no credentials.'})
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        code=''.join(cell['source']);identifier=cell.get('id','cell')
        if identifier=='branch-sft-setup-1':code=BOOTSTRAP+code
        elif code.startswith('SOURCES = '):
            index=code.index('for name,content in SOURCES.items():')
            code=code[:index]+f'note_startup_phase({identifier!r})\n'+code[index:]
        else:code=f'note_startup_phase({identifier!r})\n'+code
        if identifier=='branch-sft-setup-2':
            code='''note_startup_phase('cuda-probe-start')
if not CPU_PREFLIGHT_ONLY:
    try:
        probe=subprocess.run([sys.executable,'-u','-c',__PROBE__],capture_output=True,text=True,timeout=90)
        probe_report={'returncode':probe.returncode,'stdout':probe.stdout,'stderr':probe.stderr}
        Path('/kaggle/working/cuda-startup-probe.json').write_text(json.dumps(probe_report,indent=2))
        print(probe.stdout,flush=True);print(probe.stderr,flush=True)
        note_startup_phase('cuda-probe-complete',returncode=probe.returncode)
        assert probe.returncode==0,'CUDA startup probe failed; inspect cuda-startup-probe.json'
    except subprocess.TimeoutExpired as error:
        note_startup_phase('cuda-probe-timeout')
        output=lambda value:value.decode('utf-8','replace') if isinstance(value,bytes) else value
        Path('/kaggle/working/cuda-startup-probe.json').write_text(json.dumps({'timeout_s':90,'stdout':output(error.stdout),'stderr':output(error.stderr)}))
        raise RuntimeError('torch/CUDA startup exceeded90 seconds') from error
'''.replace('__PROBE__',repr(GPU_PROBE))+code
        code+=f'\nnote_startup_phase({(identifier+":complete")!r})\n'
        compile(code,identifier,'exec');cell.update(source=code.splitlines(keepends=True),outputs=[],execution_count=None)
    if embedded_sources(nb)!=sources:raise ValueError('account migration changed the policy/harness sources')
    nb['cells'][0]['source']=['# 전체 게임 MC PPO · dannyahn 재개\n',
        '정책1212·기준4판·수집2판을 그대로 재사용한다. 37게임 전체 수집 후 전체 유효 호출로 PPO2epoch,3라운드. '
        '초기 단계 기록과90초 torch/CUDA probe를 추가한다. RTX Pro6000·Internet OFF.\n']
    dump(out/'deploy'/d['notebook_name'],nb)
    shutil.copyfile(out/'deploy'/d['notebook_name'],ROOT/'kaggle'/d['notebook_name'])
    metadata=json.loads((prior/'deploy/kernel-metadata.json').read_text())
    metadata.update(id='dannyahn/gga-sequential-all-game-mc-ppo',title='GGA Sequential All Game MC PPO')
    metadata['dataset_sources']=[datasets[name] for name in metadata['dataset_sources']]
    dump(out/'deploy/kernel-metadata.json',metadata)
    shutil.copytree(prior/'isolated-controller',out/'isolated-controller')
    dump(out/'startup-config.json',source_cfg)
    d.update(profile='dannyahn',kernel=metadata['id'],dataset=dataset,
        human_archive_path=str(resume_dir/resume_archive.name),upload_directory=str(resume_dir),
        required_datasets=metadata['dataset_sources'],notebook_sha256=sha(out/'deploy'/d['notebook_name']),
        prepared_only=True,source_failure_preserved=str(prior),startup_probe_timeout_seconds=90,
        account_changed_only=True,policy_and_cache_unchanged=True)
    for key in ['expected_prior_version','submitted_at','submitted_url','submitted_version','remote_status','recovery_summary']:
        d.pop(key,None)
    d['expected_version']=1
    dump(out/'deployment.json',d);dump(out/'offline-upload-plan.json',plan)
    print('DANNYAHN_SEQUENTIAL_PREPARED',len(sources),'unchanged policy modules; two cases and four controls reused')


def upload():
    from scripts.kaggle_identity import api_for
    out=ROOT/'.tools/sequential-ppo-dannyahn-v1';api=api_for('dannyahn')
    for plan in json.loads((out/'offline-upload-plan.json').read_text()):
        receipt=out/(plan['asset']+'-upload.json');intent=out/(plan['asset']+'-upload-intent.json')
        if receipt.exists():continue
        if intent.exists():raise RuntimeError('ambiguous prior upload; inspect before retry')
        if sha(Path(plan['directory'])/plan['filename'])!=plan['sha256']:raise ValueError('upload asset changed')
        dump(intent,plan)
        result=api.dataset_create_new(plan['directory'],public=False,quiet=True,convert_to_csv=False)
        if getattr(result,'error',None):raise RuntimeError(result.error)
        dump(receipt,{'dataset':plan['dataset'],'url':result.url,'sha256':plan['sha256'],'private':True})
        print('ACCOUNT_ASSET_UPLOADED',plan['asset'],result.url,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--upload-assets',action='store_true');args=parser.parse_args()
    if args.upload_assets:upload()
    else:prepare()
