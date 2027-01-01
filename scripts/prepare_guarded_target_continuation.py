"""Extend the unupdated98-case round using its pinned Kaggle Output as Input."""
import copy,hashlib,json,shutil,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_critic_ppo import dump,sha
from scripts.notebook_source_archive import embedded_sources,pack
OUT=ROOT/'.tools/guarded-target-continuation-v1';PRIOR=ROOT/'.tools/guarded-outcome-ppo-v1'


def prepare(*,training_revision=False):
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted continuation is immutable')
    old=json.loads((PRIOR/'deployment.json').read_text());cfg=copy.deepcopy(old['config'])
    root=PRIOR/'output';state=json.loads((root/'sequential-state.json').read_text())
    cache=json.loads((root/'round-buffers/round-0000/manifest.json').read_text())
    if state['status']!='paused' or state['round'] or state['optimizer_steps'] or len(cache['entries'])!=98:raise ValueError('wrong source stage')
    checkpoint=root/state['checkpoint'];cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for n,digest in cert['files_sha256'].items():
        if sha(checkpoint/n)!=digest:raise ValueError('checkpoint recovery mismatch: '+n)
    stage=OUT/'input';stage.mkdir(exist_ok=True,parents=True)
    shutil.copytree(checkpoint,stage/'checkpoint',dirs_exist_ok=True)
    for name in ['baseline-prefix.json','level-replay-initial.json','collection-provenance.json']:
        shutil.copyfile(PRIOR/'input'/name,stage/name)
    nb=json.loads((PRIOR/'deploy'/old['notebook_name']).read_text());sources=embedded_sources(nb)
    for n,s in sources.items():
        if hashlib.sha256(s.encode()).hexdigest()!=old['source_files_sha256'][n]:raise ValueError('original source mismatch: '+n)
    revised=['guarded_outcome_cycle.py','guarded_buffer_resume.py']
    if training_revision:revised+=['clipped_call_ppo.py','synchronous_ppo.py','batch_stability.py']
    unchanged={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items() if n not in revised}
    for n in revised:sources[n]=(ROOT/'kaggle'/n).read_text(encoding='utf8')
    max_id=-1
    with zipfile.ZipFile(root/'training-audit.zip') as z:
        if z.testzip():raise ValueError('original audit CRC failed')
        for n in z.namelist():
            if n.endswith('call-value-credit.json') and n.startswith('round-0-'):
                v=json.loads(z.read(n));max_id=max(max_id,max(c['sample_id'] for c in v['calls']))
    manifest={'schema':'gga-unupdated-buffer-extension-v1','identity':state['identity'],'inherited_cases':98,'additional_target_cases':24,
        'maximum_sample_id':max_id,'sequence_sha256':sha(root/'sequential-state.json'),
        'buffer_manifest_sha256':sha(root/'round-buffers/round-0000/manifest.json'),'unchanged_sources_sha256':unchanged,
        'audit_zip_sha256':sha(root/'training-audit.zip'),
        'prior_kernel':'hyeonsoo15/gga-guarded-outcome-ppo','prior_version':1,
        'checkpoint_files_verified':len(cert['files_sha256']),'no_optimizer_update_in_source':True}
    if training_revision:
        manifest['additional_target_cases']=0
        manifest['training_revision']={'success_counts_block_updates':False,'effective_batches_per_epoch':1,'batch_diagnostics':True}
        manifest['training_sources_sha256']={n:hashlib.sha256(sources[n].encode()).hexdigest() for n in revised}
        cfg.update(effective_batches_per_epoch=1,batch_diagnostics=True)
    else:cfg['success_collection']['extra_episodes_per_game']['general_target_v1']=30
    dump(stage/'continuation-manifest.json',manifest)
    cfg.update(restore_initial_critic=True,resume_optimizer=True,continuation_manifest_sha256=sha(stage/'continuation-manifest.json'))
    input_manifest={'schema':'gga-critic-ppo-input-v1','policy':200420,'policy_digest':state['identity']['weights_sha256'],
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='critic-input-manifest.json'}}
    dump(stage/'critic-input-manifest.json',input_manifest);cfg['critic_input_sha256']=sha(stage/'critic-input-manifest.json')
    dataset='hyeonsoo15/gga-full-buffer-ppo-v1' if training_revision else 'hyeonsoo15/gga-guarded-target-continuation-v1'
    kernel='hyeonsoo15/gga-full-buffer-ppo' if training_revision else 'hyeonsoo15/gga-guarded-target-continuation'
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'critic-ppo-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Full Buffer PPO V1' if training_revision else 'GGA Guarded Target Continuation V1','licenses':[{'name':'other'}],
        'description':'Private unchanged200420 checkpoint and pinned migration metadata.98 factual trials stay in the original connected notebook Output.'})
    for c in nb['cells']:
        code=''.join(c.get('source',[]));cid=c.get('id')
        if code.startswith('SOURCES = '):
            tail=code[code.index('for name,content in SOURCES.items():'):];c['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
        elif cid=='branch-sft-setup-1':
            code=code.replace("INPUT_ROOT = Path('/kaggle/input')","INPUT_ROOT = Path('/kaggle/input/datasets')")
            c['source']=code.splitlines(keepends=True)
        elif cid=='branch-sft-config':
            start=code.index('from multigame_data import unpack');tail=code[start:]
            tail=tail[:tail.index("print('CALL_PPO_INPUT_READY'")]
            injection='''
prior_spec=json.loads((CRITIC_INPUT/'continuation-manifest.json').read_text())
prior_states=[p for p in Path('/kaggle/input').rglob('sequential-state.json') if sha(p)==prior_spec['sequence_sha256']]
assert len(prior_states)==1,'Attach the pinned prior notebook Output'
os.environ['GGA_PRIOR_OUTPUT_ROOT']=str(prior_states[0].parent)
'''
            tail=tail.replace("CONFIG=CONTROL/'outcome-ppo.json'",injection+"CONFIG=CONTROL/'outcome-ppo.json'")
            facts={'policy':200420,'inherited_cases':98,'new_Target_trials':manifest['additional_target_cases'],
                'cases_per_round':98+manifest['additional_target_cases'],'success_counts_block_updates':False if training_revision else True}
            c['source']=('CFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\n'+tail+
                'print("CALL_PPO_INPUT_READY",'+repr(facts)+',flush=True)\n').splitlines(keepends=True)
        if c['cell_type']=='code':compile(''.join(c['source']),cid or 'cell','exec');c.update(outputs=[],execution_count=None)
    nb['cells'][0]['source']=['# Target continuation with exact98-case PPO buffer reuse\n',
        'Unchanged policy200420, critic, reward and recorded probabilities. Append24 fresh model-owned Target trials; keep all failures. '
        'Success quota remains2 distinct seeds per focus game.37games per update, same3-seed evaluation. Prior notebook Output is verified before reuse.\n']
    if training_revision:nb['cells'][0]['source']=['# Full-buffer PPO and independent-seed gradient diagnostics\n',
        'Reuse all98 factual episodes at unchanged policy200420. No success-count admission rule. '
        'One full37-game accumulated update per round; measure raw gradient variance and disjoint-seed direction before clipping. '
        'All failures retained. Same3-seed,4-game evaluation. No additional collection before the first update.\n']
    name='full_buffer_ppo.ipynb' if training_revision else 'guarded_target_continuation.ipynb'
    dump(OUT/'deploy'/name,pack(nb));shutil.copyfile(OUT/'deploy'/name,ROOT/'kaggle'/name)
    meta=json.loads((PRIOR/'deploy/kernel-metadata.json').read_text());meta.update(id=kernel,title='GGA Full Buffer PPO' if training_revision else 'GGA Guarded Target Continuation',code_file=name,
        dataset_sources=['hyeonsoo15/gga-ui-expansion-training-v1','hyeonsoo15/gga-ui-expansion-dependencies-v1',dataset],
        kernel_sources=['hyeonsoo15/gga-guarded-outcome-ppo'])
    dump(OUT/'deploy/kernel-metadata.json',meta)
    for n,s in sources.items():
        p=OUT/'isolated-controller'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf8',newline='\n')
    local={**cfg,'runtime':str(ROOT/'.tools/ui-expansion-training-v1/game-runtime'),'critic_input':str(stage),
        'initial_checkpoint':str(stage/'checkpoint'),'retention_data':str(ROOT/'.tools/ui-expansion-training-v1/data')}
    dump(OUT/'startup-config.json',local)
    dump(OUT/'deployment.json',dict(kernel=kernel,dataset=dataset,notebook_name=name,config=cfg,profile='hyeonsoo15',
        notebook_sha256=sha(OUT/'deploy'/name),upload_directory=str(upload),human_archive_path=str(archive),human_archive_sha256=sha(archive),
        human_manifest_sha256=cfg['critic_input_sha256'],source_files_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},
        validate_embedded_sources=True,result_prefix='gga-guarded-ppo-results/',ppo_enabled=True,initial_policy=200420,
        required_datasets=meta['dataset_sources'],prepared_only=True,execution_mode='all_game_rounds',startup_worker='guarded_outcome_cycle.py'))
    deployment=json.loads((OUT/'deployment.json').read_text());deployment['prior_output_directory']=str(root)
    dump(OUT/'deployment.json',deployment)
    print('GUARDED_TARGET_CONTINUATION_PREPARED',{'archive_bytes':archive.stat().st_size,'inherited_payloads':98,
        'preserved_successes':state['success_gate']['games'],'maximum_sample_id':max_id},flush=True)


if __name__=='__main__':prepare()
