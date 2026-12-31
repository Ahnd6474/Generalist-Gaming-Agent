"""Freeze stopped-run recovery, balanced curriculum and model-only branch SFT."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from human_play.paths import ROOT
from scripts.prepare_critic_ppo import dump,sha
from scripts.notebook_source_archive import embedded_sources,pack

OUT=ROOT/'.tools/balanced-chain-sft-v1'
PRIOR=ROOT/'.tools/novel-skill-sft-v1'
STOPPED=ROOT/'.tools/novel-skill-long-v1/preserved'


def model_progress(folder):
    from scripts.kaggle_identity import api_for
    from scripts.fetch_ui_training_result import fetch
    rows=[];api=api_for('dannyahn')
    with zipfile.ZipFile(PRIOR/'output/training-audit.zip') as z:
        for game,seed in [('asteroid_capitalist',9515001),('asteroid_capitalist',9515003),('general_target_v1',9515001)]:
            episode=f'novel-{game}-{seed}'
            rs=[json.loads(l) for l in z.read(episode+'/transitions.jsonl').decode().splitlines()]
            for t in rs:
                if len(rows)>=24:break
                before=t['reading_before'];after=t['reading_after']
                av=after.get('details',{}).get('hits') if game=='general_target_v1' else after.get('value')
                bv=before.get('details',{}).get('hits') if game=='general_target_v1' else before.get('value')
                if not after.get('metric_valid') or not isinstance(av,(int,float)) or av<=max(0,bv or 0):continue
                if not t.get('execution',{}).get('ok') or not t['action'].get('meta',{}).get('model_action_audit',{}).get('unchanged'):continue
                calls=[c for c in t['calls'] if c['role']=='main']
                if not calls:continue
                c=calls[-1];target=json.loads(c['response']['choices'][0]['message']['content'])
                if target.get('name') not in ['sequence','hold_pointer','click','input_program']:continue
                messages=copy.deepcopy(c['messages']);images=iter(c['images'])
                for message in messages:
                    if message['role']!='user':continue
                    parts=[]
                    for i,chunk in enumerate(message['content'].split('<image>')):
                        if i:
                            ref=next(images);dst=folder/ref
                            if not dst.exists():fetch(api,'dannyahn',1,episode+'/'+ref,dst,Path(ref).stem,
                                slug='gga-novel-region-skill-sft',prefix='gga-novel-skill-results/')
                            parts.append({'type':'image','path':ref})
                        if chunk:parts.append({'type':'text','text':chunk})
                    message['content']=parts
                rows.append({'id':hashlib.sha256(f'{episode}:{c["sample_id"]}'.encode()).hexdigest(),
                    'game':game,'seed':seed,'role':'main','kind':'observed-model-native-progress','messages':messages,
                    'target':target,'response_schema':c['response_schema'],'request_metadata':{'agent_role':'main'},'interaction_harness':True,
                    'source_weight':1.,'phase':'progress','origin':'verified-model-progress','ppo_eligible':False,
                    'proof':{'source_policy':200300,'source_episode':episode,'source_step':t['step'],
                        'native_before':bv,'native_after':av,'future_results_in_prompt':False,
                        'individual_call_causality_claimed':False,'former_diagnostic_seed_now_training_only':True}})
    dump(folder/'rows.json',rows)
    dump(folder/'manifest.json',{'recipe':'local-native-input-v2','files_sha256':{p.relative_to(folder).as_posix():sha(p) for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'}})
    return len(rows)


def prepare():
    if (OUT/'launch-intent.json').exists():raise ValueError('submitted artifacts are immutable')
    recovery=json.loads((STOPPED/'backup.json').read_text())
    if recovery['status']['status']!='CANCEL_ACKNOWLEDGED' or not all(all(d.values()) for d in recovery['checkpoint_file_checks'].values()):raise ValueError('stopped checkpoint recovery required')
    prior=json.loads((PRIOR/'deployment.json').read_text());cfg=copy.deepcopy(prior['config'])
    import sys
    sys.path.insert(0,str(ROOT/'kaggle'))
    from repair_learning_data import selection_score
    scores={};choices={200300:PRIOR/'output/checkpoints/novel-final',200900:STOPPED/'output/checkpoints/long-0600',201500:STOPPED/'output/checkpoints/long-1200'}
    for policy,name in [(200300,'baseline'),(200900,'step0600'),(201500,'step1200')]:
        p=STOPPED/'output'/(name+'.json')
        if p.exists():
            rows=json.loads(p.read_text())
            if len(rows)==12:scores[policy]=selection_score(rows,cfg['sequential_eval_games'],cfg['repair_eval_seeds'])
    selected=max(scores,key=lambda p:(scores[p]['selection_value'],-p));source=choices[selected]
    stage=OUT/'input';stage.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,stage/'checkpoint',dirs_exist_ok=True)
    for folder in ['novel','retention-holdout']:shutil.copytree(PRIOR/'input'/folder,stage/folder,dirs_exist_ok=True)
    shutil.copytree(ROOT/'human_play/sft/repair-curriculum-v5',stage/'human',dirs_exist_ok=True)
    modelroot=stage/'model-progress';modelroot.mkdir(exist_ok=True)
    ready=(modelroot/'manifest.json').exists() and json.loads((modelroot/'manifest.json').read_text()).get('recipe')=='local-native-input-v2'
    model_count=model_progress(modelroot) if not ready else len(json.loads((modelroot/'rows.json').read_text()))
    dump(stage/'model-selection.json',{'selected_policy':selected,'complete_panel_scores':scores,'incomplete1200_cases':len(json.loads((STOPPED/'output/step1200.json').read_text())) if (STOPPED/'output/step1200.json').exists() else 0,
        'latest201500_checkpoint_preserved_separately':True,'rule':'equal native game score + 0.02 start rate, completed panels only'})
    meta=json.loads((source/'policy.json').read_text())
    cfg.update(initial_policy=selected,selected_policy=selected,initial_trainable_sha256=meta['trainable_sha256'],
        max_seconds=13500,chain_sft_steps=250,repair_sft_lr=1e-6,minibatch_calls_per_rank=10,
        sampling_seed=9843001,collection_seed=9841000,collection_seconds=7200,
        collection_optimization={'training_clock_rate':3,'fast_clock_verified_games':[]},
        collection_games=['general_tower_v2','general_memory_v1','general_target_v1','asteroid_capitalist'],
        collection_seconds_by_game={'general_tower_v2':120,'general_memory_v1':75,'general_target_v1':60,'asteroid_capitalist':70},
        suffix_seconds_by_game={'general_tower_v2':50,'general_memory_v1':30,'general_target_v1':20,'asteroid_capitalist':30},
        repair_eval_seeds=[9845001,9845002,9845003],eval_seeds=[9845001,9845002,9845003],sequential_eval_sampling_seed=9847000,
        chain_branch={'candidates':4,'suffix_repeats':2,'nodes_per_episode':2,'main_only':True,'horizon_steps':800,
            'horizon_seconds':30,'step_frames':4,'train_seconds':75,'call_frames':20,'cost_cap':0.,'min_margin':1e-4,
            'settle_rendering':True,'initial_settle_frames':4,'min_failure_priority':60,'min_node_gap_frames':120,
            'startup_bonus':0.,
            'discount_per_second':1.,'failure_sampling':True,'inference_only_suffix':True,'final_outcome_only':True},ppo_enabled=False)
    cfg.pop('novel_sft_steps',None)
    dump(stage/'novel-input-manifest.json',{'schema':'gga-balanced-chain-input-v1','source_policy':selected,
        'files_sha256':{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and p.name!='novel-input-manifest.json'}})
    upload=OUT/'upload';upload.mkdir(exist_ok=True);archive=upload/'novel-skill-input.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in stage.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(stage).as_posix())
    dataset='dannyahn/gga-balanced-chain-input-v1';kernel='dannyahn/gga-balanced-main-chain-sft'
    dump(upload/'dataset-metadata.json',{'id':dataset,'title':'GGA Balanced Main Chain Input V1','licenses':[{'name':'other'}],
        'description':'Verified stopped-run recovery, selected checkpoint, public human/main progress and native retention. Model-authored paired continuations supply new correction labels; PPO disabled.'})
    nb=json.loads((PRIOR/'deploy'/prior['notebook_name']).read_text());sources=embedded_sources(nb)
    for name in ['chain_sft_data.py','chain_sft_cycle.py','model_candidates.py','failure_sampling.py','branch_rollout.py','branch_timing.py',
                 'tower_environment.py','tower_wave_data.py','critic_gameplay.py']:
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    cell=next(c for c in nb['cells'] if ''.join(c.get('source',[])).startswith('SOURCES = '));text=''.join(cell['source']);tail=text[text.index('for name,content in SOURCES.items():'):]
    cell['source']=('SOURCES = '+repr(sources)+'\n'+tail).splitlines(keepends=True)
    nb['cells'][0]['source']=['# Balanced main-chain correction SFT\n','Fresh model-authored four-candidate paired suffixes; 40% corrections /40% verified main progress /20% retention. PPO OFF.\n']
    for cell in nb['cells']:
        code=''.join(cell.get('source',[]))
        if cell.get('id')=='branch-sft-setup-1':cell['source']=code.replace('gga-novel-skill-results','gga-chain-sft-results').replace('14400','13500').splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-config':
            tail=code[code.index('from multigame_data import unpack'):]
            tail=tail.replace("retention_holdout=str(NEW_INPUT/'retention-holdout'),","retention_holdout=str(NEW_INPUT/'retention-holdout'),human_data=str(NEW_INPUT/'human'),model_progress=str(NEW_INPUT/'model-progress'),")
            tail=tail.replace('SESSION_START+14400','SESSION_START+13500').replace("CONTROL/'novel-skill.json'","CONTROL/'chain-sft.json'")
            cell['source']=('note_startup_phase("chain-sft-config")\nCFG='+repr(cfg)+'\nARCHIVE_SHA='+repr(sha(archive))+'\nMARKER_SHA='+repr(sha(stage/'novel-input-manifest.json'))+'\n'+tail).splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-smoke':cell['source']=code.replace('novel_skill_cycle.py','chain_sft_cycle.py').replace("WORK/'novel-startup-check'","WORK/'chain-startup-check'").splitlines(keepends=True)
        elif cell.get('id')=='branch-sft-run':cell['source']=code.replace('novel_skill_cycle.py','chain_sft_cycle.py').splitlines(keepends=True)
        elif cell['cell_type']=='markdown' and cell is not nb['cells'][0]:cell['source']=['Balanced progress → fresh baseline → model-authored candidates and paired replay → gated SFT → same-seed actual gameplay. PPO OFF.\n']
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell.get('id','cell'),'exec');cell.update(outputs=[],execution_count=None)
    nb=pack(nb);notebook='balanced_chain_sft.ipynb';dump(OUT/'deploy'/notebook,nb);shutil.copyfile(OUT/'deploy'/notebook,ROOT/'kaggle'/notebook)
    metadata=json.loads((PRIOR/'deploy/kernel-metadata.json').read_text());metadata.update(id=kernel,title='GGA Balanced Main Chain SFT',code_file=notebook,
        dataset_sources=['dannyahn/gga-ui-expansion-training-v1','dannyahn/gga-sequential-dependencies-v1',dataset]);dump(OUT/'deploy/kernel-metadata.json',metadata)
    for name,content in sources.items():
        p=OUT/'isolated-controller'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content,encoding='utf-8',newline='\n')
    local=json.loads((PRIOR/'startup-config.json').read_text());local.update(cfg)
    local.update(initial_checkpoint=str(stage/'checkpoint'),critic_input=str(stage),novel_data=str(stage/'novel'),retention_holdout=str(stage/'retention-holdout'),
        human_data=str(stage/'human'),model_progress=str(stage/'model-progress'));dump(OUT/'startup-config.json',local)
    dump(OUT/'deployment.json',{'kernel':kernel,'dataset':dataset,'notebook_name':notebook,'config':cfg,'profile':'dannyahn','initial_policy':selected,
        'notebook_sha256':sha(OUT/'deploy'/notebook),'human_archive_path':str(archive),'human_archive_sha256':sha(archive),'upload_directory':str(upload),'ppo_enabled':False,
        'source_files_sha256':{n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},'required_datasets':metadata['dataset_sources'],
        'output_prefix':'gga-chain-sft-results/','final_checkpoints':['chain-final'],
        'result_names':['status.json','startup-check.json','actual-processor-preflight.json','training-clock-parity.json','baseline.json','after.json','correction-train.json','correction-validation.json',
            'collection-reports.json','data-quality.json','validation-baseline.json','validation-collected-baseline.json','validation-after.json','training-chain.json','comparison.json','latest.json','training-audit.zip'],
        'prepared_only':True})
    print('BALANCED_CHAIN_PREPARED','policy',selected,'model_progress',model_count,'bytes',archive.stat().st_size,flush=True)


if __name__=='__main__':prepare()
