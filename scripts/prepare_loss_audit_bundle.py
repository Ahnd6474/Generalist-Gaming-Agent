"""Freeze new-episode validation and three real adapters for an offline audit."""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import shutil
import sys
import zipfile
from collections import Counter
from functools import partial
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=ROOT/'.tools/game-pipeline-v1/runtime'
sys.path[:0]=[str(ROOT),str(ROOT/'kaggle'),str(RUNTIME/'generalist-gaming-agent')]
os.environ['GGA_HARNESS_ROOT']=str(RUNTIME/'generalist-gaming-agent')
if not hasattr(os,'getloadavg'):os.getloadavg=lambda:(0.,0.,0.)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    from agent_runtime import supervised_rows
    from multigame_data import continue_after_tool,observation
    from submission.grounded_tools import GroundedToolbox
    root=ROOT/'.tools/loss-validation-v1'
    bundle=root/'bundle-v3'
    if bundle.exists():raise FileExistsError('frozen bundle already exists; use its manifest')
    val=bundle/'validation'
    (val/'images').mkdir(parents=True)
    rows=[]; episodes=[]

    def image(raw):
        name='images/'+hashlib.sha256(raw).hexdigest()+'.image'
        if not (val/name).exists():(val/name).write_bytes(raw)
        return name

    def convert(raw,folder,seed):
        row=copy.deepcopy(raw)
        pictures=iter(row.pop('images'))
        messages=[]
        for m in row['messages']:
            if not isinstance(m['content'],str):raise ValueError('expected raw native teacher format')
            parts=[]
            for index,text in enumerate(m['content'].split('<image>')):
                if index:
                    src=(folder/next(pictures).replace('\\','/')).resolve()
                    if not src.is_relative_to(folder.resolve()):raise ValueError('native image outside episode')
                    parts.append({'type':'image','path':image(src.read_bytes())})
                if text:parts.append({'type':'text','text':text})
            messages.append({'role':m['role'],'content':parts if any(p['type']=='image' for p in parts) else m['content']})
        if next(pictures,None) is not None:raise ValueError('unconsumed native image')
        row.update(messages=messages,seed=seed,native_event_verified=True,split='validation',panel='new_seed_native')
        row['id']=hashlib.sha256(json.dumps([messages,row['target']],sort_keys=True).encode()).hexdigest()
        return row

    summaries=list((root/'native/episodes').glob('*/summary.json'))
    summaries+=list((root/'pong-retry/episodes').glob('*/summary.json'))
    by_game={}
    for path in sorted(summaries):
        proof=json.loads(path.read_text())
        if proof.get('success'):
            by_game[proof['game']]=(path.parent,proof)
    expected={'general_tower_v2','general_memory_v1','general_mines_v1','general_laser_v1','general_target_v1',
        'general_dive_v1','general_invaders_v1','general_gravity_v1','general_maze_v1','general_breakout_v1',
        'general_pong_v1','external_2048_v2','asteroid_capitalist'}
    if set(by_game)!=expected:raise ValueError('fresh successful cases missing: '+str(expected-set(by_game)))
    for game,(folder,proof) in sorted(by_game.items()):
        native=[convert(json.loads(s),folder,proof['seed']) for s in (folder/'rows.jsonl').read_text().splitlines()]
        mains=[r for r in native if r['role']=='main']
        direct=[r for r in mains if r['target'].get('op') in {'act','tool'} and r['target'].get('tool',r['target'].get('name'))!='skip']
        if not direct:raise ValueError('no native physical input: '+game)
        selected=[mains[0],direct[0],direct[len(direct)//2],direct[-1]]
        children=[];roles=set()
        for row in native:
            if row['role']!='main' and row['role'] not in roles:
                children.append(row);roles.add(row['role'])
                if len(children)==2:break
        selected+=children
        unique=list({r['id']:r for r in selected}.values())
        sampling_ids={mains[0]['id'],direct[len(direct)//2]['id']}
        for row in unique:
            row['sample_draws']=(8 if game in {'general_tower_v2','general_memory_v1'} else 4) if row['id'] in sampling_ids else 0
        rows.extend(unique)
        # These are controlled, actual public-tool continuations. The next label
        # is the source operation verified on the same frame, not a made-up move.
        for source,tool in [(direct[0],'notes'),(direct[len(direct)//2],'vision')]:
            obs=observation(source,val)
            box=GroundedToolbox();box.observe(obs)
            if tool=='notes':
                note='Observed controls: '+obs.info.get('controls','')[:100]
                box.call('notes',{'key':'controls','value':note},obs)
                result,_=box.call('notes',{'key':'controls'},obs)
                continuation=continue_after_tool(source,result,tool,note)
            else:
                result,_=box.call('vision',{},obs)
                continuation=continue_after_tool(source,result,tool)
            continuation.update(split='validation',panel='new_seed_public_tool_continuation',sample_draws=0)
            rows.append(continuation)
        episodes.append({k:proof[k] for k in ['game','seed','success','rows','native_final']})
    from training import startup_data
    from training.registry import get_game
    startup_data.get_game=partial(get_game,store=RUNTIME/'data/games')
    for game in ['off_line','blarglike']:
        request,proof=startup_data.verified_case(game,1892101)
        messages=copy.deepcopy(request['messages'])
        for m in messages:
            if isinstance(m['content'],list):
                for p in m['content']:
                    if p['type']=='image_url':
                        raw=base64.b64decode(p['image_url']['url'].split(',',1)[1])
                        p.clear();p.update(type='image',path=image(raw))
        row={'game':game,'role':'main','split':'validation','seed':1892101,'messages':messages,
            'target':proof['target'],'native_event_verified':True,'verification':proof,
            'kind':'new_seed_startup_only','panel':'new_seed_startup_only','sample_draws':4}
        row['id']=hashlib.sha256(json.dumps([messages,row['target']],sort_keys=True).encode()).hexdigest()
        rows.append(row)
    train=[json.loads(s) for s in (ROOT/'.tools/longtrain-data-v1/data/train.jsonl').read_text().splitlines()]
    train_seeds={r.get('seed',r.get('source',{}).get('seed')) for r in train}
    if train_seeds & {r['seed'] for r in rows}:raise ValueError('validation episode seed entered training')
    seen_images={p['path'].split('/')[-1].split('.')[0] for r in train for m in r['messages']
        if isinstance(m['content'],list) for p in m['content'] if p.get('type')=='image'}
    for r in rows:
        r['shares_any_training_pixels']=any(p['path'].split('/')[-1].split('.')[0] in seen_images
            for m in r['messages'] if isinstance(m['content'],list) for p in m['content'] if p.get('type')=='image')
    rejected=[]
    normalized=supervised_rows(rows,rejected=rejected,root=val,structured=True)
    if rejected:raise ValueError('invalid frozen validation labels: '+str(rejected))
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate validation prompt/target')
    (val/'validation.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows),encoding='utf-8')
    (val/'native-verification.json').write_text(json.dumps(episodes,indent=2)+'\n')
    models={258:ROOT/'.tools/kaggle-gga-v1/preserved/gga-sft-results/checkpoints/sft-final',
        712:ROOT/'.tools/kaggle-gga-v1/v4-output/gga-longtrain-results/checkpoints/sft-final',
        713:ROOT/'.tools/kaggle-gga-v1/v4-output/gga-longtrain-results/checkpoints/cycle-0'}
    for version,source in models.items():
        meta=json.loads((source/'policy.json').read_text())
        if meta['policy_version']!=version:raise ValueError('wrong checkpoint version')
        for filename in ['adapter/adapter_model.safetensors','adapter/adapter_config.json','policy.json']:
            dest=bundle/f'policies/policy{version}'/filename
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/filename,dest)
    proof={'schema':'gga-policy-loss-audit-input-v1','policy_versions':[258,712,713],
        'rows':len(rows),'games':dict(Counter(r['game'] for r in rows)),
        'roles':dict(Counter(r['role'] for r in rows)),'panels':dict(Counter(r['panel'] for r in rows)),
        'sampled_scenes':sum(bool(r['sample_draws']) for r in rows),'draws_per_policy':sum(r['sample_draws'] for r in rows),
        'validation_scope':{'heldout_episode_seeds':sorted({r['seed'] for r in rows}),
            'training_episode_seeds_disjoint':True,'cases_with_identical_training_pixels':sum(r['shares_any_training_pixels'] for r in rows),
            'startup_only_games':['off_line','blarglike'],'native_teacher_games':13,
            'memory_task':'copy an actually retrieved public controls note while continuing a verified source operation',
            'after_query_native_trace_claimed':False,'validation_used_for_training':False},
        'files_sha256':{p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()}}
    (bundle/'policy-loss-audit-input.json').write_text(json.dumps(proof,indent=2)+'\n')
    upload=root/'upload';upload.mkdir(exist_ok=False)
    archive=upload/'loss-audit-input.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(bundle).as_posix())
    metadata={'id':'dannyahn/gga-policy-loss-audit-v1','title':'GGA Policy Loss Audit Input V1','licenses':[{'name':'other'}]}
    (upload/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    deploy={**{k:v for k,v in proof.items() if k!='files_sha256'},'archive_sha256':sha(archive),
        'manifest_sha256':sha(bundle/'policy-loss-audit-input.json'),'archive_bytes':archive.stat().st_size}
    (root/'preparation.json').write_text(json.dumps(deploy,indent=2)+'\n')
    print(json.dumps(deploy,ensure_ascii=False,indent=2))
    return deploy


if __name__=='__main__':prepare()
