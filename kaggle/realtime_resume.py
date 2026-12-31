"""Verified SFT continuation and immutable reuse of policy1110 evaluations."""
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def training_schedule(records,cfg):
    import random
    schedule=[]
    for epoch in range(cfg['human_sft_epochs']):
        order=list(range(len(records)));random.Random(cfg['sampling_seed']+epoch).shuffle(order)
        size=cfg['minibatch_calls_per_rank'];schedule += [(epoch,order[i:i+size]) for i in range(0,len(order),size)]
    identity=[{'epoch':epoch,'rows':[[records[i][0]['id'],records[i][2],records[i][3]] for i in ids]} for epoch,ids in schedule]
    return schedule,hashlib.sha256(json.dumps(identity,separators=(',',':')).encode()).hexdigest()


def verify_reuse(cfg,records,validation):
    root=Path(cfg['outcome_input']);spec=json.loads((root/'resume/provenance.json').read_text())
    if cfg.get('resume_completed_batches')!=75 or cfg.get('resume_policy_version')!=1185 or spec['completed_batches']!=75:
        raise ValueError('expected exactly75 completed updates')
    if cfg['initial_trainable_sha256']!=spec['baseline_weights_sha256']:raise ValueError('baseline weights changed')
    schedule,digest=training_schedule(records,cfg)
    if len(schedule)!=84 or digest!=spec['schedule_sha256']:raise ValueError('training schedule changed')
    old=spec['baseline_config']
    keys=['eval_games','eval_seeds','eval_sampling_seed','eval_seconds','eval_seconds_by_game',
        'focus_games','focus_eval_seeds','focus_eval_sampling_seed','rollout','max_pixels','max_tokens',
        'max_sequence_length','temperature','agent_harness','preserve_automatic_controllers',
        'reward_metrics','reward_references','reward_floors']
    for key in keys:
        if cfg.get(key)!=old.get(key):raise ValueError('evaluation setting changed: '+key)
    source=Path(__file__).parent
    for name,digest in spec['inference_sources_sha256'].items():
        if sha(source/name)!=digest:raise ValueError('reused evaluation inference code changed: '+name)
    import ast
    for name,expected in spec['inference_ast_sha256'].items():
        actual={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
            for n in ast.walk(ast.parse((source/name).read_text(encoding='utf-8')))
            if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in expected}
        if actual!=expected:raise ValueError('reused evaluation inference AST changed: '+name)
    for name,digest in spec['reuse_files_sha256'].items():
        p=(root/'resume/before'/name).resolve()
        if not p.is_relative_to((root/'resume/before').resolve()) or sha(p)!=digest:raise ValueError('cached evaluation changed: '+name)
    expected=[{'id':r['id'],'game':r['game'],'origin':o,'panel':p} for r,_,o,p in validation]
    actual=json.loads((root/'resume/before/fixed-loss-cases.json').read_text())
    if actual!=expected:raise ValueError('fixed loss cases changed')
    loss=json.loads((root/'resume/before/validation-before-sft.json').read_text())
    if [r['id'] for r in loss['rows']]!=[r['id'] for r,_,_,_ in validation]:raise ValueError('loss row order changed')
    for name,games,seeds in [('before.json',cfg['eval_games'],cfg['eval_seeds']),
        ('before-focused.json',cfg['focus_games'],cfg['focus_eval_seeds'])]:
        rows=json.loads((root/'resume/before'/name).read_text())
        if {(r['game'],r['seed']) for r in rows}!={(g,s) for g in games for s in seeds} or any(r['policy_version']!=1110 for r in rows):
            raise ValueError('baseline evaluation coverage/policy changed')
    checkpoint=Path(cfg['initial_checkpoint']);cert=json.loads((checkpoint/'checkpoint.json').read_text())
    if sha(checkpoint/'checkpoint.json')!=spec['resume_checkpoint_manifest_sha256']:raise ValueError('resume checkpoint identity changed')
    for name,digest in cert['files_sha256'].items():
        p=(checkpoint/name).resolve()
        if not p.is_relative_to(checkpoint.resolve()) or sha(p)!=digest:raise ValueError('resume state changed: '+name)
    policy=json.loads((checkpoint/'policy.json').read_text())
    if policy['policy_version']!=1185 or policy['trainable_sha256']!=cfg['resume_trainable_sha256']:raise ValueError('wrong resume policy')
    return spec


def restore_rng(policy,cfg):
    state=policy.torch.load(Path(cfg['initial_checkpoint'])/'learner.pt',map_location='cpu',weights_only=True)
    if state['version']!=1185 or policy.version!=1185:raise ValueError('optimizer version mismatch')
    policy.torch.set_rng_state(state['rng']);policy.torch.cuda.set_rng_state_all(state['cuda_rng'])


def reuse_before(cfg,out):
    source=Path(cfg['outcome_input'])/'resume/before'
    shutil.copytree(source,out,dirs_exist_ok=True)
    read=lambda n:json.loads((out/n).read_text())
    return read('validation-before-sft.json'),read('before.json'),read('before-focused.json')
