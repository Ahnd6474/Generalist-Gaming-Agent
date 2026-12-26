"""Verified SFT labels and exact factual prefixes from a pinned prior run."""
import copy
import json
import math
from pathlib import Path


def allowed_cases(cfg, split):
    seeds=cfg['branch_train_seeds'] if split=='train' else cfg['branch_validation_seeds']
    return {(game,base+index*100) for index,game in enumerate(cfg['train_games']) for base in seeds}


def checked_rows(rows,cfg,split):
    from correction_data import context_key,deduplicate
    from structured_actions import validate_target
    allowed=allowed_cases(cfg,split);result=[]
    for original in rows:
        row=copy.deepcopy(original)
        if (row['game'],row['seed']) not in allowed:raise ValueError('reuse row is outside declared split')
        if not row.get('native_verified') or row.get('ppo_eligible') is not False:raise ValueError('unverified reuse label')
        if row['id']!=context_key(row['request']):raise ValueError('reuse context hash differs')
        validate_target(row['target'],row['request']['response_schema'])
        if row['supervision_kind']=='root-correction':
            evidence=row.get('evidence',{});gains=evidence.get('paired_gains',[])
            if not evidence.get('prefix_verified') or len(gains)!=2 or not all(
                type(g) in (int,float) and math.isfinite(g) and g>cfg['branch']['min_margin'] for g in gains):
                raise ValueError('reuse root lacks two verified improvements')
        row['reuse_source']=cfg.get('reuse_source_identity')
        result.append(row)
    if cfg.get('collection_optimization',{}).get('continuation')=='policy':
        result=[r for r in result if r.get('evidence',{}).get('continuation_source')=='policy'
            and r['evidence'].get('continuation_weights_sha256')==cfg['initial_trainable_sha256']]
    if cfg.get('collection_optimization',{}).get('exclude_information_free_queries'):
        from model_candidates import information_free
        result=[r for r in result if not information_free(r['request'],r['target'])]
    return deduplicate(result)


def load_previous(folder,cfg):
    folder=Path(folder)
    train=checked_rows(json.loads((folder/'correction-train.json').read_text()),cfg,'train')
    validation=checked_rows(json.loads((folder/'correction-validation.json').read_text()),cfg,'validation')
    return train,validation


def factual_path(folder,split,game,seed):
    return Path(folder)/'collection'/split/game/str(seed)/'factual.json'


def load_factual(path,cfg,split,game,seed,version):
    factual=json.loads(Path(path).read_text())
    if (game,seed) not in allowed_cases(cfg,split):raise ValueError('factual split is not declared')
    if factual.get('source','policy')!='policy' or factual['version']!=version:
        raise ValueError('reuse factual must belong to the selected policy')
    if (factual['game'],factual['seed'])!=(game,seed):raise ValueError('factual identity differs')
    if factual.get('timing',{}).get('call_frames')!=cfg['branch']['call_frames']:
        raise ValueError('factual simulated call timing differs')
    # Samples and old likelihoods are unnecessary: these records are SFT only.
    return factual


def collection_schedule(cfg):
    # One complete training round first, then bounded validation. Later rounds
    # cannot evict training contexts: collection records ownership before forks.
    plan=[]
    for index,base in enumerate(cfg['branch_train_seeds']):
        plan.extend(('train',name,base+gi*100) for gi,name in enumerate(cfg['train_games']))
        if index<len(cfg['branch_validation_seeds']):
            val=cfg['branch_validation_seeds'][index]
            plan.extend(('validation',name,val+gi*100) for gi,name in enumerate(cfg['train_games']))
    return plan


def validation_allowed(cfg,quality,episodes,seconds):
    limits=cfg.get('collection_budget',{})
    return (not quality.get('validation',{}).get('passed',False)
        and episodes<limits.get('max_validation_episodes',6)
        and seconds<limits.get('max_validation_seconds',900))


class ContextOwnership:
    def __init__(self,train,validation):
        self.owners={r['id']:'train' for r in train}
        self.owners.update({r['id']:'validation' for r in validation})
        self.roots={r['id'] for r in train+validation if r['supervision_kind']=='root-correction'}
        self.attempted=set()

    def accept(self,request,split):
        from correction_data import context_key
        key=context_key(request)
        if key in self.roots or key in self.attempted or self.owners.setdefault(key,split)!=split:return False
        self.attempted.add(key)
        return True

    def filter(self,rows,split):
        kept=[r for r in rows if self.owners.setdefault(r['id'],split)==split]
        self.roots.update(r['id'] for r in kept if r['supervision_kind']=='root-correction')
        return kept
