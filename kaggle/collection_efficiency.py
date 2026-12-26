"""SFT-only screening and content-addressed, integrity-checked rollout reuse.

Screening cannot be used for PPO Monte Carlo baselines: that would select
outcomes and bias the value estimator. A root still needs both paired gains.
"""
import gzip
import hashlib
import json
import math
import platform
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def usable(row):
    return bool(row.get('valid') and row.get('replay_verified') and
        isinstance(row.get('task_return'),(int,float)) and math.isfinite(row['task_return']))


def screened_comparisons(candidates, execute, *, margin, screen=True, on_result=None,abort_invalid_baseline=False):
    """Evaluate baseline twice; reject a candidate after its first failed pair.

    This is an SFT label-acquisition rule, not a confidence interval or an
    unbiased estimate of the rejected candidate's average return.
    """
    outcomes={c.key:[] for c in candidates};demonstrations={c.key:[] for c in candidates}
    stats={'executed_comparisons':0,'skipped_confirmations':0,'planned_comparisons':2*len(candidates)}
    for index,candidate in enumerate(candidates):
        if index and abort_invalid_baseline and not all(usable(r) for r in outcomes[candidates[0].key]):
            stats['aborted_invalid_baseline']=True
            break
        for rep in range(2):
            outcome,records=execute(candidate,rep)
            outcomes[candidate.key].append(outcome);demonstrations[candidate.key].append(records)
            stats['executed_comparisons']+=1
            if on_result:on_result(candidate,rep,outcome,records)
            if index and rep==0 and screen:
                baseline=outcomes[candidates[0].key][0]
                if not (usable(outcome) and usable(baseline) and outcome['task_return']-baseline['task_return']>margin):
                    stats['skipped_confirmations']+=1
                    break
    return outcomes,demonstrations,stats


class RolloutCache:
    def __init__(self,folder,identity):
        if not identity.get('weights') or not identity.get('runtime') or not identity.get('code'):
            raise ValueError('cache requires weights/runtime/code identity')
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.identity=identity;self.hits=0;self.misses=0

    def key(self,factual_id,index,value,seed,cfg):
        return digest({'schema':1,'identity':self.identity,'factual':factual_id,'index':index,
            'candidate':value,'suffix_seed':seed,'branch':cfg['branch'],'rollout':cfg['rollout'],
            'reward_metrics':cfg.get('reward_metrics'),'reward_references':cfg.get('reward_references'),
            'reward_floors':cfg.get('reward_floors'),
            'continuation':cfg.get('collection_optimization',{}).get('continuation','public-teacher'),
            'tool_curriculum':cfg.get('collection_optimization',{}).get('tool_curriculum',False)})

    def get(self,key):
        path=self.folder/(key+'.json.gz')
        if not path.is_file():self.misses+=1;return None
        item=json.loads(gzip.decompress(path.read_bytes()))
        if item.get('key')!=key or digest(item['payload'])!=item.get('payload_sha256'):
            raise ValueError('rollout cache integrity failure: '+key)
        if not usable(item['payload']['outcome']):raise ValueError('cache contains unverified outcome')
        self.hits+=1
        return item['payload']

    def put(self,key,outcome,records):
        if not usable(outcome):return
        payload={'outcome':outcome,'records':records}
        item={'schema':'gga-sft-rollout-cache-v1','key':key,'payload_sha256':digest(payload),'payload':payload}
        path=self.folder/(key+'.json.gz');temporary=path.with_suffix('.tmp')
        temporary.write_bytes(gzip.compress(json.dumps(item,ensure_ascii=False).encode(),compresslevel=1,mtime=0))
        temporary.replace(path)


def cache_identity(policy,cfg):
    from training.joint_policy import parameter_digest
    from importlib.metadata import version
    root=Path(__file__).parent
    runtime=Path(cfg['runtime'])/'runtime-manifest.json'
    if not runtime.is_file():raise ValueError('verified runtime manifest required for reuse')
    weights=('recorded-prefix:'+policy.recorded_prefix_identity if hasattr(policy,'recorded_prefix_identity')
        else parameter_digest(policy.model))
    return {'weights':weights,'runtime':hashlib.sha256(runtime.read_bytes()).hexdigest(),
        'code':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))},
        'perception':cfg.get('perception_manifest_sha256'),
        'platform':platform.platform(),
        'packages':{name:version(name) for name in ['torch','Pillow','numpy','playwright']}}
