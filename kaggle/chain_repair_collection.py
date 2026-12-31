"""Resumable, model-owned branch correction; positive demos are a separate label.

Four candidates are screened on two paired seeds. Promising alternatives are
confirmed on two NEW paired seeds; all four differences must be nonnegative,
with at least two strict gains. This is finite-sample SFT evidence, not a value
estimate, statistical significance claim, or PPO experience.
"""
import copy
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import time


def paired_confirmation(base, candidate, margin=1e-4):
    if len(base)!=4 or len(candidate)!=4:return False
    if any(not r.get('valid') or not r.get('replay_verified') for r in base+candidate):return False
    gains=[r['task_return']-b['task_return'] for r,b in zip(candidate,base)]
    return min(gains)>=0 and sum(g>margin for g in gains)>=2 and sum(gains)>2*margin


def quality(rows):
    """Do not block verified-demonstration SFT on scarce comparative labels."""
    roots=[];progress=[]
    for r in rows:
        if r.get('game')=='general_tower_v2':
            from tower_wave_data import eligible
            if not eligible(r):continue
        e=r.get('evidence',{})
        if not r.get('native_verified') or r.get('ppo_eligible') is not False:continue
        if not e.get('prefix_verified') or e.get('continuation_source')!='policy':continue
        if r.get('role')!='main':continue
        if r.get('supervision_kind')=='root-correction':
            if e.get('comparison_rule')=='four-paired-nonregression-two-gains' and paired_confirmation(
                [{'valid':True,'replay_verified':True,'task_return':v} for v in e.get('baseline_returns',[])],
                [{'valid':True,'replay_verified':True,'task_return':v} for v in e.get('winning_returns',[])]):roots.append(r)
        elif r.get('supervision_kind')=='tower-wave-mechanical':
            progress.append(r)
        elif r.get('supervision_kind')=='local-progress-main-chain':
            if e.get('native_after',0)>e.get('native_before',0) and e.get('individual_call_causality_claimed') is False:progress.append(r)
    # A demonstration is supervised as a demonstrated input only. It is never
    # relabeled as a counterfactual root merely to pass the collection gate.
    games=Counter(r['game'] for r in progress)
    return {'passed':len(progress)>=32 and len(games)>=3,'roots':len(roots),
        'root_games':dict(Counter(r['game'] for r in roots)),'rows':len(rows),
        'main_rows':sum(r.get('role')=='main' for r in rows),
        'verified_progress_rows':len(progress),'progress_games':dict(games),
        'sft_basis':'verified-progress-plus-any-confirmed-comparative-roots',
        'comparative_improvement_established':bool(roots)}


def load_reuse(cfg):
    root=Path(cfg['reuse_collection']);manifest=json.loads((root/'reuse-manifest.json').read_text())
    if manifest['policy_version']!=cfg['initial_policy'] or manifest['weights_sha256']!=cfg['initial_trainable_sha256']:
        raise ValueError('reuse policy/weights differ')
    for name,digest in manifest['files_sha256'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('reuse file changed: '+name)
    return root,manifest


def collect(policy,cfg,out,ocr):
    from branch_rollout import collect_factual,choice,ReplayMismatch,factual_replay_config
    from branch_credit import Candidate
    from grounded_collection import replay_fork
    from policy_continuation import PolicyContinuation
    from eval_inference import EvaluationPolicyView
    from model_candidates import generate_candidates
    from failure_sampling import select_failures
    from correction_data import correction_row,deduplicate,context_key
    from chain_sft_data import progress_rows,return_chain_rows
    from training.registry import get_game
    from pipeline_common import dump
    reuse,manifest=load_reuse(cfg)
    train=json.loads((reuse/'correction-train.json').read_text())
    held=json.loads((reuse/'correction-validation.json').read_text())
    from tower_wave_data import eligible
    rejected=[r for r in train+held if not eligible(r)]
    dump(out/'tower-reuse-quarantine.json',rejected)
    train=[r for r in train if eligible(r)];held=[r for r in held if eligible(r)]
    reports=[];owners={context_key(r['request']):'validation' for r in held}
    for r in train:
        key=context_key(r['request'])
        if key in owners:raise ValueError('reused train/validation context overlap')
        owners[key]='train'
    local=copy.deepcopy(cfg);local.pop('reward_repair',None)
    local['branch']=copy.deepcopy(cfg['chain_branch'])
    local['reward_metrics']={'general_tower_v2':'kill_points','general_memory_v1':'pairs','general_target_v1':'hits'}
    local['reward_references']={'general_tower_v2':2000,'general_memory_v1':8,'general_target_v1':8}
    local['collection_deadline_unix']=min(time.time()+cfg['collection_seconds'],cfg['deadline_unix']-cfg['sft_eval_reserve_seconds'])
    root_evidence={'prefix_verified':True,'continuation_source':'policy','policy_version':policy.version,
        'continuation_weights_sha256':cfg['initial_trainable_sha256'],'ppo_eligible':False}
    def persist():
        nonlocal train,held
        train=deduplicate(train);held=deduplicate(held)
        dump(out/'correction-train.json',train);dump(out/'correction-validation.json',held)
        dump(out/'collection-reports.json',reports);dump(out/'data-quality.json',quality(train))
    def heartbeat(**kw):
        print('HUMAN_REPAIR_STATUS',json.dumps({'stage':'model-branch-collection','policy':policy.version,
            'quality':quality(train),'validation_rows':len(held),'ppo_enabled':False,**kw}),flush=True)
    def add(rows,split='train'):
        target=held if split=='validation' else train
        for r in rows:
            key=context_key(r['request'])
            if key in owners and owners[key]!=split:continue
            owners[key]=split;r.update(source_weight=1.,kind=r['supervision_kind'],phase='progress',panel='collected-'+split)
            target.append(r)
    def execute(factual,index,candidate,repeat,actual,old=None):
        # Old seeds use the original collector's sampling base, not the new
        # candidate-generation seed. Cache keys include that exact suffix RNG.
        seed=cfg.get('reuse_suffix_sampling_seed',cfg['sampling_seed'])+factual['seed']*31+index*11+repeat
        identity={'weights':cfg['initial_trainable_sha256'],'factual':hashlib.sha256(json.dumps(factual,sort_keys=True).encode()).hexdigest(),
            'index':index,'candidate':candidate.value,'seed':seed,'branch':actual['branch'],
            'continuation':'same-frozen-policy-unscaffolded','cache_version':2}
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();path=out/'rollout-cache'/(key+'.json.gz')
        if path.exists():
            with gzip.open(path,'rt',encoding='utf8') as f:cached=json.load(f)
            if cached['identity']!=identity:raise ValueError('rollout cache identity mismatch')
            return cached['outcome'],cached['records'],True
        if old and old.get('valid') and old.get('replay_verified') and old.get('suffix_seed')==seed:
            # Imported results were checked by the SAME complete prefix guard.
            # Missing full suffix requests are not fabricated for SFT.
            return old,[],True
        if time.time()>local['collection_deadline_unix']:raise InterruptedError('collection deadline')
        decoder=PolicyContinuation(policy,seed);node=factual['calls'][index]
        try:
            game=get_game(factual['game'],store=Path(cfg['runtime'])/'data/games')
            outcome=replay_fork(policy,game,factual,index,candidate.value,seed,actual,ocr,continuation=decoder)
            records=[{'request':node['request'],'target':candidate.value,'sample_id':node['response']['_sample_id'],
                'step':node['step'],'evidence':{'source':'model-authored paired intervention'}},*decoder.records]
        except (ReplayMismatch,ValueError) as error:
            return {'valid':False,'replay_verified':False,'reason':str(error)},[],False
        path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wt',encoding='utf8') as f:json.dump({'identity':identity,'outcome':outcome,'records':records},f)
        if outcome['task_return']>0:
            add(progress_rows(records,outcome['actions'],factual['game'],factual['seed'],
                {**root_evidence,'parent_call':index,'suffix_seed':seed,'paired_root_improvement_claimed':False},
                node['clock_before']['reading']))
        return outcome,records,False
    def node(factual,index,candidates,actual,old=None):
        outcomes={c.key:[] for c in candidates};records={c.key:[] for c in candidates}
        report={'game':factual['game'],'seed':factual['seed'],'node':index,'split':'train',
            'candidates':[{'key':c.key,'value':c.value,'source':c.source} for c in candidates],'outcomes':outcomes,'winner':None}
        reports.append(report)
        def run(c,rep):
            cached=(old or {}).get(c.key,[])
            result,observed,reused=execute(factual,index,c,rep,actual,cached[rep] if rep<len(cached) else None)
            outcomes[c.key].append(result);records[c.key].append(observed)
            persist();heartbeat(game=factual['game'],seed=factual['seed'],node=index,candidate=c.key[:12],repeat=rep,
                reused=reused,valid=result.get('valid'),task_return=result.get('task_return'))
        try:
            for c in candidates:
                for rep in range(2):run(c,rep)
            baseline=candidates[0];base=outcomes[baseline.key]
            if not all(x.get('valid') and x.get('replay_verified') for x in base):return
            promising=[c for c in candidates[1:] if all(x.get('valid') and x.get('replay_verified') for x in outcomes[c.key])
                and all(x['task_return']>=b['task_return'] for x,b in zip(outcomes[c.key],base))
                and any(x['task_return']>b['task_return']+1e-4 for x,b in zip(outcomes[c.key],base))]
            promising.sort(key=lambda c:-sum(x['task_return'] for x in outcomes[c.key]))
            for c in promising[:2]:
                for rep in range(2,4):
                    if len(outcomes[baseline.key])<=rep:run(baseline,rep)
                    run(c,rep)
                if paired_confirmation(outcomes[baseline.key],outcomes[c.key]):
                    evidence={**root_evidence,'candidate_count':len(candidates),'parent_call':index,
                        'baseline_returns':[r['task_return'] for r in outcomes[baseline.key]],
                        'winning_returns':[r['task_return'] for r in outcomes[c.key]],
                        'comparison_rule':'four-paired-nonregression-two-gains','final_objective_only':True,
                        'not_a_policy_value_estimate':True,'finite_sample_evidence_only':True}
                    r=correction_row(factual['calls'][index]['request'],c.value,factual['game'],factual['seed'],kind='root-correction',evidence=evidence)
                    add([r]);report['winner']=c.key
                    for result,observed in zip(outcomes[c.key],records[c.key]):
                        if observed:add(return_chain_rows(observed,result['actions'],factual['game'],factual['seed'],evidence))
                    break
        finally:persist()
    persist();heartbeat(reused_train_rows=len(train),reused_validation_rows=len(held))
    # Use the old successful prefix evidence first. The old validation seeds
    # remain validation: none of their states or labels enter training.
    old_reports=json.loads((reuse/'collection-reports.json').read_text());done=set()
    try:
        for report in old_reports:
            if report.get('split')!='train' or report['game'] not in {'general_memory_v1','general_target_v1'}:continue
            if time.time()>local['collection_deadline_unix']:break
            factual=json.loads((reuse/'collection'/f"{report['game']}-{report['seed']}"/'factual.json').read_text())
            index=report['node'];actual=copy.deepcopy(local)
            actual['branch']['train_seconds']=cfg['collection_seconds_by_game'][report['game']]
            actual['branch']['horizon_seconds']=cfg['suffix_seconds_by_game'][report['game']]
            actual=factual_replay_config(actual,factual)
            # Only fully screened promising nodes warrant extra GPU calls.
            values=[choice(factual['calls'][index]['response'])]+[a['value'] for a in (report.get('proposal') or {}).get('attempts',[]) if a.get('accepted')]
            candidates=[Candidate(v,'factual' if i==0 else 'forced') for i,v in enumerate(values)]
            if len(candidates)!=4 or set(c.key for c in candidates)!=set(report.get('outcomes',{})):continue
            base=report['outcomes'][candidates[0].key]
            if len(base)!=2 or not all(r.get('valid') for r in base):continue
            if not any(len(report['outcomes'][c.key])==2 and all(r.get('valid') and r['task_return']>=b['task_return'] for r,b in zip(report['outcomes'][c.key],base)) and any(r['task_return']>b['task_return']+1e-4 for r,b in zip(report['outcomes'][c.key],base)) for c in candidates[1:]):continue
            node(factual,index,candidates,actual,report['outcomes']);done.add((factual['game'],factual['seed'],index))
        # New deterministic episodes. All games contribute training before a
        # second validation sweep;20 held-out rows already exist independently.
        for rep in range(8):
            for gi,g in enumerate(cfg['collection_games']):
                if time.time()>local['collection_deadline_unix']:return train,held,reports
                seed=cfg['collection_seed']+rep*100+gi;actual=copy.deepcopy(local)
                actual['branch']['train_seconds']=cfg['collection_seconds_by_game'][g]
                actual['branch']['horizon_seconds']=cfg['suffix_seconds_by_game'][g]
                game=get_game(g,store=Path(cfg['runtime'])/'data/games')
                heartbeat(game=g,seed=seed,phase='fresh-factual')
                view=EvaluationPolicyView(policy,cfg['sampling_seed']+seed)
                try:
                    factual=collect_factual(view,game,seed,cfg['sampling_seed']+seed,actual,ocr)
                except (ValueError,ReplayMismatch) as error:
                    reports.append({'game':g,'seed':seed,'stage':'factual','error':str(error)})
                    persist();continue
                saved={**factual,'calls':[{k:v for k,v in c.items() if k!='sample'} for c in factual['calls']]}
                dump(out/'collection'/f'{g}-{seed}'/'factual.json',saved)
                for selected in select_failures(factual,cfg.get('nodes_per_new_episode',1),actual):
                    index=selected['index'];original=choice(factual['calls'][index]['response'])
                    try:
                        candidates,proposal=generate_candidates(policy,factual['calls'][index]['request'],original,count=4,
                            seed=cfg['sampling_seed']+seed+index,cfg={'candidate_plan':'repair-diverse','candidate_retry_budget':5,
                                'candidate_max_tokens':256,'collection_deadline_unix':local['collection_deadline_unix']})
                        node(saved,index,candidates,actual)
                        reports[-1]['proposal']=proposal
                    except (ValueError,ReplayMismatch) as error:
                        reports.append({'game':g,'seed':seed,'node':index,'error':str(error)})
                    persist()
                view.samples.clear();view.calls.clear()
    except InterruptedError:
        heartbeat(phase='collection-time-boundary')
    finally:persist()
    return train,held,reports
