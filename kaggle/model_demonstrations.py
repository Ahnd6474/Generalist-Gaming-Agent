"""Observed positive model demonstrations for SFT; no optimal-root claims.

Validation is a disjoint-seed demonstration loss set, not a policy value estimate
or a game benchmark. Autonomous38-game evaluation remains separate/unchanged.
"""
import copy


def observed_actions(factual):
    from branch_rollout import choice
    by_step={}
    for call in factual['calls']:
        try:value=choice(call['response'])
        except (ValueError,TypeError,KeyError):continue
        by_step.setdefault(call['step'],[]).append({'sample_id':call['response'].get('_sample_id'),'value':value})
    return [{'step':i,'action':step.get('action') or {},'trace':step.get('trace',{}),
             'last_action':step.get('after',{}).get('last_action',{}),'model_decisions':by_step.get(i,[])}
            for i,step in enumerate(factual['steps']) if not step.get('unexecuted')]


def positive_rows(records,factual,game,cfg,seed):
    from branch_rollout import task_value
    from grounded_collection import suffix_rows
    from tool_curriculum import chain_evidence
    initial=task_value(factual['initial']['reading'],game.spec.scoring,cfg,game.spec.id)
    gain=factual['outcome']-initial
    if gain<cfg.get('demonstration_min_gain',.05):return [],{'native_gain':gain,'accepted':False}
    actions=observed_actions(factual);chains=chain_evidence(actions)
    evidence={'factual_observed':True,'native_trajectory_gain':gain,'prefix_verified':False,
        'continuation_source':'policy','continuation_policy_version':factual['version'],
        'continuation_weights_sha256':cfg['initial_trainable_sha256'],'tool_chains':chains,
        'suffix_seed':cfg['sampling_seed']+seed,'parent_call':None,
        'individual_call_causal_effect_verified':False,'paired_root_improvement_claimed':False,
        'source':'same frozen model public-observation curriculum demonstration'}
    rows=suffix_rows(records,actions,game.spec.id,seed,evidence)
    for row in rows:
        row.update(origin='positive-model-demonstration',supervision_kind='verified-positive-demonstration')
    return rows,{'native_gain':gain,'accepted':bool(rows),'tool_chains':len(chains),'rows':len(rows),
                 'paired_root_improvement_claimed':False}


def collect_model_demonstration(policy,game,seed,cfg,ocr,*,initial_phase='observe'):
    from policy_continuation import PolicyContinuation
    from branch_rollout import collect_factual
    decoder=PolicyContinuation(policy,cfg['sampling_seed']+seed)
    decoder.enable_curriculum(initial_phase=initial_phase)
    local=copy.deepcopy(cfg)
    local['branch']['train_seconds']=cfg.get('validation_demonstration_seconds',60)
    factual=collect_factual(decoder,game,seed,cfg['sampling_seed']+seed,local,ocr)
    rows,report=positive_rows(decoder.records,factual,game,local,seed)
    report.update(game=game.spec.id,seed=seed,initial_phase=initial_phase,
        collection_kind='positive-model-demonstration',counterfactual_suffixes_executed=0)
    return rows,factual,report


def validation_schedule(cfg):
    phases=cfg.get('validation_demonstration_phases',['observe','delegate'])
    for base in cfg['branch_validation_seeds']:
        for index,game in enumerate(cfg['validation_demonstration_games']):
            seed=base+cfg['train_games'].index(game)*100
            yield game,seed,phases[index%len(phases)]
