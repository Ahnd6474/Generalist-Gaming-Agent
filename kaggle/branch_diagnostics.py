"""Outcome-only branch telemetry; never changes candidates or winner selection."""
from collections import Counter
import math


def usable(row):
    return bool(row.get('valid') and row.get('replay_verified') and
        type(row.get('task_return')) in (int,float) and math.isfinite(row['task_return']))


def summarize(candidates,outcomes,margin):
    baseline=outcomes.get(candidates[0].key,[]) if candidates else []
    good_base=len(baseline)>=2 and all(usable(r) for r in baseline)
    invalid=Counter();classification=Counter();details=[]
    all_rows=[r for rows in outcomes.values() for r in rows]
    for row in all_rows:
        if not usable(row):invalid[str(row.get('reason','missing validity/replay/native return'))[:200]]+=1
    for candidate in candidates[1:]:
        rows=outcomes.get(candidate.key,[]);gains=[]
        if candidate.source!='forced':reason='not_forced_sft_candidate'
        elif not good_base:reason='baseline_invalid_or_incomplete'
        elif any(not usable(r) for r in rows):reason='invalid_candidate_suffix'
        elif len(rows)!=len(baseline):reason='confirmation_not_executed'
        else:
            gains=[r['task_return']-b['task_return'] for r,b in zip(rows,baseline)]
            reason='consistent_native_gain' if all(g>margin for g in gains) else 'insufficient_or_inconsistent_native_gain'
        classification[reason]+=1
        details.append({'key':candidate.key,'source':candidate.source,'outcome_count':len(rows),
                        'reason':reason,'paired_gains':gains})
    return {'baseline_valid':good_base,'attempted_outcomes':len(all_rows),
        'valid_replay_outcomes':sum(usable(r) for r in all_rows),'invalid_reasons':dict(invalid),
        'candidate_classification':dict(classification),'candidates':details,
        'recorded_fork_wall_s':sum(r.get('wall_s',0) for r in all_rows),
        'recorded_time_can_include_reused_cache_measurements':True,
        'prefix_retry_outcomes':sum(r.get('prefix_attempts',1)>1 for r in all_rows),
        'observed_prefix_failures':sum(len(r.get('prefix_failures',[])) for r in all_rows),
        'suffix_calls':sum(r.get('suffix_calls',0) for r in all_rows)}


def split_summary(train,validation):
    from correction_data import deduplicate
    unique=deduplicate(train);val=deduplicate(validation);reserved={r['id'] for r in val}
    removed=[r for r in unique if r['id'] in reserved]
    return {'raw_train_rows':len(train),'raw_train_roots':sum(r['supervision_kind']=='root-correction' for r in train),
        'deduplicated_train_rows':len(unique),
        'deduplicated_train_roots':sum(r['supervision_kind']=='root-correction' for r in unique),
        'validation_overlap_rows':len(removed),
        'validation_overlap_roots':sum(r['supervision_kind']=='root-correction' for r in removed),
        'retained_train_roots':sum(r['supervision_kind']=='root-correction' and r['id'] not in reserved for r in unique),
        'overlap_by_game':dict(Counter(r['game'] for r in removed))}
