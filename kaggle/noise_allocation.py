"""Spend a fixed episode budget on independent seeds; no extra total trials."""
import math


def allocate(games,diagnostic,scales,legacy_scales,seconds,*,budget=24,protected=None,cap=4):
    protected=protected or {'general_tower_v2':8,'general_target_v1':6}
    if set(protected)-set(games) or sum(protected.values())>budget:raise ValueError('invalid protected sample budget')
    extra={g:protected.get(g,0) for g in games};history=diagnostic.get('by_game',{});variance={}
    for game in games:
        value=history.get(game,{}).get('within_game_gradient_variance_trace')
        if value is None or not math.isfinite(value) or value<0:value=0.
        # Approximation only: clipping, changed policy and shared states can break it.
        ratio=legacy_scales.get(game,1.)/max(.25,scales.get(game,1.))
        variance[game]=value*ratio*ratio
    for _ in range(budget-sum(extra.values())):
        candidates=[g for g in games if g not in protected and extra[g]<cap]
        if not candidates:raise ValueError('fixed allocation budget exceeds per-game cap')
        def score(g):
            n=2+extra[g]
            return variance[g]/(n*(n+1)*seconds[g])
        chosen=max(sorted(candidates),key=score);extra[chosen]+=1
    return {'extra_episodes_per_game':{g:n for g,n in extra.items() if n},
        'episodes':2*len(games)+budget,'protected_extra':protected,'extra_budget':budget,
        'variance_scores':variance,'unique_seed_required':True,'cap_noise_extra_per_game':cap,
        'scope':'previous-policy variance heuristic rescaled for advantage scale; no optimality or measured SNR claim',
        'old_actions_reused':False}
