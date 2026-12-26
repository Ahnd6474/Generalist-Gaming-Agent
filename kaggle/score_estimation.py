"""Explicit sensitivity scenarios from one leaderboard anchor and paired games.

The four distributed games are not a random sample of the leaderboard. These
projections are conditional assumptions, not a fitted predictor or confidence
interval. Hidden-scoring infrastructure must also complete for a score to exist.
"""
import math

GAMES={'asteroid_capitalist','blarglike','cavebots','off_line'}


def estimate_public_score(baseline,ours,anchor=.093):
    for report,label in [(baseline,'baseline'),(ours,'ours')]:
        if report.get('completed') is not True:raise ValueError(label+' did not complete all cases')
        if report.get('official_score') is not False:raise ValueError('local report type required')
        if report.get('minutes')!=10 or report.get('seeds_per_game')!=1:raise ValueError('expected ten-minute single-seed protocol')
        rows=report.get('results',[])
        if len(rows)!=4 or {r['game_id'] for r in rows}!=GAMES:raise ValueError('exactly the four public games required')
        for row in rows:
            if row.get('score') is None:raise ValueError('missing reader score is not a measured zero')
            value=row['normalized_score']
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
                raise ValueError('finite, once-normalized score in [0,1] required')
    if baseline.get('model')!='gemma4-31b-starter-v4' or ours.get('model')!='qwen3-vl-4b-policy1110':
        raise ValueError('wrong frozen model/version for this anchor')
    if baseline.get('seed_salt')!=ours.get('seed_salt'):raise ValueError('paired seed salts differ')
    a={r['game_id']:r for r in baseline['results']};b={r['game_id']:r for r in ours['results']}
    rows=[]
    for game in sorted(GAMES):
        if a[game]['seed']!=b[game]['seed']:raise ValueError('game seeds differ: '+game)
        rows.append({'game':game,'seed':a[game]['seed'],'baseline':a[game]['normalized_score'],
            'ours':b[game]['normalized_score'],'delta':b[game]['normalized_score']-a[game]['normalized_score'],
            'baseline_status':a[game]['status'],'ours_status':b[game]['status']})
    sa=sum(r['baseline'] for r in rows);sb=sum(r['ours'] for r in rows);delta=(sb-sa)/4
    rest=16*anchor-sa
    result={'official_score':False,'baseline_official_public_anchor':anchor,'estimate_usable':True,
        'sample_games':4,'public_leaderboard_games':16,'seeds_per_game':1,'rows':rows,
        'baseline_sample_mean':sa/4,'our_sample_mean':sb/4,'sample_mean_delta':delta,
        'conditional_bounds_if_four_scores_transfer':[sb/16,(sb+12)/16],
        'scenarios':{},'scenario_range':None,'confidence_interval':None,
        'warnings':['Four published games and one seed do not establish performance on the remaining12.',
            'Anchor and local run use different evaluation seeds; transfer is unverified.',
            'Comparison includes each original agent harness and environment.',
            'Independent local readers and ordinary public pause behavior may differ from withheld host scoring.',
            'Estimates assume the official inference/scoring run completes; submission60389549 has no score.']}
    # Allow published three-decimal anchor rounding only. If the observed subset
    # already exceeds the anchor's entire16-game score sum, additive calibration
    # cannot describe that run and must not silently invent negative other scores.
    if rest<-.008 or rest>12.008:
        result.update(anchor_consistent_with_local_subset=False,estimate_usable=False,
            calibration_failure='The observed baseline subset cannot match the16-game anchor with nonnegative other scores.')
        return result
    result['anchor_consistent_with_local_subset']=True
    m0=min(1.,max(0.,rest/12));clip=lambda value:min(1.,max(0.,value))
    result['inferred_baseline_other12_mean']=m0
    result['scenarios']['unchanged_other12']=sb/16+.75*m0
    result['scenarios']['same_additive_delta_on_other12']=sb/16+.75*clip(m0+delta)
    if sa>1e-8:result['scenarios']['same_ratio_on_other12']=sb/16+.75*clip(m0*sb/sa)
    else:result['warnings'].append('Baseline sample mean is zero; ratio extrapolation is undefined and omitted.')
    values=list(result['scenarios'].values());result['scenario_range']=[min(values),max(values)]
    coverage=[]
    for report,label in [(baseline,'baseline'),(ours,'ours')]:
        for row in report['results']:
            stats=row.get('render_stats') or {}
            if stats.get('reader_lost') or stats.get('observer_failures') or (stats.get('state_s') or {}).get('unavailable',0)>0:
                coverage.append({'model':label,'game':row['game_id'],
                    'reader_lost':stats.get('reader_lost'),'observer_failures':stats.get('observer_failures'),
                    'unavailable_s':(stats.get('state_s') or {}).get('unavailable',0)})
    result['measurement_issues']=coverage
    if coverage:
        # A retained best is evidence of the score reached before loss, not
        # proof that no higher score occurred in the unobserved remainder.
        result.update(estimate_usable=False,
            provisional_retained_score_scenarios=result['scenarios'],
            provisional_retained_score_range=result['scenario_range'],
            scenarios={},scenario_range=None,
            calibration_failure='Native reader coverage was lost. Retained-score projections require an unverified no-missed-improvement assumption.')
        result['warnings'].append('Provisional retained-score scenarios are not accepted forecasts; reader loss can understate performance.')
    if any(r['baseline_status']!='ok' or r['ours_status']!='ok' for r in rows):
        result['warnings'].append('Some cases had runtime errors; retained with organizer scores, not silently excluded.')
    return result
