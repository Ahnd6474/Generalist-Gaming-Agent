"""Strict paired SFT evaluation; missing native scores are never zero scores."""
from __future__ import annotations
import html
import math
from pathlib import Path
import statistics

from pipeline_common import dump


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def paired(before, after, games, seeds):
    expected={(game,seed) for game in games for seed in seeds}
    groups=[]
    for rows in [before,after]:
        lookup={(r['game'],r['seed']):r for r in rows}
        if len(lookup)!=len(rows) or set(lookup)!=expected:
            raise ValueError('paired evaluation requires every configured game/seed exactly once')
        groups.append(lookup)
    left,right=groups;result=[]
    for game in games:
        comparisons=[]
        for seed in seeds:
            b,a=left[(game,seed)],right[(game,seed)]
            valid=all(r['status']=='complete' and r.get('reward_valid',True)
                      and finite(r.get('raw_score')) and finite(r.get('normalized_score')) for r in [b,a])
            comparisons.append({'seed':seed,'valid_score_pair':valid,
                'before_raw':b.get('raw_score'),'after_raw':a.get('raw_score'),
                'normalized_delta':a['normalized_score']-b['normalized_score'] if valid else None,
                'before_started':bool(b.get('started')),'after_started':bool(a.get('started'))})
        valid=[r['normalized_delta'] for r in comparisons if r['valid_score_pair']]
        def summary(lookup):
            rows=[lookup[(game,seed)] for seed in seeds]
            latency=[r['latency_mean_s'] for r in rows if finite(r.get('latency_mean_s'))]
            return {'started':sum(bool(r.get('started')) for r in rows),'episodes':len(rows),
                'raw_scores':[r.get('raw_score') for r in rows],
                'non_skip_steps':sum(r.get('non_skip_steps',0) for r in rows),
                'fallback_steps':sum(r.get('fallback_steps',0) for r in rows),
                'repeated_steps':sum(r.get('repeated_steps',0) for r in rows),
                'rejected_inputs':sum(r.get('rejected_inputs',0) for r in rows),
                'model_calls':sum(r.get('model_calls',0) for r in rows),
                'latency_mean_of_episode_means_s':statistics.mean(latency) if latency else None,
                'tools':{name:sum(r.get('tools',{}).get(name,0) for r in rows)
                         for name in sorted(set().union(*(r.get('tools',{}).keys() for r in rows)))},
                'last_details':[r.get('last_details',{}) for r in rows]}
        result.append({'game':game,'paired_seeds':comparisons,'valid_pairs':len(valid),
                       'normalized_delta':statistics.mean(valid) if valid else None,
                       'before':summary(left),'after':summary(right)})
    return result


def write(out, before, after, cfg, *, before_weights=None, after_weights=None):
    out=Path(out);games=cfg.get('evaluation_subset',cfg['eval_games']);seeds=cfg['eval_seeds']
    label=cfg.get('comparison_label','정책1110 SFT 전후')
    result=paired(before,after,games,seeds)
    valid=[r for r in result if r['normalized_delta'] is not None]
    summary={'games':len(result),'paired_episodes':len(before),'valid_score_games':len(valid),
             'valid_score_pairs':sum(r['valid_pairs'] for r in result),
             'improved_games':sum(r['normalized_delta']>1e-9 for r in valid),
             'regressed_games':sum(r['normalized_delta']< -1e-9 for r in valid),
             'unchanged_games':sum(abs(r['normalized_delta'])<=1e-9 for r in valid),
             'before_started':sum(r['before']['started'] for r in result),
             'after_started':sum(r['after']['started'] for r in result)}
    dump(out/'comparison.json',{'schema':'gga-paired-sft-evaluation-v1','summary':summary,'games':result,
        'before':before,'after':after,'before_weights_sha256':before_weights,'after_weights_sha256':after_weights,
        'condition':{'eval_seeds':seeds,'eval_sampling_seed':cfg['eval_sampling_seed'],
            'eval_seconds':cfg['eval_seconds'],'eval_seconds_by_game':cfg['eval_seconds_by_game'],
            'evaluation_inference_only':cfg.get('evaluation_inference_only',False),'harness':cfg['agent_harness']},
        'missing_scores_are_zero':False,'official_kaggle_score':False})
    dump(out/'evaluation.json',{'label':label,'episodes':after,'before_episodes':before,
        'comparison_available':True,'comparison_path':'comparison.json','official_kaggle_score':False})
    lines=['# '+label+' 실제 게임 비교','',
           '동일 게임·시드·샘플링 시드·시간·하네스의 자체 실시간 평가다. 공식 Kaggle 점수가 아니다. 없는 점수는0점으로 바꾸지 않는다.','',
           '| 게임 | 학습 전 원점수 | 학습 후 원점수 | 유효 점수 쌍 | 정규화 변화 | 시작 전/후 | 반복 전/후 | fallback 전/후 |',
           '|---|---|---|---:|---:|---|---|---|']
    for r in result:
        b,a=r['before'],r['after'];delta=r['normalized_delta']
        change=f'{delta:+.6f}' if delta is not None else '판독/실행 무효'
        lines.append(f"| {r['game']} | {b['raw_scores']} | {a['raw_scores']} | {r['valid_pairs']}/{len(seeds)} | {change} | {b['started']}/{a['started']} | {b['repeated_steps']}/{a['repeated_steps']} | {b['fallback_steps']}/{a['fallback_steps']} |")
    lines+=['',f"유효 점수 게임 {len(valid)}/{len(result)}. 개선 {summary['improved_games']}, 퇴행 {summary['regressed_games']}, 동일 {summary['unchanged_games']}.",
            '시작 실패·유효 행동·반복·도구·추론 지연과 마지막 native 상태를 comparison.json에서 함께 확인한다.']
    (out/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    body=["<!doctype html><meta charset='utf-8'><title>Paired SFT evaluation</title><style>body{font:15px system-ui;margin:30px}pre{white-space:pre-wrap}img{max-width:220px;margin:4px}</style>",'<pre>'+html.escape('\n'.join(lines))+'</pre>']
    for phase,rows in [(cfg.get('before_label','학습 전 정책1110'),before),('SFT 후',after)]:
        body.append('<h2>'+phase+'</h2>')
        for row in rows:
            body.append('<details><summary>'+html.escape(f"{row['game']} seed={row['seed']} score={row.get('raw_score')}")+'</summary>')
            for name in row.get('preview_images',[]):
                path=(Path(row['folder'])/name).resolve()
                if path.is_relative_to(out.resolve()) and path.is_file():
                    body.append('<img loading="lazy" src="'+html.escape(path.relative_to(out.resolve()).as_posix(),quote=True)+'">')
            body.append('</details>')
    (out/'analysis.html').write_text('\n'.join(body),encoding='utf-8')
    return summary
