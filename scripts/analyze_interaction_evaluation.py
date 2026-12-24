"""Compare frozen-policy serial harness results, preserving missing native scores."""
from __future__ import annotations
import argparse,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
from pipeline_common import dump


def analyze(folder,out):
    status=json.loads((folder/'status.json').read_text())
    if status.get('status')!='complete' or not status.get('weights_unchanged'):
        raise ValueError('comparison needs completed, unchanged-weight evaluation')
    plan=json.loads((folder/'plan.json').read_text())['cases']
    rows=json.loads((folder/'live-results.json').read_text())
    expected={(r['game'],r['seed'],r['condition']) for r in plan}
    indexed={(r['game'],r['seed'],r['condition']):r for r in rows}
    if len(indexed)!=len(rows) or set(indexed)!=expected:raise ValueError('duplicate/missing cases')
    totals={};pairs=[]
    for condition in ('compact_baseline','interaction'):
        selected=[r for r in rows if r['condition']==condition]
        choices=Counter();outcomes=Counter();origins=Counter();errors=[]
        for row in selected:
            metrics=row['interaction'];choices.update(metrics['model_tool_choices'])
            outcomes.update(metrics['experiment_outcomes']);origins.update(metrics['physical_origins'])
            errors+=metrics['tool_errors']
        totals[condition]={'games':len(selected),'started':sum(r['started'] for r in selected),
            'model_calls':sum(r['model_calls'] for r in selected),
            'fallback':sum(r['fallback_steps'] for r in selected),'model_tool_choices':dict(choices),
            'experiment_outcomes':dict(outcomes),'physical_origins':dict(origins),'tool_errors':errors}
    for game,seed in sorted({(r['game'],r['seed']) for r in rows}):
        a=indexed[game,seed,'compact_baseline'];b=indexed[game,seed,'interaction']
        left,right=a['raw_score'],b['raw_score']
        comparable=left is not None and right is not None
        # Game-specific direction is deliberately not inferred from a title.
        pairs.append({'game':game,'seed':seed,'baseline_score':left,'interaction_score':right,
            'both_scores_available':comparable,'delta_if_both_available':right-left if comparable else None,
            'baseline_started':a['started'],'interaction_started':b['started'],
            'baseline_latency_mean_s':a.get('latency_mean_s'),'interaction_latency_mean_s':b.get('latency_mean_s'),
            'baseline_details':a.get('last_details'),'interaction_details':b.get('last_details')})
    result={'policy':712,'official_kaggle_score':False,'same_weights':True,'summary':totals,'pairs':pairs,
        'limitations':['known games/fresh seeds, not held-out game families',
            'candidate changes explicit tool layer and implicit controller behavior together',
            'do not aggregate different games native scores or replace missing scores with zero',
            'predicate observations are not native success labels']}
    dump(out/'comparison.json',result)
    lines=['# 독립 순차 실행 하네스 A/B 결과','','정책712·가중치 고정·RTX Pro6000. 공식 Kaggle 점수가 아니다.',
        '','| 조건 | 판수 | 시작 | 모델 호출 | fallback |','|---|---:|---:|---:|---:|']
    for condition,value in totals.items():
        lines.append(f"| {condition} | {value['games']} | {value['started']} | {value['model_calls']} | {value['fallback']} |")
    lines+=['','| 게임 | 시드 | 기존 원점수 | 후보 원점수 | 기존 시작 | 후보 시작 |',
        '|---|---:|---:|---:|---:|---:|']
    for pair in pairs:
        lines.append(f"| {pair['game']} | {pair['seed']} | {pair['baseline_score']} | {pair['interaction_score']} | {pair['baseline_started']} | {pair['interaction_started']} |")
    lines+=['','## 모델이 선택한 도구와 실행 결과','',
        '```json',json.dumps(totals['interaction'],ensure_ascii=False,indent=2),'```','',
        '실행 완료·시각 조건 관측을 게임 성공으로 해석하지 않는다. 도구를 거의 선택하지 않았다면 도구 사용 능력의 개선 근거가 아니다. 서로 다른 게임의 점수를 합산하지 않는다. 원점수의 유불리는 각 게임의 scoring direction과 실제 플레이를 함께 확인해야 한다.']
    (out/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'games':len(rows),'pairs':len(pairs),'report':str(out/'comparison.md')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();analyze(args.folder,args.out)
