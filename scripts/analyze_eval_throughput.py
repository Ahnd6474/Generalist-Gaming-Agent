"""Summarize measured benchmark artifacts without averaging raw game scores."""
import argparse,collections,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
from eval_throughput import percentile
from pipeline_common import dump


def raw_skip(call):
    try:value=json.loads(call['response']['choices'][0]['message']['content'])
    except (KeyError,ValueError,TypeError):return False
    return isinstance(value,dict) and value.get('op')=='tool' and value.get('name')=='skip'


def analyze(folder,out):
    status=json.loads((folder/'status.json').read_text())
    if status['status']!='complete' or not status['weights_unchanged']:raise ValueError('benchmark incomplete or changed weights')
    plan=json.loads((folder/'plan.json').read_text());groups={};episodes={}
    for entry in plan['rounds']:
        run=json.loads((folder/(entry['condition']+'-'+str(entry['seed']))/'run.json').read_text())
        group=groups.setdefault(entry['condition'],{'wall_s':0.,'episodes':[],'calls':[]})
        group['wall_s']+=run['wall_s'];group['episodes']+=run['episodes'];group['calls']+=run['calls']
        for ep in run['episodes']:
            key=(ep['game'],ep['seed'],entry['condition'])
            if key in episodes:raise ValueError('duplicate game case')
            episodes[key]=ep
    summary={}
    for name,group in groups.items():
        latency=[v for ep in group['episodes'] for v in ep['client_call_latencies_s']]
        if len(latency)!=len(group['calls']):raise ValueError('missing client timings')
        count=len(group['episodes']);calls=group['calls'];wall=group['wall_s']
        batch_requests=collections.Counter(c.get('batch_size',1) for c in calls)
        batch_count=sum(number/size for size,number in batch_requests.items())
        service_wall=0.;index=0
        while index<len(calls):
            size=calls[index].get('batch_size',1)
            block=calls[index:index+size]
            if len(block)!=size or any(c.get('batch_size',1)!=size for c in block):raise ValueError('incomplete inference batch records')
            service_wall+=block[0]['server_batch_wall_s'];index+=size
        summary[name]={'games':count,'wall_s':wall,'games_per_hour':count*3600/wall,
            'requests_per_s':len(calls)/wall,'tokens_per_s':sum(c['completion_tokens'] for c in calls)/wall,
            'latency_mean_s':statistics.mean(latency) if latency else None,'latency_p50_s':percentile(latency,.5),
            'latency_p95_s':percentile(latency,.95),'queue_p95_s':percentile([c['queue_s'] for c in calls],.95),
            'started':sum(ep['started'] for ep in group['episodes']),
            'fallback':sum(ep['fallback_steps'] for ep in group['episodes']),
            'raw_skip_calls':sum(raw_skip(c) for c in calls),
            'actual_mean_batch_size':len(calls)/batch_count if batch_count else None,
            'requests_by_batch_size':dict(batch_requests),'model_server_busy_fraction':service_wall/wall,
            'busy_fraction_note':'server compute wall span, not GPU kernel utilization'}
    if len({g['games'] for g in summary.values()})!=1:raise ValueError('condition coverage differs')
    for name,group in summary.items():
        group['throughput_ratio_vs_legacy']=group['games_per_hour']/summary['legacy_1']['games_per_hour']
    games=sorted({k[0] for k in episodes});seeds=sorted({k[1] for k in episodes});conditions=['legacy_1','eval_1','eval_2','eval_4']
    score_rows=[]
    for game in games:
        score_rows.append({'game':game,**{condition:[episodes[game,seed,condition]['raw_score'] for seed in seeds] for condition in conditions}})
    profiles=json.loads((folder/'bottleneck-profile.json').read_text())
    profile_pairs=[]
    for case in sorted({r['case'] for r in profiles}):
        pair={r['mode']:r for r in profiles if r['case']==case}
        old,new=pair['legacy'],pair['evaluation']
        profile_pairs.append({'case':case,'same_response':old['response']==new['response'],
            'legacy_generation_s':old['profile']['generate_wall_s'],'eval_generation_s':new['profile']['generate_wall_s'],
            'legacy_output_tokens':old['usage']['completion_tokens'],'eval_output_tokens':new['usage']['completion_tokens'],
            'legacy_score_copy_s':old['profile']['score_and_token_copy_s'],
            'legacy_forward':old['forward'],'eval_forward':new['forward']})
    report={'status':status,'summary':summary,'scores_by_game':score_rows,'seeds':seeds,'profile_pairs':profile_pairs,
        'limits':['two seeds per game; not a significance claim','raw scores not averaged across games',
            'same policy/harness/precision; timing includes browser startup and IPC',
            'legacy reference runs the old decoder through the same IPC scaffold, not the old single-process program']}
    dump(out/'comparison.json',report)
    lines=['# 정책712 평가 전용 경로·게임 병렬 실행 실측','',
        'RTX Pro6000, 같은 정책·하네스·정밀도·게임 시드. 환경 시작/IPC 포함, 모델 로드·warm-up 제외. 공식 Kaggle 점수가 아니다.','',
        '| 조건 | 게임/시간 | 처리량 배율 | 요청/s | token/s | 요청 p50 / p95(s) | queue p95(s) | 시작 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(value):return '—' if value is None else f'{value:.3f}'
    for name in conditions:
        r=summary[name]
        lines.append(f"|{name}|{r['games_per_hour']:.1f}|{r['throughput_ratio_vs_legacy']:.2f}|{r['requests_per_s']:.3f}|{r['tokens_per_s']:.1f}|{fmt(r['latency_p50_s'])} / {fmt(r['latency_p95_s'])}|{fmt(r['queue_p95_s'])}|{r['started']}/{r['games']}|")
    lines+=['','같은 게임의 두 시드 원점수다. 미측정값을0점으로 바꾸지 않는다.','',
        '| 게임 | legacy_1 | eval_1 | eval_2 | eval_4 |','|---|---|---|---|---|']
    for r in score_rows:
        lines.append('|'+r['game']+'|'+'|'.join(' · '.join('미측정' if v is None else str(v) for v in r[c]) for c in conditions)+'|')
    lines+=['','각 게임2시드의 결과이며 통계적으로 확정된 개선으로 해석하지 않는다. 지연과 게임 점수가 나빠진 설정은 처리량 증가만으로 권장하지 않는다.','']
    (out/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True);analyze(args.folder,args.out)
