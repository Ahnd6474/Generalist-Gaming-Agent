"""Verified policy712 feedback probe and paired live-harness report."""
import argparse,collections,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'kaggle'))
from pipeline_common import dump


def analyze(folder,out):
    status=json.loads((folder/'status.json').read_text());probe_status=json.loads((folder/'probe/status.json').read_text())
    assert status['status']==probe_status['status']=='complete'
    assert status['adapter_digest']==probe_status['adapter_digest']
    assert status['weights_unchanged'] and probe_status['weights_unchanged']
    rows=json.loads((folder/'live-results.json').read_text());probe=json.loads((folder/'probe/feedback-probe.json').read_text())
    groups=collections.defaultdict(list);pg=collections.defaultdict(list)
    for r in rows:groups[r['game'],r['condition']].append(r)
    for r in probe:pg[r['kind'],r['variant']].append(r)
    games=[];numeric=collections.Counter()
    for game in sorted({r['game'] for r in rows}):
        item={'game':game}
        for condition in ('baseline','freshness'):
            values=sorted(groups[game,condition],key=lambda x:x['seed'])
            item[condition]={'scores':[r['raw_score'] for r in values],'seeds':[r['seed'] for r in values],
                'started':sum(r['started'] for r in values),'model_skip':sum(r['action_audit']['categories'].get('model_skip',0) for r in values),
                'accepted_inputs':sum(r['action_audit']['accepted_non_skip_inputs'] for r in values),
                'fallback':sum(r['fallback_steps'] for r in values),'details':[r['last_details'] for r in values]}
        for a,b in zip(item['baseline']['scores'],item['freshness']['scores']):
            numeric['missing' if a is None or b is None else 'improved' if b>a else 'regressed' if b<a else 'equal']+=1
        games.append(item)
    probes=[]
    for (kind,variant),values in pg.items():
        probes.append({'kind':kind,'variant':variant,'n':len(values),'valid':sum(r['valid'] for r in values),
            'skip':sum(r['skip'] for r in values)})
    report={'status':status,'games':games,'probe':probes,'numeric_score_pairs':dict(numeric),
        'scope':'same policy, two seeds per game; existing public visual controllers enabled in both conditions'}
    dump(out/'comparison.json',report)
    lines=['# 정책712 압축 피드백 하네스 실제64판 결과','',
        '정책 가중치 고정·RTX Pro6000·Internet OFF. 같은 시드1905001·1905002에서 기존/압축 피드백 하네스를 비교했다. 공식 Kaggle 점수가 아니다.','',
        '| 게임 | 기존 원점수 | 압축 원점수 | 기존→압축 model skip | 시작(각2판) |',
        '|---|---|---|---:|---|']
    def scores(values):return ' · '.join('미측정' if x is None else str(x) for x in values)
    for g in games:
        a,b=g['baseline'],g['freshness']
        lines.append(f"|{g['game']}|{scores(a['scores'])}|{scores(b['scores'])}|{a['model_skip']}→{b['model_skip']}|{a['started']}→{b['started']}|")
    lines+=['','피드백 세부 조건의 같은 입력 재생성이다. 각 kind는4개 상태×4draw=16회다. invalid는 잘림/불완전 응답이며 skip 감소와 별도로 확인한다.','',
        '| 입력 종류 | 조건 | skip / 전체 | 완료 응답 |','|---|---|---:|---:|']
    for r in probes:lines.append(f"|{r['kind']}|{r['variant']}|{r['skip']}/{r['n']}|{r['valid']}/{r['n']}|")
    lines+=['','모델 자체 기억/전략 능력 향상이나 새 학습의 결과가 아니다. 공개 화면 기반 controller가 두 조건 모두에서 활성화돼 있다. 두 시드만으로 통계적 일반화를 주장하지 않는다.','']
    (out/'comparison.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'games':games,'probe':probes,'numeric_pairs':dict(numeric)},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True);analyze(args.folder,args.out)
