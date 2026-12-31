"""Report actual input state/controller use and package original Pong observations."""
from collections import Counter
import json
from pathlib import Path
import statistics
import zipfile


def export(out,cfg):
    out=Path(out);cases=[];folders=[]
    for arm in ['before-human','after-human']:
        for seed in cfg['eval_seeds']:
            folder=out/f'{arm}-general_pong_v1-{seed}';folders.append(folder)
            ep=json.loads((folder/'episode.json').read_text())
            rows=[json.loads(s) for s in (folder/'transitions.jsonl').read_text().splitlines() if s]
            last=rows[-1]['reading_after'];sources=Counter(r['action'].get('meta',{}).get('source','unspecified') for r in rows)
            cases.append({'arm':arm,'seed':seed,'policy':ep['policy_version'],'player_score':last.get('value'),
                'opponent_score':last.get('details',{}).get('opponent'),'game_s':ep['render_stats']['game_s'],
                'state':last.get('state'),'tools':dict(Counter(r['action']['tool'] for r in rows)),
                'sources':dict(sources),'observations':len(rows),
                'observations_with_held_keys':sum(bool(r['observation']['held'].get('keys')) for r in rows),
                'median_decision_latency_s':statistics.median(r['inference_s'] for r in rows),
                'driver_error':ep.get('driver_error'),'input_timeouts':ep['render_stats'].get('input_timeouts')})
    (out/'control-analysis.json').write_text(json.dumps({'cases':cases,'continuous_video':False,
        'scope':'native readings and actual input/controller trace; no invented frames or ball contact counts'},indent=2)+'\n')
    text=['# Pong 입력·수비 비교','', '내 점수뿐 아니라 상대 점수와 실제 제어 경로를 비교한다. 공식 점수가 아니다.','',
        '| 단계 | 시드 | 내 점수:상대 | move | sequence | 키 유지 관측/전체 |','|---|---|---|---:|---:|---|']
    for r in cases:text.append(f"| {r['arm']} | {r['seed']} | {r['player_score']}:{r['opponent_score']} | {r['tools'].get('move',0)} | {r['tools'].get('sequence',0)} | {r['observations_with_held_keys']}/{r['observations']} |")
    text+=['','원본은 pong-original-observations.zip에 저장했다. 관측 사이 프레임은 생성하지 않았다.']
    (out/'control-analysis.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    with zipfile.ZipFile(out/'pong-original-observations.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for folder in folders:
            for p in [folder/'episode.json',folder/'transitions.jsonl',*sorted((folder/'images').glob('*'))]:
                if p.is_file():z.write(p,p.relative_to(out).as_posix())
