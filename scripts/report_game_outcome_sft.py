"""Summarize only completed, downloaded paired SFT results and verified weights."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/game-outcome-sft-v2'


def report():
    from scripts.run_human_mixed_sft import sha
    from scripts.watch_branch_sft_round import dump
    result=OUT/'output';state=json.loads((result/'status.json').read_text())
    comparison=json.loads((result/'comparison.json').read_text());loss=json.loads((result/'loss-comparison.json').read_text())
    focus=json.loads((result/'focused/comparison.json').read_text())
    controls=json.loads((result/'focus-control-analysis.json').read_text())['cases']
    if state.get('status')!='complete' or state.get('ppo_enabled') is not False:raise ValueError('finished SFT-only experiment required')
    if len(comparison['before'])!=76 or len(comparison['after'])!=76 or len(focus['before'])!=8 or len(focus['after'])!=8:
        raise ValueError('incomplete actual paired evaluation')
    checkpoint=result/'checkpoints/sft-final';cert=json.loads((checkpoint/'checkpoint.json').read_text())
    for name,digest in cert['files_sha256'].items():
        path=(checkpoint/name).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or sha(path)!=digest:raise ValueError('downloaded checkpoint differs')
    policy=json.loads((checkpoint/'policy.json').read_text())
    if policy['trainable_sha256']!=comparison['after_weights_sha256']:raise ValueError('report and checkpoint weights differ')
    if comparison['before_weights_sha256']!=json.loads((OUT/'selection.json').read_text())['trainable_sha256']:
        raise ValueError('baseline weights differ')
    valid=[g for g in comparison['games'] if g['normalized_delta'] is not None]
    means={}
    # Mean the exact valid pairs within each game, then weight games equally.
    for arm in ['before','after']:
        by=defaultdict(list)
        lookup={(r['game'],r['seed']):r for r in comparison[arm]}
        for game in valid:
            for pair in game['paired_seeds']:
                if pair['valid_score_pair']:by[game['game']].append(lookup[(game['game'],pair['seed'])]['normalized_score'])
        means[arm]=statistics.mean(statistics.mean(v) for v in by.values())
    focus_summary={}
    for game in ['general_tower_v2','general_target_v1']:
        value={}
        for arm in ['before','after']:
            rows=[r for r in controls if r['game']==game and r['arm'].startswith(arm+'-')]
            if len(rows)!=6 or len({r['seed'] for r in rows})!=6:raise ValueError('need six distinct focus seeds per arm')
            value[arm]={'seeds':6,'started':sum(r['started'] for r in rows),
                'raw_scores':[r['raw_score'] for r in rows],
                'any_tower':sum((r.get('max_towers') or 0)>0 for r in rows),
                'any_wave':sum((r.get('max_wave') or 0)>0 for r in rows),
                'any_kill_points':sum((r.get('max_kill_points') or 0)>0 for r in rows),
                'repeated_steps':sum(r.get('repeated_steps') or 0 for r in rows),
                'fallback_steps':sum(r.get('fallback_steps') or 0 for r in rows),
                'native_hits':[r.get('max_hits') for r in rows],
                'native_misses':[r.get('max_misses') for r in rows]}
        focus_summary[game]=value
    summary={'initial_policy':1110,'final_policy':policy['policy_version'],'sft_optimizer_steps':state['sft_optimizer_steps'],
        'sft_training_complete':state['sft_training_complete'],'overall':comparison['summary'],
        'equal_game_mean_of_same_valid_pairs':means,'focus_six_seeds':focus_summary,
        'loss_panels':loss['panels'],'checkpoint_files_verified':True,'ppo_enabled':False,
        'official_kaggle_score':False,'default_policy_automatically_promoted':False,
        'old1731_is_same_fresh_seed_comparator':False}
    dump(OUT/'result-summary.json',summary)
    lines=['# 조작·결과 사람 자료 혼합 SFT 결과','',
        f"정책1110 → 정책{policy['policy_version']}, 실제 optimizer {state['sft_optimizer_steps']}단계. 전체 학습 완료={state['sft_training_complete']}. PPO는 실행하지 않았다.",
        '', '전체38게임×2시드 전후152판, Tower·Target 추가4시드 전후16판을 모두 확인했다. 공식 대회 점수가 아니다.', '',
        f"대응 유효 쌍만 사용한 게임별 동일 가중 평균: {means['before']:.6f} → {means['after']:.6f}.",
        '', 'Tower·Target의 아래 각6시드는 같은1110과 새 SFT 모델의 대응 비교다. 이전1731의 다른 시드 결과와 직접 동률 비교하지 않는다.', '',
        '| 게임 | 시작 전/후 | 원점수 전 | 원점수 후 | 반복 전/후 |','|---|---|---|---|---|']
    for game,arms in focus_summary.items():
        b,a=arms['before'],arms['after']
        lines.append(f"| {game} | {b['started']}/6 → {a['started']}/6 | {b['raw_scores']} | {a['raw_scores']} | {b['repeated_steps']} → {a['repeated_steps']} |")
    b,a=focus_summary['general_tower_v2']['before'],focus_summary['general_tower_v2']['after']
    lines.append(f"\nTower: 타워 배치 {b['any_tower']}/6 → {a['any_tower']}/6, 웨이브 진입 {b['any_wave']}/6 → {a['any_wave']}/6, 처치 점수 발생 {b['any_kill_points']}/6 → {a['any_kill_points']}/6.\n")
    lines += ['', '게임별 전체 점수는 [실제 플레이 비교](../.tools/game-outcome-sft-v2/output/analysis.md), 출처/진단 성격별 CE와 행동·좌표 필드는 [고정 loss 비교](../.tools/game-outcome-sft-v2/output/loss-comparison.md)를 확인한다.',
        '', '학습 자료 진단 loss와 화면 중복 진단은 독립 검증으로 해석하지 않는다. 점수 누락은0점으로 바꾸지 않았으며 모델을 기본 정책으로 자동 교체하지 않았다. 체크포인트는 모든 manifest 파일 SHA를 확인했다.']
    (ROOT/'docs/game_outcome_sft_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='loss_panels'},ensure_ascii=False,indent=2))
    return summary


def wait_for_verified_download():
    from scripts.watch_branch_sft_round import dump
    deadline=time.monotonic()+20*3600
    while time.monotonic()<deadline:
        path=OUT/'round-state.json';state=json.loads(path.read_text()) if path.exists() else {}
        phase=state.get('phase');status=state.get('kernel_status',{}).get('status')
        if phase=='finished':
            summary=report()
            dump(OUT/'report-state.json',{'phase':'complete','final_policy':summary['final_policy'],
                'local_report':'docs/game_outcome_sft_results.md','ppo_enabled':False});return
        if status in {'ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'} or phase=='blocked':
            dump(OUT/'report-state.json',{'phase':'blocked','kernel_status':status,
                'reason':'run did not complete; no comparison or improved-score claim','automatic_retry':False});return
        dump(OUT/'report-state.json',{'phase':'waiting-for-complete-verified-output','last_monitor_check':state.get('checked_at'),
            'kernel_status':status,'network_or_GPU_mutations':False})
        time.sleep(60)
    dump(OUT/'report-state.json',{'phase':'wait-timeout','automatic_retry':False})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    wait_for_verified_download() if args.wait else report()
