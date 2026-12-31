"""Verify downloaded short correction SFT and report actual gameplay, not teacher scores."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'.tools/goal-chain-sft-v1'


def report():
    from scripts.run_human_mixed_sft import sha
    from scripts.watch_branch_sft_round import dump
    result=OUT/'output'
    read=lambda name:json.loads((result/name).read_text(encoding='utf-8'))
    state=read('status.json');comparison=read('comparison.json');focus=read('focused/comparison.json')
    loss=read('loss-comparison.json');cases=read('goal-behavior-analysis.json')['cases']
    if state.get('status')!='complete' or state.get('ppo_enabled') is not False:
        raise ValueError('complete SFT-only result required')
    if any(len(comparison[a])!=38 or len(focus[a])!=10 for a in ['before','after']):
        raise ValueError('all96 actual evaluation episodes must finish')
    baseline=json.loads((OUT/'selection.json').read_text())['trainable_sha256']
    for table in [comparison,focus]:
        if table['before_weights_sha256']!=baseline:raise ValueError('evaluation did not start at selected1110')
    checkpoint=result/'checkpoints/sft-final';cert=read('checkpoints/sft-final/checkpoint.json')
    for name,digest in cert['files_sha256'].items():
        path=(checkpoint/name).resolve()
        if not path.is_relative_to(checkpoint.resolve()) or sha(path)!=digest:
            raise ValueError('downloaded checkpoint differs')
    policy=read('checkpoints/sft-final/policy.json')
    if any(table['after_weights_sha256']!=policy['trainable_sha256'] for table in [comparison,focus]):
        raise ValueError('comparison differs from final checkpoint')
    valid=[g for g in comparison['games'] if g['normalized_delta'] is not None]
    means={}
    for arm in ['before','after']:
        by=defaultdict(list);lookup={(r['game'],r['seed']):r for r in comparison[arm]}
        for game in valid:
            for pair in game['paired_seeds']:
                if pair['valid_score_pair']:by[game['game']].append(lookup[(game['game'],pair['seed'])]['normalized_score'])
        means[arm]=statistics.mean(statistics.mean(v) for v in by.values()) if by else None
    focused={}
    for game in ['general_tower_v2','general_target_v1']:
        focused[game]={}
        for arm in ['before','after']:
            rows=[r for r in cases if r['game']==game and r['arm'].startswith(arm+'-')]
            if len(rows)!=6 or len({r['seed'] for r in rows})!=6:raise ValueError('six distinct seeds per arm required')
            focused[game][arm]={'seeds':6,'started':sum(r['started'] for r in rows),
                'raw_scores':[r['raw_score'] for r in rows],
                'native_hits':[r['max_hits'] for r in rows],'native_misses':[r['max_misses'] for r in rows],
                'any_tower':sum(r['max_towers']>0 for r in rows),
                'placement_before_wave':sum(r['pre_wave_placement'] for r in rows),
                'any_kill_points':sum(r['max_kill_points']>0 for r in rows),
                'max_kill_points':[r['max_kill_points'] for r in rows],
                'last_lives':[r['last_lives'] for r in rows],
                'restarts_with_progress_loss':sum(r['restarts_with_progress_loss'] for r in rows),
                'tower_removals_with_gold_refund':sum(r['tower_removals_with_gold_refund'] for r in rows),
                'repeated_steps':sum(r.get('repeated_steps') or 0 for r in rows),
                'unique_start_ui_results':sum(r['unique_start_ui_results'] for r in rows),
                'start_center_clicked':sum(r['start_center_clicked'] for r in rows),
                'start_box_clicked':sum(r['start_box_clicked'] for r in rows),
                'start_confirmed_after_result':sum(r['start_confirmed_after_result'] for r in rows)}
    summary={'initial_policy':1110,'final_policy':policy['policy_version'],
        'sft_optimizer_steps':state['sft_optimizer_steps'],'sft_training_complete':state['sft_training_complete'],
        'overall':comparison['summary'],'equal_game_mean_of_same_valid_pairs':means,
        'focus_six_seeds':focused,'loss_panels':loss['panels'],'checkpoint_files_verified':True,
        'ppo_enabled':False,'official_kaggle_score':False,'default_policy_automatically_promoted':False}
    dump(OUT/'result-summary.json',summary)
    lines=['# 실제 처치·UI 좌표 연결 교정 SFT 결과','',
        f"정책1110 → 정책{policy['policy_version']}, optimizer {state['sft_optimizer_steps']}단계. 전체 학습 완료={state['sft_training_complete']}. PPO는 실행하지 않았다.",'',
        '전체38게임1시드 전후76판과 Tower·Target 추가5시드 전후20판을 모두 확인했다. 전체 게임은 퇴행 점검용이며 공식 대회 점수가 아니다.', '',
        f"유효한 동일 시드 쌍만 사용한 게임별 동일 가중 평균: {means['before']} → {means['after']}.",'',
        '| 게임 | 시작 전/후 | 원점수 전 | 원점수 후 | 반복 행동 전/후 |', '|---|---|---|---|---|']
    for game,arms in focused.items():
        b,a=arms['before'],arms['after']
        lines.append(f"| {game} | {b['started']}/6 → {a['started']}/6 | {b['raw_scores']} | {a['raw_scores']} | {b['repeated_steps']} → {a['repeated_steps']} |")
    b,a=focused['general_tower_v2']['before'],focused['general_tower_v2']['after']
    lines += ['', f"Tower: 배치 {b['any_tower']}/6 → {a['any_tower']}/6, 웨이브 전 배치 {b['placement_before_wave']}/6 → {a['placement_before_wave']}/6, 실제 처치 점수 발생 {b['any_kill_points']}/6 → {a['any_kill_points']}/6.",
        f"처치 점수 전={b['max_kill_points']}, 후={a['max_kill_points']}. 마지막 생명 전={b['last_lives']}, 후={a['last_lives']}.",
        f"진행 소실 재시작 {b['restarts_with_progress_loss']} → {a['restarts_with_progress_loss']}, 판매 정황 {b['tower_removals_with_gold_refund']} → {a['tower_removals_with_gold_refund']}."]
    b,a=focused['general_target_v1']['before'],focused['general_target_v1']['after']
    lines += ['', f"Target: 실제 unique START UI 결과 {b['unique_start_ui_results']} → {a['unique_start_ui_results']}, 그 중심을 클릭 {b['start_center_clicked']} → {a['start_center_clicked']}, 결과 후 시작 확인 {b['start_confirmed_after_result']} → {a['start_confirmed_after_result']}.",
        f"실제 명중 전={b['native_hits']}, 후={a['native_hits']}. 오발 전={b['native_misses']}, 후={a['native_misses']}.",
        '조회하지 않은 경우는 UI 결과 추종 성공으로 계산하지 않았다. Tower 웨이브 보너스를 실제 처치로 계산하지 않았다.', '',
        '게임별 [실제 플레이](../.tools/goal-chain-sft-v1/output/analysis.md), [고정 loss 비교](../.tools/goal-chain-sft-v1/output/loss-comparison.md), [행동 근거](../.tools/goal-chain-sft-v1/output/goal-behavior-analysis.json).', '',
        '새 교정 검증은 별도 에피소드·해상도다. 기존 자료 중 화면 중복 진단과 학습 표본 진단은 독립 검증과 구분한다. 누락 점수는0으로 바꾸지 않았다. 기본 정책은 자동 교체하지 않았다.']
    (ROOT/'docs/goal_chain_sft_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='loss_panels'},ensure_ascii=False,indent=2))
    return summary


def wait():
    from scripts.watch_branch_sft_round import dump
    deadline=time.monotonic()+20*3600
    while time.monotonic()<deadline:
        path=OUT/'round-state.json';state=json.loads(path.read_text()) if path.exists() else {}
        phase=state.get('phase');status=state.get('kernel_status',{}).get('status')
        if phase=='finished':
            summary=report();dump(OUT/'report-state.json',{'phase':'complete','final_policy':summary['final_policy'],
                'local_report':'docs/goal_chain_sft_results.md','ppo_enabled':False});return
        if status in {'ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'} or phase=='blocked':
            dump(OUT/'report-state.json',{'phase':'blocked','kernel_status':status,'automatic_retry':False,
                'reason':'run did not complete; no comparison or improvement claim'});return
        dump(OUT/'report-state.json',{'phase':'waiting-for-verified-output','kernel_status':status,
            'last_monitor_check':state.get('checked_at'),'network_or_GPU_mutations':False})
        time.sleep(60)
    dump(OUT/'report-state.json',{'phase':'wait-timeout','automatic_retry':False})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    wait() if a.wait else report()
