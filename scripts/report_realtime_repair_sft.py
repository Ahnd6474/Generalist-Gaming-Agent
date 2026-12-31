"""Only publish completed actual-game results and verified learned head files."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));OUT=ROOT/'.tools/realtime-repair-sft-v1'


def report():
    from scripts.run_human_mixed_sft import sha
    from scripts.watch_branch_sft_round import dump
    root=OUT/'output';read=lambda n:json.loads((root/n).read_text())
    state=read('status.json');comp=read('comparison.json');focus=read('focused/comparison.json')
    if state.get('status')!='complete' or state.get('ppo_enabled') is not False:raise ValueError('complete SFT-only run required')
    if any(len(comp[a])!=38 or len(focus[a])!=10 for a in ['before','after']):raise ValueError('incomplete96 episode comparison')
    ckpt=root/'checkpoints/sft-final';cert=read('checkpoints/sft-final/checkpoint.json')
    for name,digest in cert['files_sha256'].items():
        p=(ckpt/name).resolve()
        if not p.is_relative_to(ckpt.resolve()) or sha(p)!=digest:raise ValueError('checkpoint file differs')
    policy=read('checkpoints/sft-final/policy.json');initial=json.loads((OUT/'selection.json').read_text())['trainable_sha256']
    for table in [comp,focus]:
        if table['before_weights_sha256']!=initial or table['after_weights_sha256']!=policy['trainable_sha256']:raise ValueError('weights/comparison mismatch')
    point=read('checkpoints/sft-final/point_head.json');motion=read('checkpoints/sft-final/target_motion_head.json')
    if point['trunk_sha256']!=policy['trainable_sha256'] or sha(ckpt/'point_head.safetensors')!=point['file_sha256'] or sha(ckpt/'target_motion_head.safetensors')!=motion['file_sha256']:raise ValueError('head manifest differs')
    valid=[g for g in comp['games'] if g['normalized_delta'] is not None];means={}
    for arm in ['before','after']:
        table={(r['game'],r['seed']):r for r in comp[arm]};values=defaultdict(list)
        for game in valid:
            for pair in game['paired_seeds']:
                if pair['valid_score_pair']:values[game['game']].append(table[(game['game'],pair['seed'])]['normalized_score'])
        means[arm]=statistics.mean(statistics.mean(v) for v in values.values()) if values else None
    cases=read('goal-behavior-analysis.json')['cases'];controls=read('repair-control-analysis.json')['cases'];summary={}
    for game in ['general_tower_v2','general_target_v1']:
        summary[game]={}
        for arm in ['before','after']:
            a=[r for r in cases if r['game']==game and r['arm'].startswith(arm+'-')]
            c=[r for r in controls if r['game']==game and r['arm'].startswith(arm+'-')]
            if len(a)!=6 or len({r['seed'] for r in a})!=6:raise ValueError('six seed comparison missing')
            summary[game][arm]={'started':sum(r['started'] for r in a),'raw_scores':[r['raw_score'] for r in a],
                'any_tower':sum(r['max_towers']>0 for r in a),'pre_wave_placement':sum(r['pre_wave_placement'] for r in a),
                'kill_points':[r['max_kill_points'] for r in a],'hits':[r['max_hits'] for r in a],'misses':[r['max_misses'] for r in a],
                'first_placement_s':[r['first_placement_s'] for r in a],'repeated_steps':sum(r.get('repeated_steps') or 0 for r in a),
                'head_accepted':sum(r['head_accepted'] for r in c),'tap_normalizations':sum(r['tap_normalizations'] for r in c),
                'motion_head_accepted':sum(r['motion_head_accepted'] for r in c),
                'uncertainty_handoffs':sum(r['uncertainty_handoffs'] for r in c)}
    value={'policy':policy['policy_version'],'steps':state['sft_optimizer_steps'],'training_complete':state['sft_training_complete'],
        'overall':comp['summary'],'valid_paired_game_mean':means,'focus':summary,'point_head':point,'target_motion_head':motion,
        'checkpoint_files_verified':True,'official_score':False,'ppo_enabled':False,'default_policy_promoted':False}
    dump(OUT/'result-summary.json',value)
    text=['# 실시간 입력 교정·native MSE SFT 결과','',
        f"정책1110→{policy['policy_version']}, SFT{state['sft_optimizer_steps']}단계, 전후96판 완료. PPO는 실행하지 않았다.",'',
        '두 평가 모두 같은 탭 해제·공개 추적 불확실성 하네스를 사용했다. MSE head는 학습 후 검증 기준을 통과한 경우에만 활성화한다. 공식 대회 점수가 아니다.', '',
        f"유효 대응 게임 평균: {means['before']} → {means['after']}. 전체 요약: {comp['summary']}",'',
        '| 게임 | 시작 전/후 | 점수 전 | 점수 후 | 반복 전/후 |','|---|---|---|---|---|']
    for game,arms in summary.items():
        b,a=arms['before'],arms['after'];text.append(f"| {game} | {b['started']}/6 → {a['started']}/6 | {b['raw_scores']} | {a['raw_scores']} | {b['repeated_steps']} → {a['repeated_steps']} |")
    text+=['',f"Tower 실제 처치 점수: {summary['general_tower_v2']['before']['kill_points']} → {summary['general_tower_v2']['after']['kill_points']}.",
        f"좌표 head 활성={point.get('enabled')}, Target native MSE head 활성={motion['enabled']}.",
        '', '실제 head 적용·추적 복구·탭 정규화 수는 result-summary.json과 repair-control-analysis.json에 보존했다. 기본 정책은 자동 교체하지 않는다.']
    (ROOT/'docs/realtime_repair_sft_results.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return value


def wait():
    from scripts.watch_branch_sft_round import dump
    deadline=time.monotonic()+20*3600
    while time.monotonic()<deadline:
        path=OUT/'round-state.json';s=json.loads(path.read_text()) if path.exists() else {}
        if s.get('phase')=='finished':
            r=report();dump(OUT/'report-state.json',{'phase':'complete','policy':r['policy'],'report':'docs/realtime_repair_sft_results.md','ppo_enabled':False});return
        status=s.get('kernel_status',{}).get('status')
        if s.get('phase')=='blocked' or status in {'ERROR','CANCELLED','CANCELED','CANCEL_ACKNOWLEDGED'}:
            dump(OUT/'report-state.json',{'phase':'blocked','automatic_retry':False,'no_improvement_claim':True});return
        dump(OUT/'report-state.json',{'phase':'waiting-for-verified-output','kernel_status':status});time.sleep(60)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args();wait() if a.wait else report()
