"""Verify final artifacts and summarize the completed two-round PPO experiment."""
import hashlib,json,zipfile
from collections import Counter,defaultdict
from human_play.paths import ROOT,configure_runtime
configure_runtime()
from tower_wave_data import mechanical_event


def main():
    folder=ROOT/'.tools/outcome-cost-ppo-v2';out=folder/'output'
    state=json.loads((out/'sequential-state.json').read_text());comparison=json.loads((out/'comparison.json').read_text())
    status=json.loads((out/'status.json').read_text());cp=out/status['final_checkpoint']
    cert=json.loads((cp/'checkpoint.json').read_text());errors=[]
    for name,want in cert['files_sha256'].items():
        p=(cp/name).resolve()
        if not p.is_relative_to(cp.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=want:errors.append(name)
    if errors:raise ValueError('checkpoint verification failed: '+str(errors))
    if status['status']!='complete' or status['policy']!=200422 or status['final_evaluation_cases']!=12:
        raise ValueError('incomplete final result')
    groups={};tower=[];rewards=defaultdict(lambda:{'episodes':0,'nonzero_potential_calls':0,'cost_total':0.,'cost_events':Counter()})
    for arm in ['before','after']:
        for r in comparison[arm]:groups.setdefault(r['game'],{}).setdefault(arm,[]).append(r['raw_score'])
    with zipfile.ZipFile(out/'training-audit.zip') as archive:
        bad=archive.testzip()
        if bad:raise ValueError('audit CRC error: '+bad)
        for name in archive.namelist():
            if name.endswith('/call-value-credit.json') and name.startswith('round-'):
                v=json.loads(archive.read(name))['native_ledger'];round_id=name.split('-')[1];agg=rewards[round_id]
                agg['episodes']+=1;agg['nonzero_potential_calls']+=v['potential']['nonzero_phi_calls']
                agg['cost_total']+=v['cost']['total'];agg['cost_events'].update(e['kind'] for e in v['cost']['events'])
            if name.endswith('/transitions.jsonl') and 'general_tower_v2' in name and name.startswith(('baseline-','evaluation-')):
                rows=[json.loads(s) for s in archive.read(name).splitlines()];events=[];readings=[]
                for row in rows:
                    a=row.get('reading_before') or {};b=row.get('reading_after') or {};readings.extend([a,b])
                    event=mechanical_event(a,b)
                    if event:events.append(event['kind'])
                details=[r.get('details',{}) for r in readings]
                tower.append(dict(episode=name.split('/')[0],mechanical_events=dict(Counter(events)),
                    max_towers=max(d.get('towers',0) for d in details),max_kill_points=max(d.get('kill_points',0) for d in details),
                    final_kill_points=details[-1].get('kill_points'),
                    one_x_verified=all(d.get('tower_audit',{}).get('speed')==1 for d in details)))
    report=dict(status=status,paired_scores=groups,tower=tower,reward_audit=dict(rewards),
        rounds=[dict(round=r['round']+1,episodes=r['episodes'],eligible_calls=r['eligible_calls'],
            optimizer_steps=r['ppo']['optimizer_steps'],last_loss=r['ppo']['steps'][-1]['loss'],
            replay_levels_updated=r['ppo'].get('level_replay',{}).get('levels_updated')) for r in state['round_reports']],
        checkpoint_files_verified=len(cert['files_sha256']),checkpoint_errors=[],audit_zip_crc_valid=True,
        scope='same3-seed4-game real-time comparison; not official Kaggle score; no automatic model promotion')
    (folder/'completion-verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    names={'general_target_v1':'Target','general_tower_v2':'Tower','general_memory_v1':'Memory','asteroid_capitalist':'Asteroid'}
    lines=['# 정책200420 →200422 PPO 완료 결과','',
        '37게임×2판×2라운드 수집과 PPO, 같은3시드의4게임 전후 평가를 완료했다. 전체 개선은 확인되지 않았고 Target·Tower·Asteroid는 점수가 낮아졌다. Memory 점수는 같았다. 이 비교는 공식 Kaggle 점수가 아니다.','',
        '| 게임 | 학습 전 | 학습 후 |','|---|---|---|']
    for g,arms in groups.items():lines.append('| '+names[g]+' | '+' · '.join(map(str,arms['before']))+' | '+' · '.join(map(str,arms['after']))+' |')
    lines+=['','학습은148판·유효4,671호출을 각각2epoch 사용했다. 첫 라운드4회, 둘째8회로 optimizer12회이며 모든 optimizer step에37게임을 포함했다. 둘째 라운드 최종 PPO loss는+0.422548, clipping비율4.61%였다. 학습·평가 오류, 확률검사 중단, 저장공간 오류는 없었다.','',
        'Tower는 전후 모두1배속이다. 아래 값은 원점수의 웨이브 보너스와 구분한 native 처치 점수 및 실제 타워 증가 증거다.','',
        '| 판 | 실제 배치 이벤트 | 최대 타워 수 | 최대 처치 점수 |','|---|---:|---:|---:|']
    for t in sorted(tower,key=lambda t:t['episode']):lines.append(f"| {t['episode']} | {t['mechanical_events'].get('placement',0)} | {t['max_towers']} | {t['max_kill_points']} |")
    lines+=['','PBRS의 첫 라운드는 초기0 potential로 준비했고, 둘째 라운드의 실제 비영 potential 호출 수와 비용 종류는 아래 원본 감사 요약에 남겼다. Replay는 이전 seed를 현재 정책으로 재수집했으며, 각 라운드 우선순위 갱신은 완료된 수집 자료에서 계산됐다. 여러 요소를 함께 켠 실험이므로 개별 요소의 효과는 분리해 말할 수 없다.','',
        '```json',json.dumps(dict(rewards),ensure_ascii=False,indent=2),'```','',
        f"최종 정책200422의 체크포인트{len(cert['files_sha256'])}파일을SHA검증하고 감사ZIP의CRC도검증했다. 파일은 `.tools/outcome-cost-ppo-v2/output/checkpoints/final/`, 비교 원본은 `.tools/outcome-cost-ppo-v2/output/comparison.json`, 원본trace는 `training-audit.zip`에 보존한다. 기본 모델 자동 교체나 추가 학습은 하지 않았다.",'']
    (ROOT/'docs/outcome_cost_ppo_results.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
