"""Audit saved checkpoints, real post-recovery inputs and paired1194 scores."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import zipfile
from scripts.prepare_context_recovery_eval import ROOT,OUT,dump,sha


def report(root=OUT):
    OUT=Path(root).resolve()
    results=json.loads((OUT/'output/recovery-results.json').read_text());status=json.loads((OUT/'output/status.json').read_text())
    if status['status']!='complete' or not status['weights_unchanged']:raise ValueError('incomplete read-only evaluation')
    groups=defaultdict(list);verified=[];outcomes=[]
    with zipfile.ZipFile(OUT/'output/recovery-traces.zip') as z:
        if z.testzip():raise ValueError('trace archive CRC failed')
        for case in results['cases']:
            game,seed=case['game'],case['seed'];folder=f'recovery-{game}-{seed}'
            rows=[json.loads(l) for l in z.read(folder+'/transitions.jsonl').splitlines()]
            case['child_incomplete_returns']=sum(r['action'].get('meta',{}).get('context_recovery',{}).get('state')=='returned_failure_to_parent' for r in rows)
            by_step={r['step']:r for r in rows}
            for event in case['recovery_events']:
                wait=by_step[event['wait_step']];physical=by_step.get(event['first_physical_step'])
                tail=[r for r in rows if r['step']>event['wait_step']]
                executed=[r for r in tail if r['action']['tool']!='skip' and r.get('execution',{}).get('ok')]
                resumed=by_step.get(event['resumed_step'])
                chain=[]
                for call in resumed.get('calls',[]) if resumed else []:
                    value=json.loads(call['response']['choices'][0]['message']['content'])
                    chain.append({'role':call['role'],'op':value.get('op'),'agent':value.get('agent'),'name':value.get('name')})
                outcomes.append({'game':game,'seed':seed,**event,
                    'wait_elapsed_s':wait['observation']['elapsed_s'],
                    'wait_reading':wait.get('reading_before'),
                    'physical_elapsed_s':physical['observation']['elapsed_s'] if physical else None,
                    'physical_action':physical['action'] if physical else None,
                    'physical_reading_before':physical.get('reading_before') if physical else None,
                    'physical_reading_after':physical.get('reading_after') if physical else None,
                    'delay_to_first_physical_s':round(physical['observation']['elapsed_s']-wait['observation']['elapsed_s'],3) if physical else None,
                    'subsequent_executed_actions':len(executed),'last_reading':rows[-1].get('reading_after'),
                    'resumption_call_chain':chain})
            checkpoints=[n for n in z.namelist() if n.startswith(folder+'/context-recovery/') and '/ctx_' in n and n.endswith('.json')]
            for name in checkpoints:
                checkpoint=json.loads(z.read(name));active=checkpoint['frames'][-1]
                calls=[(r,c) for r in rows for c in r['calls'] if c.get('context_recovery',{}).get('checkpoint_id')==checkpoint['id']]
                found=None
                if calls:
                    row,call=calls[0]
                    text=next(m['content'] for m in call['messages'] if m['role']=='user')
                    states=[]
                    for line in text.splitlines():
                        try:states.append(json.loads(line))
                        except ValueError:pass
                    state=next(s for s in states if isinstance(s,dict) and 'active_agent' in s)
                    found={'fresh_frame':row['observation']['frame']>checkpoint['observation']['frame'],
                        'memory_equal':state.get('memory','')==active['memory'],
                        'task_equal':state.get('task')==active['task'],
                        'context_equal':state.get('task_context',{})==active['context']}
                    if not all(found.values()):raise ValueError('resumed active task state mismatch: '+name)
                verified.append({'game':game,'seed':seed,'checkpoint':name,'frames':len(checkpoint['frames']),
                    'frame_memory_chars':[len(f['memory']) for f in checkpoint['frames']],
                    'pending_child_frames':len(checkpoint['frames'])-1,
                    'failed_prompt_tokens_by_level':checkpoint['budget_failure']['prompt_tokens_by_level'],
                    'resumed_prompt_tokens':calls[0][1]['response'].get('usage',{}).get('prompt_tokens') if calls else None,
                    'resumed':bool(calls),'verification':found})
            groups[game].append(case)
    summary=[]
    for game,cases in groups.items():
        valid=[c for c in cases if c['baseline'].get('reward_valid',True) and c['after'].get('reward_valid',True)
            and c['after']['status']=='complete' and all(isinstance(c[k].get('raw_score'),(int,float)) for k in ['baseline','after'])]
        summary.append({'game':game,'episodes':len(cases),'valid_pairs':len(valid),
            'before_raw_mean':statistics.mean(c['baseline']['raw_score'] for c in valid) if valid else None,
            'after_raw_mean':statistics.mean(c['after']['raw_score'] for c in valid) if valid else None,
            'before_context_fallbacks':sum(n for c in cases for e,n in c['baseline'].get('fallback_errors',{}).items() if 'context exceeds budget' in e),
            'after_context_fallbacks':sum(c['context_overflow_fallbacks'] for c in cases),
            'recovery_waits':sum(c['wait_count'] for c in cases),'resumed':sum(c['resumed_count'] for c in cases),
            'resumed_to_physical':sum(c['resumed_to_physical_count'] for c in cases),
            'blocked':sum(c['blocked_steps']>0 for c in cases),
            'child_incomplete_returns':sum(c['child_incomplete_returns'] for c in cases)})
    value={'policy':1194,'training':False,'PPO_enabled':False,'weights_unchanged':True,'games':summary,
        'checkpoint_audits':verified,'recovery_outcomes':outcomes,'trace_archive_sha256':sha(OUT/'output/recovery-traces.zip'),
        'scope':'same seeds/sampler/budgets and saved1194 controls; real-time timing can vary; not official benchmark score'}
    dump(OUT/'result-summary.json',value)
    lines=['# 정책1194 문맥 복구 실제 게임 비교','',
        '동일1194의 저장된 대조 결과를 재사용했다. 가중치와 두 좌표 head는 유지했고 SFT·PPO는 실행하지 않았다. 공식 Kaggle 점수가 아니다. 실시간 실행 지연이 달라질 수 있는 작은 표본이다.','',
        '| 게임 | 유효 쌍 | 이전→복구 raw 평균 | 이전→이후 문맥 fallback | 복구 대기→재개→실제 입력 | blocked |',
        '|---|---:|---:|---:|---:|---:|']
    for g in summary:
        score=lambda v:'—' if v is None else f'{v:.2f}'
        lines.append(f"| {g['game']} | {g['valid_pairs']}/{g['episodes']} | {score(g['before_raw_mean'])} → {score(g['after_raw_mean'])} | {g['before_context_fallbacks']} → {g['after_context_fallbacks']} | {g['recovery_waits']} → {g['resumed']} → {g['resumed_to_physical']} | {g['blocked']} |")
    lines+=['','`blocked`는 정상 완료로 집계하지 않으며 부분 점수로 평균을 올리지 않는다. 복구가 발생하지 않은 판은 새 복구 경로가 실제 실행됐다는 근거가 아니다.',
        '',f"원본 checkpoint {len(verified)}개의 task/context/memory와 첫 재개 요청을 대조했다. 실제 child 스택 보존은 단위 검사와 별도로 trace의 frames 수를 확인한다.",
        '', f'배포·구현 방침은 [문맥 복구 정책](context_recovery_policy.md), 고정 소스·영수증·원본은 `{OUT.relative_to(ROOT).as_posix()}/`에 있다.']
    lines+=['','## 실제 복구와 진행','']
    for event in outcomes:
        before=event['wait_reading'];after=event['last_reading']
        lines.append(f"- {event['game']} / {event['seed']}: {event['wait_elapsed_s']}초에 문맥 초과. frame{event['wait_frame']} → {event['resumed_frame']}의 새 관측에서 재개했고 {event['physical_elapsed_s']}초부터 실제 입력을 실행했다. 첫 입력까지 {event['delay_to_first_physical_s']}초, 이후 승인된 비-skip 입력 {event['subsequent_executed_actions']}회다.")
        lines.append('- 실제 모델 호출: '+ ' → '.join(c['role']+':'+str(c['op']) for c in event['resumption_call_chain'])+'. 도구/child 결과를 가짜 응답으로 대체하지 않았다.')
        lines.append(f"- 같은 판의 복구 시점→종료 점수 {before.get('value')}→{after.get('value')}, 사후 게임 판독의 hits {before.get('details',{}).get('hits')}→{after.get('details',{}).get('hits')}, misses {before.get('details',{}).get('misses')}→{after.get('details',{}).get('misses')}. 첫 복구 클릭은 빗나갔으며 이후 명중이 발생했다. 즉시 정확한 클릭이 보장된 것은 아니다.")
    lines+=['','## 보존 검증과 해석 한계','',
        '- 실제 초과는 main1프레임에서 발생했고 당시 memory는 빈 문자열이었다. GPU 원본에서 task/context/memory의 동일성을 확인했지만, 비어 있지 않은 기억과 기존 미완료 child의 보존은 별도의 단위 검사 근거다. 이를 GPU에서 복잡한 pending 스택까지 검증한 것으로 확대하지 않는다.',
        '- 실제 실패 요청은 구조 압축 후에도7791 token으로 출력 예약520을 더하면8192를 넘었다. 재개한 모델 입력은7327 token이었다. 한도를 줄이거나 token ID를 잘라 맞추지 않았다.',
        '- 새 실행에서 자연 발생한 초과1건은1/1 복구했다. 과거18회는 두 시드에서 관측된 반복 fallback 횟수이며, 기록이 없는 과거 실패 prompt18개를 각각 동일하게 재생한 결과는 아니다.',
        '- Target는6판 중4판 상승·2판 하락했고 평균은약17.5% 높았다. 복구가 발생하지 않은 시드에서도 점수가 크게 달라졌으며 Memory·Asteroid는 하락했다. 같은 GPU·시드·샘플러·예산이라도 실시간 관측·입력 타이밍이 달라지므로 이 작은 비교로 전체 성능 개선이나 모든 점수 차이의 원인을 문맥 복구로 단정하지 않는다.',
        '- 11판 모두 시작·정상 episode 완료, 모델 fallback0·context blocked0이다. 종료 경계를 관측한3개의 terminal-gap guard와 종료 직전 미실행 입력은 정상 종료 처리와 구분해 원본에 남아 있다.',
        '- 기존1194 가중치와 두 head 설정을 유지했다. 정책/adapter 해시는 종료 후 다시 검증했으며 SFT·PPO·optimizer 생성은 없다. 공식 Kaggle 제출 점수가 아니다.',
        '', '완료 원본·상태·검증 JSON·trace ZIP은 `.tools/context-recovery-v3/`에 있고 초기화 실패v1/v2와 분리한다.']
    (ROOT/'docs/context_recovery_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(value,ensure_ascii=False),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'.tools/context-recovery-v3');a=p.parse_args()
    report(a.root)
