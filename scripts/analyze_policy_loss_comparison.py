"""Verify paired GPU outputs and write the measured three-policy comparison."""
from __future__ import annotations

import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def analyze(folder):
    comparison=json.loads((folder/'comparison.json').read_text())
    status=json.loads((folder/'status.json').read_text())
    environment=json.loads((folder/'environment.json').read_text())
    assert status['status']==comparison['status']=='complete'
    assert comparison['adapter_tensors_unchanged'] and not comparison['optimizer_created'] and not comparison['training_performed']
    assert environment['transformers']=='5.24.0' and environment['peft']=='0.22.0'
    identities=[]
    for version in (258,712,713):
        cases=json.loads((folder/f'policy{version}-cases.json').read_text())
        draws=json.loads((folder/f'policy{version}-draws.json').read_text())
        identities.append([(c['case_id'],c['game'],c['role'],c['target'],c['tokens'],
            {k:v['tokens'] for k,v in c['fields'].items()}) for c in cases])
        assert len(cases)==106 and len(draws)==128
        assert len({(d['case_id'],d['draw']) for d in draws})==128
    assert identities[0]==identities[1]==identities[2]
    summary=comparison['policies']
    rows=[]
    for version in (258,712,713):
        data=summary[str(version)]
        rows.append({'policy':version,'json_ce':data['teacher_json_ce'],
            'action_selection_ce':data['fields']['action_selection']['example_ce'],
            'coordinate_ce':data['fields']['coordinates']['example_ce'],
            'memory_ce':data['fields']['memory']['example_ce'],
            'skip':data['sampling']['skip'],'draws':data['sampling']['draws'],
            'valid':data['sampling']['valid'],'invalid':data['sampling']['invalid'],
            'main_fields':data['roles']['main'],
            'game_macro_skip_rate':sum(g['sampling']['skip_rate_all'] for g in data['games'].values())/len(data['games'])})
    proof={'status':'verified','same_case_ids_targets_tokens_field_counts':True,'rows':rows,
        'environment':environment,'adapter_tensors_unchanged':True,'validation_cases':106,
        'scope':comparison['scope'],'probability_method':comparison['probability_method']}
    root=ROOT/'.tools/loss-validation-v1'
    (root/'verified-comparison.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fmt=lambda x:'—' if x is None else f'{x:.4f}'
    lines=['# 정책258·712·713 실제 loss 비교 결과','',
        '[Kaggle 비교 노트북 버전2](https://www.kaggle.com/code/dannyahn/gga-policy-loss-comparison-v1)에서 실제4B NF4 GPU 평가를 완료했다. 학습 당시와 같은 Torch2.11.0+cu130·Transformers5.24.0·PEFT0.22.0·bitsandbytes0.51.0 환경을 사용했다. 세 adapter tensor가 평가 전후 동일함을 확인했다. optimizer를 만들거나 학습을 실행하지 않았다.','',
        '15게임·106개 고정 검증 입력과 정책별128개 실제 생성 표본을 비교했다. 세 정책의 case ID·목표 JSON·token 수·필드별 token 수가 모두 같다. 아래 CE는 해당 필드가 있는 사례의 평균이며 낮을수록 해당 교사 정답을 잘 재현한다. 좌표는 숫자 token CE이며 MSE가 아니다.','',
        '| 정책 | 전체 JSON CE | 행동 선택 CE | 좌표 CE | memory CE | skip 선택 | 무효 응답 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['policy']} | {row['json_ce']:.4f} | {row['action_selection_ce']:.4f} | {row['coordinate_ce']:.4f} | {row['memory_ce']:.4f} | {row['skip']}/{row['draws']} ({row['skip']/row['draws']:.1%}) | {row['invalid']} |")
    lines+=['',
        'SFT712는258보다 행동 선택·좌표·memory CE가 모두 낮다. PPO713은712와 거의 같다. 다만 이것은 고정된 교사 문맥의 조건부 정답 재현 결과다. 실제 플레이에서 관찰된 대량 skip이 이 입력 분포에서도 발생한다고 볼 수는 없다.',
        '', '이번 skip3개는 모두2048의 같은 초기 입력에서 나왔다(712의2개·713의1개). Tower와Memory는 세 정책 모두 각각0/16이었다. 따라서 실제 게임 trace의 Tower·Memory 반복 skip 원인을 loss 계산 오류나 skip 클래스 다수만으로 설명할 근거는 부족하다. 누적 memory·도구 결과·직전 실패 피드백이 포함된 실제 실행 문맥을 추가로 비교해야 한다.',
        '', '## main만 분리한 CE','',
        '| 정책 | 행동 선택 CE | 좌표 CE | memory CE |','|---|---:|---:|---:|']
    for row in rows:
        f=row['main_fields']
        lines.append(f"| {row['policy']} | {fmt(f.get('action_selection',{}).get('example_ce'))} | {fmt(f.get('coordinates',{}).get('example_ce'))} | {fmt(f.get('memory',{}).get('example_ce'))} |")
    lines+=['','## 게임별 skip 선택 빈도','',
        '| 게임 | 정책258 | SFT712 | PPO713 |','|---|---:|---:|---:|']
    for game in sorted(summary['258']['games']):
        cells=[]
        for version in ('258','712','713'):
            s=summary[version]['games'][game]['sampling']
            cells.append(f"{s['skip']}/{s['draws']}")
        lines.append('| '+game+' | '+' | '.join(cells)+' |')
    lines+=['','## 해석과 범위','',
        'CE는 정답 이전 token을 제공하는 teacher forcing 측정이다. 예를 들어 좌표 CE가 낮아도, 실행 시 click을 선택하지 않고 skip을 고르면 좌표를 사용하지 않는다. 따라서 조건부 CE와 자유 생성의 skip 빈도를 함께 보아야 한다. 교사 행동은 가능한 유효 행동 중 하나이며 유일한 최적 행동이라는 뜻은 아니다.','',
        'skip 빈도는 고정28개 main 장면에서 실제 JSON decoder로 뽑은 표본이다. 정책별128회 중 Tower·Memory는 각각16회로 더 많이 표집했다. 전체 비율은 이 표집 분포에 대한 값이며 게임 전체의 정확한 skip 확률이나 공식 benchmark 성공률이 아니다. invalid는 별도로 표시하며 유효 표본 조건부 빈도도 원본 JSON에 저장했다.','',
        '새 episode seed1892001·1892002·1892101은 학습 seed와 분리했다. 초기 화면 등30개 사례는 학습 자료와 동일한 public pixel이 있어 전부 새로운 시각 상태라고 주장하지 않는다. memory는13개 실제 notes 조회 결과의 공개 controls 메모를 보존하는 과제이며 장기 기억 능력 자체를 평가하지 않는다. off_line·Blarglike는 시작 동작만 포함한다.','',
        '교정 데이터로 새로 학습하지 않은 세 모델의 비교다. 조회 후 skip 교정의 성능 효과를 입증하는 A/B 결과는 아니다. [실행·데이터·교정 상세](policy_loss_comparison.md)를 함께 참고한다.','',
        '원본: `.tools/loss-validation-v1/output/gga-policy-loss-results/`. 검증: `.tools/loss-validation-v1/verified-comparison.json`.']
    (ROOT/'docs/policy_loss_comparison_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:proof[k] for k in ['status','same_case_ids_targets_tokens_field_counts','environment']},indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k!='main_fields'} for r in rows],ensure_ascii=False,indent=2))
    return proof


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=ROOT/'.tools/loss-validation-v1/output/gga-policy-loss-results')
    analyze(parser.parse_args().input)
