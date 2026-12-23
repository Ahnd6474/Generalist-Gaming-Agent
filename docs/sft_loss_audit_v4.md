# 버전4 SFT loss 점검

이 문서는 초기 점검 기록이다. 이후 행동 선택·좌표·memory loss 분리를 구현하고, 세 정책의 실제 GPU 측정과 조회 후 skip 정답 교정을 완료했다. [후속 실제 비교 결과](policy_loss_comparison_results.md), [구현·교정 기록](policy_loss_comparison.md).

전체 train CE가 내려간 사실만으로 행동 학습의 성공을 판단할 수 없다. 버전4의 실제 데이터·복습 순서·토크나이저·loss 계산 경로를 점검했다. 현재 확인된 문제는 **행동을 직접 평가하지 못하는 단일 평균과 검증 loss 부재**다. skip 퇴행의 정확한 원인이 특정 계산 버그라고 확정되지는 않았다.

## 계산 확인

`game_pipeline.py`는 정답 길이 T에 대해 weight=1/T를 지정한다. `pipeline_policy.stream_update(..., supervised=True)`는 다음을 계산한다.

```text
L_batch = mean_examples(mean_assistant_JSON_tokens(-log p(target_token)))
```

- 감독 대상은 assistant의 정답 JSON과 EOS다. 프롬프트·이미지 token을 정답 loss에 더하지 않는다.
- logits는 prompt 마지막 위치부터 정답 바로 전 위치까지 선택한다. 실제 Transformers Qwen 소형 모델에서 HF의 prompt=-100 labels loss와 일치했다.
- sampling 온도0.6을 되돌려 SFT는 온도1의 CE를 계산한다. 실제 수치 테스트가 통과했다.
- 짧고 긴 정답에 각각 같은 row 가중치를 준다. 전체 token을 한 번에 평균하는 방식과는 다르며, 길이가 다른 정답으로 실제 optimizer 경로를 검사했다.
- SFT sample에는 PPO의 schema mask를 붙이지 않는다. SFT는 전체 vocabulary CE이고 실행/PPO는 JSON schema로 재정규화한 확률이다. 서로 다른 목적이며 이 차이만으로 계산 버그라고 할 수 없다.
- 현재 SFT에는 PPO surrogate·reference KL·실제 게임 보상이 들어가지 않는다. 좌표도 JSON 숫자 token CE이며 좌표 head/MSE가 아니다.

[회귀 테스트](../tests/test_sft_loss_contract.py) 2개가 통과했다. CPU 소형 모델 테스트이며 실제4B 체크포인트의 필드별 CE나 gradient를 측정한 것은 아니다. 사용한 production loss 코드 자체는 변경하지 않았다.

## 실제 감독 가중치

실제 processor tokenizer로5,413개 정답과 동일한7252회 복습·454 batch를 재계산했다. 마지막4개짜리 batch의 정규화도 반영했다. JSON leaf value와 syntax/EOS token을 offset으로 구분했다. 경계를 걸치는 token은 겹치는 value에 배정한다.

| 감독 대상 | 정규화된 token 가중치 비율 |
|---|---:|
| JSON 문법·key·EOS | 40.63% |
| op·tool name·agent 값 | 20.03% |
| 실제 실행 args 값 | 13.25% |
| memory 값 | 9.68% |
| delegation task 값 | 7.39% |
| child summary 값 | 4.64% |
| child action 권고 값 | 4.39% |

이는 **정답에서 받는 가중치**다. 실제 loss나 gradient가 이 비율로 발생했다는 뜻은 아니다. 예를 들어 문법 token은 이미 쉬워 실제 CE가 거의0일 수 있다. 따라서 문법 비중40.6%를 근거로 loss 감소의40.6%가 문법 때문이라고 결론 내리지 않는다.

Memory 게임에서는 memory 값 비율이 약20.1%다. 전체 자료에서 설명문이 대부분이라는 주장은 맞지 않으며, 실제 실행 인자·도구 선택이 얼마나 틀렸는지는 별도 CE/정확도가 필요하다.

## skip 자료와 실제 실패

- skip 정답239개는 전체 정답의4.42%다. 실제 복습 순서에서는356/7252회, 약4.91%다. skip이 다수인 데이터로 설명할 수 없다.
- Tower는65/384회, Memory는53/384회 skip을 지도했다. Tower 일부는 wave 진행을 기다리는 정답이다. 정당한 대기를 전부 오답으로 바꾸면 안 된다.
-239개 중113개는 notes/effect/vision 호출 후의 `public_tool_replay` 정답이다. 이 자료는 도구 호출·원본 native episode의 검증을 통과해 loader가 허용한다. 그러나 성공한 조회가 그 다음 물리적 skip을 유용한 행동으로 보증하지는 않는다. 조회 결과/기억 업데이트 학습과 실제 행동 학습의 목표가 섞여 있다.
- 단순히 같은 입력에 skip과 행동을 동시에 붙인 경우인지도 확인했다. 변환된 전체 prompt가 정확히 같은 skip/비-skip 정답 충돌 그룹은0개다. 유사 장면의 문맥 부족이나 의미적 충돌까지 없다는 뜻은 아니다.
- 저장된 평가의 model_skip 예시72개에서 memory 문구를 학습 skip memory와 대조했으나 정확히 일치하는 문구는0개였다. 특정 정답 문장을 그대로 외웠다고 확정할 근거는 없다.

실제32판의 model_skip은634회였다. 특히 Tower 첫 판의82회 skip과 Memory 두 번째 판의44회 skip은 실제 입력으로 이어지지 않았다. 이는 형식 정확도와 행동 성공이 다른 문제임을 보여 준다.

## 지금 loss로 확인할 수 없는 것

`sft-progress.json`에는 batch 전체 CE 하나만 저장한다. 게임별·main/sub-agent별·도구 선택별·좌표별·memory별 실제 CE가 없다. 저장된 평균0.13만으로 실행 args의 CE나 skip 선택 확률을 역산할 수 없다.

처음50 batch 평균0.739→마지막50 batch 평균0.130은 **서로 다른 학습 예제에서 측정한 train loss**다. 고정 검증 집합의 loss 감소가 아니다. SFT 전체 자료는 split=train이고 held-out SFT loss 평가가 없었다. 이후 실제 플레이 평가는 있지만, 훈련 중 과적합이나 행동 선택 퇴행을 추적하는 지표로 연결되지 않았다.

PPO loss는 부호가 있는 surrogate와 KL 항의 합이어서 SFT CE0.13과 비교하지 않는다. 다음 cycle의 확률 불일치 오류도 별도 문제이며, 이를 CE 평균 문제와 동일시하지 않는다.

## 수정 우선순위

1. 기존 정책258·SFT712·PPO713을 같은 입력·하네스로 재평가한다. 같은 고정 검증 예제에서 **op/tool/agent CE, args CE, 좌표 CE, memory CE, 올바른 행동·skip의 조건부 확률**을 분리해 측정한다. 게임·역할별로도 분리한다.
2. 새 시드/episode를 검증 전용으로 떼고 학습에 섞지 않는다. 정답 token을 주는 teacher-forced loss와, 정답 없이 생성한 행동의 정확도·실제 플레이 성과를 함께 기록한다.
3. 조회 후 memory 기록을 자동으로 물리적 skip 정답으로 삼는 자료를 분리한다. 실제 다음 행동이 확인된 경우에만 그 행동을 지도하고, 나머지는 행동 정답을 만들어내지 않는다. 유효한 wait 정답에는 필요한 상태·시간 문맥을 보존한다.
4. 그 측정 이후에 action/args/return/memory별 정규화와 가중치를 정한다. 평균 JSON CE를 줄이기 위해 무조건 memory를 제거하거나 모든 skip을 벌주는 변경은 근거가 부족하다. 좌표의 공간적 오차를 줄이는 목적은 CE와 별도로 설계·검증해야 한다.

검증 원본은 `.tools/loss-audit-v4/label-weight-audit.json`, 재현 스크립트는 `.tools/audit_v4_loss.py`, 수치 테스트 로그는 `.tools/loss-contract-test.log`에 있다. 이 점검에서는 새 GPU 학습을 시작하지 않았다.
