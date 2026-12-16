# 메인 return 오류의 프롬프트 수정

사용자 요청에 따라 가중치 재학습 없이 호출 역할 지시를 수정했다.
기존 메인 입력은 sub-agent용 return JSON 예시까지 공통으로 제시한 뒤 "Main cannot return"이라고 덧붙였다.
수정 후 메인에게는 act/call 예시만 보여준다.

## 적용 계약

- 메인: caller가 없는 root임을 명시하고, sub-agent 결과를 받아도 MAIN을 유지한다.
- coach/critic/perceive: sub-agent completion return을 허용하며 게임 act 예시는 주지 않는다.
- skill: 여러 게임 스텝의 act와 완료 시 return을 모두 허용한다.
- 깊이 한도 등으로 호출할 대상이 없으면 프롬프트에서 call도 제외한다.
- 마지막 요청 컨텍스트에도 frame/parent/허용 op/역할/JSON 출력 형식을 함께 제공한다.
- 출력은 바로 {"op":로 시작하는 JSON 객체 하나로 지시한다.
- 버전은 role-scoped-json-v3. 프롬프트 코드는 submission/delegation_prompts.py다.
- 기존 런타임의 메인 return 거부와 skip fallback은 유지한다. 잘못된 return을 act로 고쳐 해석하거나 추론을 강제로 마스킹하지 않는다.

submission/delegation.py의 요청 생성만 이 모듈을 사용한다.
training/joint_online.py의 실행 manifest도 새 프롬프트 모듈 SHA를 포함하도록 보완했다.
제출 시 새 파일을 포함해 submission의 .py 파일을 함께 배포한다.

## 검증 방법

정책26(runs/joint-official-main-v1/final)을 고정한다. optimizer.step이나 SFT/RL을 수행하지 않는다.
학습 기록에서 고정 seed20261211로 50개 요청을 선택했다.
기존 메인 return 실패24개, 정상 행동 대조12개, sub-agent 결과 수신 후 메인6개, sub-agent8개다.
메인42개/서브8개, 3개 공식 학습 게임을 포함한다.
각 요청의 원본 프롬프트/수정 프롬프트를 같은 이미지·모델·temperature0.6·96토큰·샘플링 RNG seed로 비교한다.
이미지/attention mask/입력 token IDs가 저장된 rollout.pt와 전부 일치하는지 50개 모두 확인했다.
첫 후보의 리플레이에서 텍스트 경계에 추가 newline3토큰이 들어간 진단은 별도 폴더에 보존했고 최종 수치에 사용하지 않는다.
이후 정확한 경계 복원과 malformed 과거 응답 건너뛰기를 회귀 테스트에 추가했다.

첫 역할 분리 후보(v2)는 메인 return4→0이었으나 설명문/출력 길이/키 오류로 유효한 메인 응답이38/42→27/42로 줄었다.
그래서 v2를 성공으로 채택하지 않고 원래 지시 형식에 가까운 짧은 JSON 전용 v3로 보완했다.
첫 후보 결과는 runs/prompt-return-v2/report.json에 보존한다.

최종 후보 비교는 runs/prompt-return-v3에 기록한다.
그 report의 v1은 원본 공통 프롬프트, v2는 해당 실행의 수정 후보를 뜻한다. 정확한 후보 버전은 manifest.json의 prompt_version이다.
가중치 변경 전후 SHA도 비교해 변경되지 않았음을 확인한다.

단위/회귀 테스트 61개가 통과했다. 부모 없는 main, child 반환 후 main 역할 유지,
skill의 다중 스텝/return 허용, 깊이 한도의 호출 제외, 실제 토큰 경계를 보존하는 저장/복원을 포함한다.

이 검증은 알려진 기록 화면의 프로토콜 수정 평가다. 새로운 게임 점수 향상이나 전체376건 해소의 증거로 확대하지 않는다.
장기 RL을 자동으로 재시작하지 않았다.


## 최종 비교 결과

| 지표 | 원본 v1 | 수정 role-scoped-json-v3 |
|---|---:|---:|
| 메인 return 오류 | 4/42 | 0/42 |
| 메인 유효 출력 | 38/42 | 42/42 |
| 메인 skip 출력 | 0/42 | 0/42 |
| 서브 허용 연산 출력 | 8/8 | 8/8 |
| 서브 즉시 return | 8/8 | 4/8 |

수정 프롬프트에서 메인42개는 모두 act를 냈으며, 서브8개는 return4/call4였다.
서브가 즉시 복귀한 경우만8/8이라고 말하지 않는다. 추가 하위 호출도 기존 권한 내의 합법적 선택이다.
가중치는 정책26으로 고정했고 전후 SHA 동일이다. 원본과 수정본의 샘플링 seed는 사례별로 같았다.
입력50개는 token IDs/attention mask/pixels까지 원래 rollout.pt와 일치했다.
수정된 메인의 오류를 파서가 숨기거나 return을 act로 변환한 결과가 아니다. 원시 응답 자체가 유효한 act였다.
전체 과거376건이 모두 해결됐거나 실제 게임 점수가 향상됐다고 주장하지 않는다.
새 프롬프트로의 장기 학습은 아직 시작하지 않았다.


추가로 실제 Qwen 모델과 DelegatingAgent를 함께 실행하는 동결 관측 진단3개(OffLine/Asteroid/Blarglike)를 수행했다.
프롬프트로 coach 호출을 요청한 진단이며 실제 게임 플레이나 자연 위임 빈도 평가가 아니다.
세 경우 모두 main call → coach return → main act의 3호출로 완료했고 fallback은 없었다.
기록은 graph-probes.json, 최종 확인 포인터는 data/state/delegation_prompt_fix.json이다.
정책26 가중치 파일 SHA도 이전 완료본6a4a7fee...와 같음을 확인했다.

실제 게임 점수 비교도 완료했다. 같은 정책26/4공개게임/각2시드/120초의16회에서 정규화 평균0.0343→0.0496, 메인 return87→0이었다. 게임별 차이와 제한은 [실제 플레이 비교](prompt_gameplay_comparison.md)를 참고한다.
