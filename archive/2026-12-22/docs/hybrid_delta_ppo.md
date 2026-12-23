# 전체 성과 + 행동별 delta PPO

C: 저장소에 구현·검증한 후, 사용자 지시로 기존 장기 학습을 정책1417에서 저장·중단하고 서버에서 GPU2장 파일럿을 완료했다. 최종정책1422와 [전후 평가·해석](delta_ppo_1417_experiment.md)을 기록했다. 아래는 구현과 초기 검증 방법이다.

이후 [사후 감사](delta_ppo_audit.md)에서 delta의 수치 전달과 별개로 owner 구간 밖 미래 실패를 누적하는 target, 완료 불가능한 단일탭 horizon, 도구 목록 불일치, 데이터/optimizer scale 문제를 확인했다. 아래를 행동별 인과 기여가 해결된 구현으로 해석하지 않는다.

## 목적 함수

같은 게임·초기 seed에서 네 후보를 실행하고 기존 PPO clip 업데이트에 호출별 다른 advantage를 전달한다.

```text
global_i = outcome_i - mean(outcome_다른 세 후보)
A_call = 1.0 * global_i + 0.25 * clip(delta_return_call, -1, 1) - own_cost_call
```

`outcome`은 기존 정규화 게임 성과(시작 실패 감점 포함), Tower는 기존 private 처치 점수다. `delta_return`은 실행 귀속이 시작된 구간부터의 유한 에피소드 Monte Carlo return이다. gamma=1로 고정해 Maze의 부호 있는 거리 변화가 시간 종료에서도 상쇄되게 했다. 학습된 value head나 GAE를 추가한 구현은 아니다. 전체 성과의 leave-one-out baseline과, baseline=0의 부분 return을 섞은 actor PPO다.

전역 성과의 비중은1, 부분 return의 영향은 최대±0.25, 호출 비용 합은 플레이당 최대0.01이다. 작은 원점수 차이보다 생존·진행 개선을 우선할 수 있는 복합 목적이므로 모든 원점수 순위를 보존한다고 주장하지 않는다. 가중치는 실험 시작값이며 실제 성능으로 보정해야 한다.

PPO clip0.2, 2epoch, LR5e-7, 실제 생성 확률 parity 검사, 정책71 reference beta0.02, old-policy target KL0.02, GPU2장 동기 업데이트 및 기존 workload balancing을 유지한다. Adam·두 rank RNG도 부모에서 이어받는다. 기본 GRPO 설정에서는 새 경로를 사용하지 않는다.

## 게임별 부분 보상

| 게임 | 계산 |
|---|---|
| Asteroid | 정규화 현재 점수 증가 −0.025×잃은 목숨. 잔여 목숨 자체에는 보상하지 않는다. |
| Breakout | 벽돌 원점수 증가 −0.025×잃은 목숨. 패들 이동·Space 입력 자체는0점. |
| Pong | 득점 증가 −0.025×상대 득점. 대기·생존 시간 자체는0점. |
| Maze | `0.2×(이전 최단거리−이후 최단거리)/(2×N²)` −0.002×막힌 방향 입력. 완료 원점수도 포함한다. |
| Tower | 처치 점수 증가 −기지 목숨 손실 −0.025×일시정지 진입. 지출·타워 설치·wave 시작 보너스는 성과로 세지 않는다. |

피해 누적 감점은0.2, 충돌/정지 감점은 각각0.1로 제한한다. 단순 입력 반복 자체에 추가 실패 벌점을 주지 않는다. 기존 startup/stagnation 원장은 보존하지만 새 목적에 중복 합산하지 않는다. 시작 실패는 기존 전역 페널티를 한 번만 쓴다.

Asteroid에서는 현재 native 점수와 lives만 이용한다. 비치명 공격 명중, 총알 피격, 운석 충돌을 각각 판별하는 새 계측까지 구현한 것은 아니다.

Maze BFS는 `(위치, 열쇠 획득 여부)`를 탐색하므로 임의의 한 정답 경로를 강제하지 않는다. 왕복의 거리 보상 합은0이고 키 수집에 별도 이중 보너스를 붙이지 않는다. 실패 종료 시 남은 진행도를 인정하는 보조 목적이다. 잠재함수의 terminal 보정을 적용한 정책 불변 PBRS라는 주장은 하지 않는다.

## 보상 귀속과 보호 장치

`tool_ppo_rollout`의 기존 실행 경계를 사용한다. 이전 명령 실행부터 다음 추론이 끝나 새 명령을 실행하기 직전까지가 한 구간이다. 추론 중 유지된 hold/lease의 효과를 다음 조회에 넘기지 않는다.

조회·계획·도구 요청은 다음 실제 제어까지 대기한다. 도구 요청이 반환한 제어와 sub-agent를 호출한 부모까지 귀속을 연결하고, 각 호출은 그 귀속 시작 이후의 delta return을 받는다. 호스트의 자동 제어에는 가짜 모델 sample을 생성하지 않는다. 버려진 객체 요청에는 나중의 무관한 클릭 성과를 주지 않는다. 미실행 마지막 응답은 보상·비용·업데이트에서 제외한다.

원점수 초기화, 목숨 복원, Maze 재생성/이동 카운터 초기화, 열쇠 복원, terminal 뒤 재시작, 경계 단절, 계측 누락은 보상을 만들어내지 않고 후보 그룹 전체를 격리한다. 격리는 행동 교정 페널티가 아니며 반복되면 학습 데이터를 잃는다. 별도 `delta-credit.json`과 group 보고서에서 원인을 확인해야 한다.

원점수 동률이고 실제 귀속된 부분 return도 전부0이면 비용 차이만으로 업데이트하지 않는다. 무조건 대기를 선호하게 만드는 것을 줄이기 위한 장치다. 점수가 즉시 안 오른 조회·회피를 일괄 실패로 처리하지 않는다.

Maze/Tower 추가 계측은 SHA가 일치하는 HTML을 서빙할 때만 native reader에 삽입한다. 디스크의 게임 자산은 그대로이며 정답 지도·거리·정지 여부는 private reading에만 남는다. 모델의 Observation에는 추가하지 않는다. 평가도 원점수와 delta를 각각 기록하며 원점수를 shaped reward로 대체하지 않는다.

## 파일과 실행 준비

- [보상·귀속·target 계산](../../../training/action_delta.py), [비공개 계측](../../../training/delta_telemetry.py).
- [5게임 파일럿 설정](../../../config/tool_delta_ppo_v1.json): G4, GPU2장, 학습5그룹20플레이, 전후 각10판, 최대8시간. 기존 정책1179를 비교 기준으로 지정한 재현용 설정이다.
- [설정 생성기](../../../scripts/prepare_delta_ppo.py)는 `--parent`와 `--parent-policy-version`으로 이후의 불변 체크포인트를 명시할 수 있다. 실행 중 파일을 동적으로 따라가지 않는다.

모델·게임 자산이 있는 서버에서, 기존 학습과 분리된 새 실행의 preflight가 필요하다. C:에는 해당 모델·자산이 없으므로 전체 모델 로딩 preflight/GPU 학습은 이번에 수행하지 않았다. 현재 서버의 pinned 실행 소스를 로컬 수정본으로 덮어쓰지 않는다.

```bash
python -m scripts.prepare_delta_ppo --parent runs/새체크포인트 --parent-policy-version 새정책번호 --out config/tool_delta_ppo_next.json
python -m scripts.prepare_tool_grpo --config config/tool_delta_ppo_next.json --out runs/tool-delta-ppo-next --check
# --check는 검사만 한다. --launch는 별도 학습 실행이다.
```

생성 설정만으로 기존 장기 실행에 보상이 바뀌지는 않는다. 새 소스·부모·게임 manifest를 등록한 별도 run에서 사용한다.

## 검증 결과

- 새 보상/귀속 및 기존 실행 경계·startup·분산 workload 관련50개 테스트 통과. 실제 tiny actor의 혼합 target PPO backward/Adam 업데이트 포함.
- 별도 CPU 2rank 업데이트와 직렬 결과 일치 검사 통과. 실제 Qwen GPU 학습 완료 또는 점수 개선을 의미하지 않는다.
- 저장된 Asteroid/Pong/Breakout6판을 새 delta로 재계산했다. Asteroid 두 판 모두 목숨6개 손실이 −0.15로 별도 기록됐다.
- 실제 native Maze: 최단거리151, 전진+0.0004444444/복귀−0.0004444444, 왕복 합0, 벽 충돌−0.002.
- 실제 native Tower: Space가 일시정지를 켜고 −0.025 발생. 두 게임 모두 private 데이터가 Observation에 없고 원본 자산 manifest가 유지됨을 확인했다.
- [실제 검증 결과와 소스 SHA](../../../.tools/action-delta-validation/validation.json). 검증은 CPU·기존 Chromium으로 실행했으며 새 모델·게임·브라우저를 다운로드하지 않았다.

이후 새 보상으로 정책1417→1422 파일럿과 전후32판 비교를 완료했다. 전체 평균은 상승했으나 학습 대상5게임의 개선은 확인하지 못했다. [실험 결과](delta_ppo_1417_results.md). 부분 점수만 높아지는 정책을 채택하지 않는다.
