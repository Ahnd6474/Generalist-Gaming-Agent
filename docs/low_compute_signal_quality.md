# 낮은 연산량의 PPO 신호 안정화

사용자 요청으로 기존 `.tools/full-buffer-ppo-v1/` 실행을 보존하면서 별도 후속 실험을 준비했다. 실행 중인 frozen notebook의 코드를 바꾸거나 중단하지 않는다. 현 실행의 두 라운드·같은3시드4게임 평가와 결과 회수를 마친 후, 선택한 모델에서 한 라운드만 학습한다.

## 추가 연산과 변경 범위

- 게임별 현재 배치의 작은 표준편차로 advantage를 증폭하는 대신 **이전 자료에서 고정한 scale**을 쓴다. 확대 상한은4배, 다음 scale의 EMA 계수는0.9다. scale은 한 라운드 동안 고정하고, 성공한 업데이트 이후 새 상태로 저장한다. 현재 자료에서 평균을 빼지 않는다.0 advantage를 보상으로 바꾸지 않는다.
- backbone을 호출하지 않는 CPU ridge baseline을 추가했다. 입력은 **행동 전 공개 시간·내부 호출 상태12개, 호출 역할, 게임 offset와 게임별 시간 slope**뿐이다. 생성 답변·선택 행동·명중·native 비공개 상태·이후 결과를 feature에 넣지 않는다. 과거 자료의 MC return은 회귀 target으로만 사용한다.
- 공개-state 회귀 기록은 라운드 간 누적하되 게임당 최근8개 시드·시드당 시간 순서 균등64호출로 제한한다. 이는 작은 value 회귀 자료에만 적용하는 상한이다. PPO actor의 호출을 버리거나 과거 행동을 새 actor batch로 재사용하지 않는다. 현재 실행의 두 라운드 기록도 회수한 뒤 초기 회귀 history에 반영해, 매번2판만 보고 검증이 불가능해지는 문제를 줄인다.
- 같은 게임/시드의 반복 플레이는 같은 검증 fold로 묶는다. 최소 fold 학습2시드·검증2시드·12호출, out-of-seed MSE가0 predictor의90% 이하여야 다음 라운드에서 허용한다. 현재 actor 자료에 직접 fit한 baseline 사용은 거부한다. 검증된 기존 neural task head가 있으면 그것을 우선한다. 채택한 raw baseline은 `V_shaped=V_raw−αΦ`로 변환해 PBRS 항등식을 유지한다.
- 이미 계산한 gradient에서 게임 간 충돌을 진단한다. 모든 파라미터의 norm·시드 간 분산은 그대로 계산하고, 게임 간 cosine은 고정4096개 좌표의 근사치로 기록한다. PCGrad나 gradient surgery는 아직 적용하지 않는다.
- snapshot에 이미 있는 LoRA 가중치와 업데이트 후 가중치의 상대L2 변화를 기록한다. Target·Tower·Memory·Asteroid 각각 최대1개 저장 호출에 대해 post-update forward를 추가해 실제 logp 변화와 clip 범위 밖 비율을 측정한다. 추가 게임 플레이·토큰 생성은0회, 전체 round당 추가 backbone forward는최대4회다. KL은 진단용이며 penalty·중단 기준에 쓰지 않는다.

구현은 `kaggle/signal_quality.py`, `kaggle/batch_stability.py`, `kaggle/clipped_call_ppo.py`다. 모든 실패와 유효 호출을 유지하고, 각 optimizer step에37게임을 포함한다. 성공 개수로 학습을 막지 않는다.

## CPU 사전 실험

정책200420의 기존98판을 재사용했다. 보관4,116호출 중 유효4,033호출·독립 게임/시드97묶음이며, pre-action trace의 `value_capture`를 결합했다. 두 outer fold에서 평가 시드를 scale과 baseline 학습 자료에서 제외했다. 추가 모델 호출 없이 약1.8초 CPU 처리로 다음을 얻었다.

| 지표 | 기존 처리 | 후속 처리 |
|---|---:|---:|
| advantage 절댓값 평균 |0.58186|0.16616|
| advantage 절댓값95백분위 |3.604|0.7256|
| 절댓값3초과 호출 |365|22|
| 양수 호출 |993|993|
| 음수 호출 |2365|2365|

단순 공개-state baseline은 **어느 게임에서도 검증을 통과하지 못해 초기 허용 목록은 비어 있다**. 강제로 적용하거나 검증 조건을 낮추지 않았다. 따라서 위 변화는 scale 처리의 결과이며, baseline 개선·gradient SNR 개선·실제 게임 성능 향상이라고 해석하지 않는다. 다음 정책 자료가 쌓인 뒤에도 같은 검증을 거친다.

재현 명령은 `.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.audit_signal_quality`다. 원본 SHA·fold·수치·시간은 `.tools/signal-quality-v1/audit.json`, 초기 frozen state는 `.tools/signal-quality-v1/input/signal-state.json`에 있다.

## 고정 수집 예산과 후속 실행

기본37게임×2판=74판을 유지한다. 추가24판 중 Tower8판·Target6판을 우선 확보하고 나머지10판은 이전 gradient 분산, 새 scale, 에피소드 시간 비용을 고려해 배분한다. 현재 초안은 Tower총10판·Target총8판이다. 기존 Tower총20판 대비 수집 시간을 줄이고 다른 게임의 독립 표본을 늘리는 선택이며, Tower 성능이 유지된다는 보장은 없다. 초안의 나머지 추가 배분은 Invaders3·Dive1·Asteroid1·CookieClicker2·Blackjack1·Hextris1·Diegeist1판이다.

같은 라운드에서 같은 게임의 seed가 중복되면 replay 후보에서 제외하거나 새 학습 시드로 대체한다. 평가 시드는 제외한다. 기존 행동을 새 PPO의 on-policy 자료로 재사용하지 않는다. 분산 기반 배분은 이전 정책의 근사적인 휴리스틱으로, 최적 배치 크기를 찾았다고 주장하지 않는다.

Tower의 알려진 성공 학습 시드1661001·1661006·1661009·1661011은 추가 슬롯을 줄여도 재플레이 후보에 유지한다. Target의 알려진 성공 학습 시드도 유지하고 나머지는 새 시드로 채운다. 기존 정답 행동·옛 sampling seed를 복사하지 않고 새 정책·새 sampling seed로 다시 플레이한다. 평가 seed를 이 목록에 넣으면 거부한다.

준비기는 `scripts/prepare_signal_quality_ppo.py`, 노트북은 [signal_quality_ppo.ipynb](../kaggle/signal_quality_ppo.ipynb)다. RTX Pro6000·Internet OFF·PPO-Clip0.1·LR3e-7·전체 배치1epoch/1step·1라운드·최대4시간이다. notebook clock과 API time budget의 일치도 검사한다. 시작 모델의 기존12판 기준 평가를 재사용하고 같은3시드에서4게임 사후 평가12판을 수행한다.

`scripts/continue_signal_quality_ppo.py`는 현재 monitor의 로컬 결과를 읽으며 대기한다. 현재 실행의 정상 완료·오류 없는 회수·12쌍 평가가 확인돼야 준비·검사·API 접수를 진행한다. 새 모델이4게임 평균 모두에서 기준 모델 이상이고 하나라도 개선됐으면 그것을, 아니면 정책200420을 사용한다. 이는3시드에 대한 보수적인 실험용 선택 규칙이며 공식 점수나 통계적 우월성 판정이 아니다. 초기 초안은 `control_evaluation_pending=true`여서 실수로 실행하려 해도 launcher가 거부한다.

새 실행의 receipt·검사·monitor는 `.tools/signal-quality-ppo-v1/`에 둔다. 중복 controller와 중복 제출은 lock과 receipt로 막는다. 기존 실험을 중단하거나 계정·GPU를 바꾸지 않는다. 기준 실행 회수나 후속 검사가 실패하면 새 GPU 실행 없이 원인을 기록한다.

대기 시점에 준비기·학습기·핵심 모듈과 초기 작은 회귀 자료의 SHA를 고정하며, 대기 중 코드가 바뀌면 다른 실험을 자동 실행하지 않는다. 초안은132개 검사와 독립 worker startup을 통과했다. 이는 GPU 학습·게임 성능 개선의 증거가 아니다.

## 실제 후속 접수

기준 PPO는196판·업데이트2회·사후12판 평가와 오류 없는 회수를 끝냈다. 전체 평균이 낮아지고 Target·Asteroid가 퇴행해 정책200420을 시작 모델로 유지했다. 2026-12-31 14:37:20 UTC에 [후속 버전1](https://www.kaggle.com/code/hyeonsoo15/gga-signal-quality-ppo)을 API로 접수했다. RTX Pro6000·Internet OFF·최대4시간이다.

기준 실험의 두 라운드 pre-action 기록을 작은 회귀 history에 합친 뒤에는4,942개 공개-state 행이 남았고, Blackjack·Catch Falling·Cookie Clicker·Invaders·Diegeist·Phaser Platformer·Off Line의7게임에서 CPU baseline이 시드 분리 검증을 통과했다. 이는 첫98판만 쓴 초기 사전 실험에서 허용 게임이0개였던 결과와 구분한다. Tower·Target에서는 여전히 이 baseline을 허용하지 않는다. 새 PPO의 actor 표본은 새로 플레이해 수집하며 이 회귀 기록을 재사용하지 않는다.

새 버전의 모델 로딩과 실제 수집은 확인됐다. loss·새 gradient 진단·학습 후 게임 성능은 수집·업데이트·평가를 마친 후에 보고하며, 매번 `latest-status.json`의 시각과 버전을 확인한다.

## 후속 완료 결과

2026-12-31 17:38 UTC 기준 COMPLETE다. 정책200420→220501,98판·37게임·3,409유효 호출의 전체 배치1회 업데이트와 같은3시드4게임 사후12판 평가를 완료했다. 회수 오류는 없으며 최종 체크포인트11파일 SHA와 training-audit ZIP CRC를 확인했다. 자동 후속 실행도 종료됐다.

| 항목 |기존 PPO1라운드|기존 PPO2라운드|후속|
|---|---:|---:|---:|
| loss |0.156783|0.118721|−0.021090|
| gradient norm |0.382481|0.310733|0.067202|
| 추정 gradient SNR |1.519|0|0.198|
| 독립 시드 반분 cosine |0.356668|−0.062390|0.120844|

gradient 크기는 작아졌고 이전 마지막 배치보다 cosine은 나아졌지만 SNR은1보다 낮으며, 첫 기존 배치보다도 낮다. norm 감소만으로 안정적인 학습 신호를 얻었다고 결론 내리지 않는다. 서로 다른 자료·scale·baseline·수집 분포·업데이트 횟수의 실험이므로 loss의 부호와 절댓값도 직접적인 개선 지표가 아니다.

| 게임 |시작200420|기존 PPO210422|후속220501|
|---|---|---|---|
| Target |0·46·96|0·0·91|0·0·96|
| Tower |150·50·150|150·246·150|194·150·150|
| Memory |1·1·0|1·1·0|0·0·0|
| Asteroid |940·540·0|760·0·260|520·0·230|

12쌍 정규화 점수 평균은 시작0.048162, 기존 PPO0.043382, 후속0.016684다. 후속은 시작보다65.4%, 기존 PPO보다61.5% 낮다. 공식 Kaggle 점수가 아니며3시드·실시간 실행의 제한된 관찰이다. 이 결과로 후속 정책이 개선됐다고 판단하거나 기본 모델로 승격하지 않는다.

Tower 시드9935001의 trace에서 실제 타워1기·처치점수44·목숨7을 확인했지만 다른 두 시드는 처치0이었다. Memory는3판 모두 pairs0, moves6·7·6으로 실행 오류 없이 실패했다. 정책 업데이트 후4개 저장 호출 검사에서는 Memory의10개 자유 토큰 중3개가 PPO clip0.1 범위 밖이었다. 전체 LoRA 상대L2 변화4.36e−5와 작은 gradient가 개별 행동 확률의 작은 변화까지 보장하지 않았다는 관찰이다. 이 한 호출만으로 Memory 퇴행의 원인을 확정하지 않는다. 초기 historical ridge baseline의 허용7게임에 Memory는 포함되지 않았으므로 공개-state baseline이 Memory에 직접 적용돼 생긴 문제라고 단정할 수도 없다.

기준 모델200420과 두 PPO 분기의 가중치·수집·평가 자료를 모두 보존한다. 추가 학습을 자동으로 연속 실행하지 않는다. 다음 변경은 동일 자료·동일 업데이트 수의 비교나 Memory 행동 trace 분석으로 원인을 분리한 후 결정해야 한다.
