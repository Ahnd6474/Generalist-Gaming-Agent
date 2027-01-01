# 정책200420: potential shaping·seed replay·전체 게임 PPO

**실행 완료:** [정책200422의 실제 게임 비교 결과](outcome_cost_ppo_results.md).148판 수집·PPO12회·사후12판 평가를 마쳤고 전체 개선은 확인되지 않았다. 최종11파일과 감사ZIP을 검증·보존했으며 현재 추가 학습은 실행하지 않는다. 아래는 설정과 오류 수정 이력이다.

사용자 요청에 따라 PBRS와 PLR식 seed replay를 모두 켠다. RUDDER는 이번 실행에 포함하지 않는다. 최신 수정 실행은 `.tools/outcome-cost-ppo-v2/`의 영수증·로그가 근거다. 버전1은 아래 초기화 오류로 중단됐다. 이 문서의 설정은 GPU 학습 완료나 성능 개선의 증거가 아니다.

2026-12-30 18:37:25 UTC에 [hyeonsoo15 노트북 버전1](https://www.kaggle.com/code/hyeonsoo15/gga-outcome-cost-all-game-ppo)을API로 접수했다. 배포 전 최종101개 검사와 실제Chromium1배속 검사를 통과했다. 접수 직후에는GPU optimizer 실행을 아직 관찰하지 않았다.

## 버전1 오류와 수정

GPU·모델 로딩 후 정책200420의 Target 기준 평가3판은89·118·0점이었다. 다음Tower 초기화에서 시작UI 준비 검사가 실패했고, 후속get_score에서`Tower lacks verified 1x environment contract`가 원래 오류를 가렸다. PPO 수집0판·optimizer0단계였으므로 학습loss는 없다.

원인은 같은 HTML에 Tower1배속/감사 Hook과 delta계측 Hook이 따로 등록된 것이다. 고정 runtime의`instrument()`는 path를dictionary key로 써서 뒤쪽Hook이 앞쪽Hook의 결과를 덮어쓴다. 기존BrowserEnv검사는 delta계측을 추가하지 않아 이 조합을 검증하지 못했다. 누락을 재현하는 회귀 검사와 같은path의 텍스트패치를 하나의 pinnedHook으로 합치는serve-time수정을 추가했다. 서로다른SHA·binary변환·중복anchor는 합치지 않고 거절한다. 원본runtime·게임asset은 변경하지 않는다. 초기화 실패 시 감사를 뒤늦게 덧씌워 원래 예외를 가리는 문제도 고쳤다.

실제Kaggle경로와 같은unpaused Game/DeltaTrainingBrowser 검사에서Tower는menu·1배속·tower_audit·private_delta를 함께 확인했고Maze도playing·private_delta로 준비됐다. 두 경우 모두frame4에서준비됐고, 수정후102개검사가 통과했다. `.tools/outcome-cost-ppo-v2/realtime-browser-check.json`이 실제브라우저근거다.

버전1의초기체크포인트11파일은SHA검증했고, 완료Target3판의episode·transitions·action-ownership9파일을회수했다. 모델가중치·시드가같은Target3판을새Input의SHA고정prefix로재사용하고Tower부터기준평가를이어서수행한다. PPO 설정·37×2수집·potential·seed replay는유지한다. 실제새접수상태는`.tools/outcome-cost-ppo-v2/run-upload.json`을본다.

수정버전2를2026-12-31 00:05:20 UTC에동일Kaggle노트북으로접수했다. 승인된RTX Pro6000·Internet OFF·11시간을유지하며,5분간격모니터의최신상태는`.tools/outcome-cost-ppo-v2/latest-status.json`에저장한다. 접수영수증만으로수집·업데이트가시작됐다고판단하지않는다.

로컬 노트북은 [outcome_cost_ppo.ipynb](../kaggle/outcome_cost_ppo.ipynb)다. 정책200420의 실제 adapter digest와 보조 head 파일을 검증해 고정하고, SFT optimizer는 가져오지 않는다. 승인된 hyeonsoo15 계정·RTX Pro6000·대회 연결·Internet OFF·최대39,600초로 준비한다.

## 수집과 업데이트

한 라운드는37게임×2판이다. 첫37판은 매 게임 새 시드, 다음37판은 각 게임의 seed bank에서80%확률로 replay를 선택하고 나머지는 새 시드로 한다. 처음 bank는 기존 학습 시드202개이며 평가 시드는 제외한다. Replay의 우선순위는 높은 원점수가 아니라 원래 과제 return과 사전 raw-task value의 평균 절대 오차이며20%staleness 혼합을 사용한다. 각 라운드의 계획은 저장해서 중단·재개 때 바뀌지 않는다. 라운드가 완료된 뒤 bank를 갱신하며, PPO에는 매번 현재 동결 정책으로 새로 생성한 호출만 넣는다. 과거 행동·old logp를 새 정책 표본으로 재사용하지 않는다.

수집 중 actor와 세 value head를 고정한다. 74판을 마치고37게임 모두 유효 호출이 있어야 업데이트한다. 모든 유효 호출을2epoch 사용한다. epoch마다 게임별 호출을 최대4개의 비어 있지 않은 조각으로 나누고, 각 optimizer step은 모든37게임의 조각을 누적한다. 어느 게임의 호출이 부족하면 step 수를 줄이며 중복으로 채우지 않는다. 한 게임 내 조각의 합 가중치는1/37이다. `game_count`, `nonzero_advantage_game_count`, `effective_batch_calls`를 기록하므로 게임은 포함됐지만 보상 신호가0인 경우도 구분한다.

## 보상·potential·cost

실제 native 과제 return을 기본 목표로 유지한다. Tower는 기존 보상 설정의 실제 처치 점수를 사용하고 항상1배속이다. 웨이브 경계에서 게임이나 memory를 초기화하지 않는다. 대기·장시간 유지 입력·정상 이동·Asteroid 사격은 단순 반복이라는 이유로 비용을 주지 않는다. 확인 가능한 동일 화면의 중복 조회, 유효 배치 없는 선택 취소 순환, 진행을 버리는 재시작 등에만 작은 비용을 해당 호출ID로 연결한다. 비용은 판당0.03으로 제한한다. 정상 시작 보너스0.005와 실패 패널티0.02는 판당 한 번만 적용한다.

`F_i = 0.1 × (γ^duration × Φ_next − Φ_i)`

`Φ_i = clip(raw-task MLP(prefix, role, remaining time), 0, 1)`

`A_task = shaped_MC_return − old_shaped_linear_value`

`A_cost = cost_return − old_cost_value`

`A = A_task − λ × A_cost`

시간 예산을 포함한 실제 에피소드 끝에서Φ=0으로 처리하고, discounted shaping return이 원래 return−0.1Φ로 telescoping하는지 검사한다. 각 head는 응답 생성 전 public prefix와 역할·남은 시간만 보며 비공개 정답을 입력으로 쓰지 않는다. 선형 head는 shaped return, MLP는 원래 과제 return, cost head는 비용 return을 예측하도록 각각MSE로 학습한다. head를 처음에는0으로 초기화하므로 첫 라운드의potential은0이고, 첫 value fit 이후 두 번째 라운드부터 작동한다. round별 predictor 버전을 남긴다.

정확한 value에 도달하면 PBRS의 기대 정책 gradient는 원래 목표와 같을 수 있다. 별도 head를 사용한다고 새로운 성공 정보가 생기는 것은 아니며, 보상 밀도 변화가 실제 개선으로 이어지는지는 실험으로 확인해야 한다. 전체 호출의 보상은 시간과 이후 성과에 연결되고, 처치 순간에 겹친 모든 입력을 정답SFT로 바꾸지 않는다.

비용 계수λ는 초기0.2, 목표 비용0.01, round 후 projected dual gradient로0~2범위에서 조절한다. 이는PID가 아니다. PPO-Clip0.1·학습률5e-7·KL penalty0·target-KL 중단OFF를 유지한다. advantage는 게임별 scale만 조정하고 평균을 빼서 무신호를 양수로 만들지 않는다.

## 검증과 결과 해석

Target·Tower·Memory·Asteroid를 같은 새3시드에서 전후 각각12판 평가한다. 예전Tower2072점은3배속이었으므로 재사용하지 않는다. 실제 타워 수·처치·생명, Target명중과실패, Memory짝과재시작, Asteroid시작·점수·피해 및 도구 사용을 원본trace와 함께 본다. 자동 플레이 제어기는 없다.

첫 배포 전 최종101개 검사와 실제Chromium1배속 검사를 통과했다. GPU의 실제 모델 로딩·수집·optimizer 실행은 로그로 별도 확인한다. 시간 경계에서는 완료 호출과 체크포인트를 보존하며, 미완료 전체 게임 수집으로 부분 PPO를 실행하지 않는다. 비용·potential·replay를 함께 켠 이번 실행은 전체 설계의 전후 비교이며, 개별 기법의 기여를 분리한A/B는 아니다.
