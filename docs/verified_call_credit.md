# 조회 귀속과 Memory 짝 선택 교정 PPO

사용자 요청으로 조회의 미래 처치 보상 상속을 제거하고 Memory turn 단위의 성공·실패·무효 입력을 구분했다. 정책200420·37게임·98개 수집 계획·게임별 episode 시간·1회 전체 배치 업데이트·LR3e-7·고정 scale·같은3시드4게임 평가 조건은 앞선 저비용 신호 실험과 맞춘다. 실패한 정책220501을 시작 모델로 사용하지 않는다.

## 실제 적용하는 귀속

`kaggle/verified_call_credit.py`가 action의 `model_action_audit.sample_id`와 실제 실행 frame을 사용한다. 같은 trace row에 조회와 클릭이 함께 있어도 조회를 물리 입력 owner로 포함하지 않는다. 이전 helper가 row의 모든 sample ID를 owner로 기록하던 출력도 새 실험에서는 교정했다.

- `find_ui`, `vision`, `crop`, `track_objects`, `predict_point`, `scene_snapshot`, `recall_observation`, `verify_transition` 등의 조회에는 **미래 team return을 사용하지 않는다**. 증거가 부족한 조회는 task credit0이고, 확인된 자기 반복 조회 비용만 낸다. 다른 호출의 미래 비용도 상속하지 않는다.
- `find_ui`·tracking·point 예측의 명시적인 target 영역에 같은 decision의 실제 클릭이 들어가고, Target 명중 또는 Memory pair 증가까지 확인된 경우에만 작은 read-use credit을 허용한다. native 증가량의 최대10%, 판 전체0.005 한도이며 입력 측 return에서는 같은 몫을 뺀다. passive Tower 처치는 이 조건에 쓰지 않는다. 좌표 일치와 결과는 보수적인 **proxy**이며 그 조회가 인과적으로 필요했다는 counterfactual 증명은 아니다. 일반 crop의 큰 화면 영역만으로는 보상하지 않는다.
- Memory는 이후 다른 짝을 맞췄다는 이유로 앞선 틀린 선택을 양의 return으로 만들지 않는다. pair가 확인된 turn에만1/8의 성공 보상을 배정한다. 새 native audit에서 앞서 실제 공개한 첫 카드의 호출이 확인되면 두 공개 입력에 절반씩 준다. 조회 share가 있다면 먼저 제한된 몫을 나눈다.
- Memory 외 실제 제어 호출에는 기존 장기 team return을 유지한다. 이 실험은 모든 입력의 인과적 한계 기여도를 구한 COMA가 아니다. 비용은 호출 자신의 비용으로 제한하고, value baseline·scale·old logp와 환경 점수 기록을 별도로 보존한다.
- 조회·Memory local objective에는 과거 전체 게임 return을 예측한 baseline을 적용하지 않는다. local baseline은0으로 두어 잘못된 value를 차감하지 않는다. 다른 제어 호출의 state baseline과 기존 MC 목표는 유지한다.

## Memory 세부 비용

| 사건 | 호출에 부과하는 비용 |
|---|---:|
| 실제 첫 카드 공개 |0|
| 처음 관찰한 틀린 짝 |0.001|
| 이미 실패를 확인한 같은 짝 재선택 |0.005|
| 이미 공개되거나 맞춘 카드의 무효 클릭 |0.002|
| 짝 뒤집기 처리 중 무효 클릭 |첫1회0, 반복되면0.002|
| 입력 없는 정상 대기 |0|

추가 Memory 비용은 판당0.02, 재시작 등 기존 비용을 포함한 전체 비용은0.03으로 제한한다. 첫 업데이트에서는 λ0.2를 곱하므로 처음 틀린 짝의 실제 advantage 비용은0.0002다. pair 성공0.125보다 훨씬 작게 두어 필요한 탐색을 과도하게 벌주지 않는다. idle이 항상 나쁜 선택이라는 일반 보상은 이번 변경에 추가하지 않았다.

`kaggle/memory_credit_environment.py`는 pinned Memory HTML에 읽기 전용 outcome audit를 붙인다. 카드 위치 index·first reveal·match/mismatch·ignored reason·moves/pairs·board generation만 기록하며 숨겨진 문양은 기록하지 않는다. 점수·타이머·조건·입력·카드 선택을 바꾸지 않고, 모델 입력이나 tool에 private audit를 제공하지 않는다. 새 학습에서는 이 audit가 없으면 중단해 옛 counter-only 추정으로 조용히 대체하지 않는다.

옛 기록에는 moves+1·pairs 불변으로 mismatch를 확인할 수 있지만 첫 카드가 실제 공개됐는지, 이전 실패와 동일한 카드 쌍인지까지 확정할 수 없다. 따라서 처음/알 수 없는 mismatch와 동일 좌표 연속 클릭의 counter 무변화 후보만 분류하고, known mismatch라고 꾸며내지 않는다. 새 학습은 native audit로 이 모호함을 줄인다.

## 기존 기록 검증과 실행

`scripts/audit_verified_call_credit.py`로 앞선98개 계획과1개 재시도, 총99개 trace를 재검증했다. 조회84개 중 기존 양의 미래 task return을 받던25개가 있었고, 실제 사용 효과가 확인된 조회는0개여서 새 조회 양의 credit도0개다. Memory에서는 counter로 확인한 mismatch10건과 무변화 연속 클릭 후보16건을 분리했다. 추가 Memory 비용은 두 판 합계0.04였고, pair 성공 보상0.125는 local credit에서도0.125로 보존됐다. 추가 모델 호출은0회다. 이는 실제 게임 성능 개선 결과가 아니다.

합성 trace 검사와 실제 headless 브라우저에서 first reveal·이미 공개된 카드 무효 클릭·mismatch·match·이미 맞춘 카드 무효 클릭의5개 native branch를 검사했다. 브라우저 기능 검사에서만 DOM labels를 사용해 match/mismatch 분기를 만들었으며 학습 시연은0개 생성했다. 모델 플레이나 학습 정답에 테스트용 선택을 넣지 않는다.

노트북은 [verified_credit_ppo.ipynb](../kaggle/verified_credit_ppo.ipynb), 준비기는 `scripts/prepare_verified_credit_ppo.py`다. 실행 자료와 증거는 `.tools/verified-credit-ppo-v1/`에 있다. RTX Pro6000·Internet OFF·최대4시간·1라운드·1step이다. 접수 영수증과 optimizer 로그를 구분한다. 완료 후 `scripts/watch_verified_credit_ppo.py`가 시작200420·기존210422·직전220501·새230601의 같은12개 case를 대조한 `comparison-versus-controls.json`을 만든다. 추가 평가를 위해 이전 점수를 재생성하지 않는다. 자동 모델 승격은 하지 않는다.

139개 검사와 독립 worker startup, 실제 headless Memory 브라우저의5개 분기 검사를 통과했다. 2026-12-31 23:23:37 UTC에 [hyeonsoo15 버전1](https://www.kaggle.com/code/hyeonsoo15/gga-verified-credit-ppo)을 API로 접수했다.5분 간격으로 GPU·모델·수집·PPO·평가를 확인한다. 접수만으로 학습 시작이나 실제 성능 개선을 주장하지 않는다.

이전220501 실험과 config를 대조한 결과 변경 key는 `credit_assignment`와 새 체크포인트 번호인 `output_policy_versions`뿐이다. 수집 seed·sampling seed·시간창·scale·시작 가중치·학습률·평가 조건은 같다. private Memory audit와 새 credit 계산의 source 차이는 별도로 SHA에 고정했다.23:24 UTC 로그에서 GPU 배정·초기화와 traceback 없음은 확인했으며, 모델 준비·수집·optimizer는 아직 관찰되지 않았다.

## 완료 결과

2027-01-01 02:19 UTC에 COMPLETE를 확인했다.98개 수집 계획·37게임·3,450유효 호출의 전체 배치1회 업데이트로 정책230601을 만들고, 같은3시드4게임 사후12판 평가를 마쳤다. 회수 오류는 없으며 최종 체크포인트11파일 SHA와 감사ZIP CRC를 검증했다. 비교 파일은 `.tools/verified-credit-ppo-v1/comparison-versus-controls.json`이다.

| 지표 |직전220501|조회·Memory 교정230601|
|---|---:|---:|
| 학습 loss |−0.021090|−0.013755|
| gradient norm |0.067202|0.095503|
| 추정 gradient SNR |0.198058|3.476949|
| 독립 시드 반분 cosine |0.120844|0.714184|

이번 배치에서는 신호 일관성이 좋아졌지만 서로 다른 자료·actor credit 목표의 측정이므로 효과의 확정적 인과 추정이나 loss의 직접 비교로 해석하지 않는다. Memory 포함4개 저장 호출의 post-update 검사에서는 clip0.1 범위 밖 토큰 비율이 모두0이었다.

| 게임 |시작200420|기존 PPO210422|직전220501|교정230601|
|---|---|---|---|---|
| Target |0·46·96|0·0·91|0·0·96|0·0·96|
| Tower |150·50·150|150·246·150|194·150·150|162·150·150|
| Memory(맞춘 쌍) |1·1·0|1·1·0|0·0·0|2·1·0|
| Asteroid |940·540·0|760·0·260|520·0·230|500·0·180|

12쌍 정규화 평균은 시작0.048162, 기존 PPO0.043382, 직전0.016684, 교정0.045588이다. 교정은 직전 대비173.2% 높고 기존 PPO보다5.1% 높지만, 시작200420보다5.3% 낮다. 공식 Kaggle 점수가 아니며3시드·실시간 실행의 제한된 결과다. Memory 퇴행 회복과 다른 게임의 정체·퇴행을 함께 보고한다. 전체 모델이 원래보다 좋아졌다고 결론 내리거나 자동 승격하지 않는다.

실제 native 결과에서도 Memory는pairs2·1·0으로 확인했다. Tower 첫 시드는 타워2기·처치점수12·잔여목숨5였으며 다른 두 시드의 처치점수는0이었다. Memory는8쌍 완수나 Tower 전체 wave 완수를 달성한 결과가 아니다. 새 audit는 관찰용이며 모든 실제 행동은 모델이 선택했다. 추가 PPO는 자동 실행하지 않는다.
