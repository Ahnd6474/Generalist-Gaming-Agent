# 정책200420에서 수정한 짧은 PPO

사용자 요청으로 [이전 퇴행 감사](outcome_ppo_failure_audit.md)의 보상 순서·critic·potential/baseline·replay 문제를 수정했다. 새 노트북은 [guarded_outcome_ppo.ipynb](../kaggle/guarded_outcome_ppo.ipynb), 준비·실행 증거는 `.tools/guarded-outcome-ppo-v1/`에 둔다. 코드와 검사 통과를 GPU 수집·학습 완료로 해석하지 않는다.

2026-12-31 06:41:05 UTC에 [hyeonsoo15 새 노트북 버전1](https://www.kaggle.com/code/hyeonsoo15/gga-guarded-outcome-ppo)을API로접수했다. 최종114개검사·독립worker startup·실제unpaused Tower/Maze검사를통과했다.5분간격모니터로GPU·모델로딩·성공수집·PPO·사후평가를확인하며,접수직후optimizer실행은아직관찰하지않았다.

## 98판 수집과 Target 추가 수집 재개

첫 실행은98판 수집 후 성공 조건에서 정상 보류됐다. Tower20판 중4개 시드1661001·1661006·1661009·1661011에서 배치→처치→생존을 확인했다. 해당 처치 점수는72·24·20·100이었다. Target8판에서는1941701 한 시드의1명중만 확인돼,2개 시드 문턱을 유지한 채 PPO를 실행하지 않았다. 정책은200420,optimizer0회다. 이는 실행 오류나 학습 완료가 아니다.

체크포인트와6,189,822,370바이트의98개tensor 버퍼를 회수·SHA검증했다. `.tools/guarded-target-continuation-v1/`의 후속 실행은 원본Kaggle Output을 Input으로 연결해98판을 재사용하고 Target24판을 덧붙인다. 원래98개 계획의 prefix·가중치 digest·보상·하네스·PPO 확률은 변경하지 않는다. 안전한 append-only manifest 이관 검증과116개검사를 통과했다. 새 노트북은 [guarded_target_continuation.ipynb](../kaggle/guarded_target_continuation.ipynb)다.

기존12판 기준 평가도 재사용하고 actor·optimizer·critic·quality version0을 복원한다. 수집 호출ID는 원본 최대4116 이후부터 이어가 중복되지 않게 한다. 성공/실패 모두 유지하며 Tower·Target각2개 성공 시드 조건을 낮추지 않는다. 재개 첫 라운드에서는 추가Target24판만 새로 수집한다. 이후라운드의 전체 계획도122판으로 늘려Target표본을 확보한다. 각 PPO step의37게임 포함·같은3개 평가시드·최대2라운드/4step은 그대로다.

2026-12-31 09:37:09 UTC에 [Target 추가 수집 버전1](https://www.kaggle.com/code/hyeonsoo15/gga-guarded-target-continuation)을 API로 접수했다. RTX Pro 6000·Internet OFF·최대11시간 조건이다. 접수 영수증은 학습 시작 증거와 구분하며, 실제 버퍼 재사용·추가 수집·optimizer 실행은 후속 실행의 `latest-status.json`에서 확인한다.

이관은 원본 파일을 수정하거나 old logp를 다시 쓰는 방식이 아니다. 새 Input의 서명된 자료 목록과 원본파일 해시를 대조해 작업 폴더로 복사하고, 확대된 case plan의 manifest를 별도로 작성한다. 기존 trace JSON은 함께 보존하며 원래 이미지 자료는 원본 notebook Output에 남긴다. 실제 접수·GPU·복원·Target 추가 수집·PPO 상태는 후속 실행의 `run-upload.json`, `latest-status.json`에서 확인한다.

초기 가중치는 정책200420의 SHA고정 adapter이며 이전 PPO 정책200422나 optimizer를 이어받지 않는다. 이전 실험과 모델 번호가 겹치지 않도록 새 분기의 업데이트 후 번호는210421·210422로 예약했다. RTX Pro6000·Internet OFF·대회 연결·최대11시간·PPO-Clip0.1·KL penalty0·target-KL 중단OFF를 유지한다.

## 바꾼 보상

- 미시작 패널티를−0.02에서−0.18로 바꿨다. native 보조 패널티와 최대로 허용한 낭비 비용을 합쳐도, 무성과 플레이보다 미시작이 유리해지지 않는지 검증한다.
- Tower 처치 점수와 고정 정규화 기준2000은 유지한다. 생명 손실 보조 벌점은 기존의20%로 줄여 최대0.05→0.01로 제한한다. 시작 보너스0.005를 포함한 무처치 전멸은−0.045→−0.005가 된다. 원래 게임의 점수·생명·배속은 바꾸지 않는다.
- 낭비 비용의 목표0.01과 계수λ를 게임별로 관리한다. 다른 게임의 낮은 비용 때문에 Tower의 비용 계수가 내려가지 않게 한다.
- 종료 시 미실행 호출 구간에 들어간 지연 사건을 마지막 실행 호출로 되돌려 기록한다. task/cost MC는 미래 team return이며 COMA 같은 인과적 한계 기여도 추정으로 과장하지 않는다.
- 기존 기록8판의 새 보상 재계산은 `reward-record-regression.json`에 둔다. 실제 새 정책 성능 결과가 아니라 보상 회귀 검사다.

## critic 품질과 potential 동기화

게임별로 고정한 시드 hash로 value 학습·검증을 분리한다. 같은 시드의 다른 궤적은 같은 쪽에 넣고, 다음 라운드에서도 검증 시드를 학습으로 돌리지 않는다. head 회귀는 게임별 합 가중치를 맞추고 검증 macro MSE가 가장 낮은 epoch를 선택한다.

사용 조건은 게임별 독립 학습 시드2개 이상, 검증 시드2개 이상, 검증 호출12개 이상이며, MSE가0 predictor의90% 이하여야 한다. 통과하지 못한 task/cost head는0 baseline, potential은0으로 복귀한다. 학습된 head가 있다는 이유만으로 actor에 사용하지 않는다. cost 예측은0~0.03으로 제한한다. 각 수집 라운드에서는 head와 통과 여부를 고정하고 호출별로 실제 적용값·원래 예측값·version을 남긴다.

`F = α(γ^duration Φ_next − Φ)`, 종료Φ=0을 유지한다. raw task value를 학습하고, 매 호출에서 `V_shaped = V_raw − αΦ`로 같은 버전의 baseline을 만든다. 따라서 완결MC에서는 `G_shaped−V_shaped = G_raw−V_raw`이다. 이 상쇄가 되는지 검사하며, 동기화한 potential이 별도 성공 보상을 만들어낸다고 주장하지 않는다. α는0.1이며 quality gate가 거절한 게임의Φ는0이다.

## replay와 성공 수집

각 라운드 첫37판은 모든 게임의 새 시드다. 다음37판은 성공한 학습 시드50%·측정된 시드30%·미측정 시드20%의 별도 pool에서 선택한다. pool이 비면 남은 pool의 비율을 재정규화한다. 성공 pool은 seen pool에도 속하므로 실제 성공 시드 확률은50% 이상일 수 있다. seen pool 내부는 오차 크기 자체 대신 rank와20%staleness를 사용한다. 많은 미평가 시드가 작은 measured-error 값을 압도하지 못한다.

기존 정책200420의 학습 시드74판에서는 성과·seed 정보만 재사용한다. 초기 priority는 새 보상으로 다시 계산한다. 옛 행동·tensor·old logp를 새 PPO 표본으로 넣지 않는다. 성공 시드 기록도 새 정책으로 다시 플레이한다.

기본74판 외에 **Tower18판·Target6판**을 고정 추가한다. Tower는 라운드당총20판·150초, Target은8판·60초다. Tower 추가 시드는 기존 train bank에서, Target은 기존 학습용 성공 시드2개와 새 시드를 사용한다. 모델이 직접 선택한 행동만 실행하며 게임 자동 제어기나 정답 좌표로 대체하지 않는다.

추가 후보 판은 성공만 골라 PPO에 넣지 않는다. 실패도 전부 보존해 같은 round buffer에 넣는다. 매 라운드 서로 다른 학습 시드에서 Tower·Target의 검증된 진행이 각각2개 이상 있어야 업데이트한다:

- Tower: 실제 타워 증가→웨이브 진행 중 실제 처치→예산 끝 생존, 같은 판 내 재시작 없음.20웨이브 완수와는 구분한 부분 진행 사례다.
- Target: native 명중 확인. 도구를 썼다는 사실만으로 성공으로 세지 않는다.

조건이 부족하면 자료와 체크포인트를 저장하고 PPO를 보류한다. 실패 사례를 성공으로 바꾸거나 문턱을 조용히 낮추지 않는다.

## PPO와 비교

한 라운드98판, 두 라운드196판을 계획했다. 전체 유효 호출을1epoch 사용하며, 라운드당 최대2회의 optimizer step으로 짧게 실행한다. **각 step마다37게임을 모두 포함**하고 게임별 누적 가중치를 동일하게 맞춘다. 희소한 게임의 호출이 부족하면 step 수를 줄이며 복제 호출로 채우지 않는다. 학습률은3e-7이다.

critic 회귀와 actor 업데이트 중 예외가 나면 actor·optimizer·critic·quality gate·λ·potential 버전을 복구한다. actor 업데이트 후 value head가 중간 상태로 남지 않도록 한다. 체크포인트와 입력 자료는 보존한다.

Target·Tower·Memory·Asteroid는 기존과 같은 시드9935001·9935002·9935003, 같은 evaluation sampling seed9937000 기준으로 학습 전후12판씩 실제 플레이한다. 이번에는 이전 baseline 파일을 참고 자료로 보존하되 학습 전 평가도 새로 실행한다. Tower 평가는 전후 모두1배속·120초다. 실제 배치·처치·명중·반복·시작·도구 사용을 원점수와 함께 확인한다. 공식 Kaggle 점수와 구분한다.

사전 검사는 전용 `tests/test_guarded_outcome_ppo.py`와 기존 PPO·확률·보존·문맥·Tower 회귀 검사, 독립 worker startup 검사, 실제 unpaused Tower/Maze 초기화 검사로 진행한다. 실제 접수·GPU·수집·optimizer·사후 평가는 `run-upload.json`과 `latest-status.json`의 시각과 버전을 확인한다.
