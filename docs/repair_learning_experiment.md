# 보상 복구·분기/도구 SFT·Target MSE·두 라운드 PPO

**버전2 완료:** SFT34+312단계,37게임×2판×2라운드 PPO1,210단계와 사후4게임×3시드 평가를 완료했다. 최종 정책1577·11개 체크포인트 파일 해시 검증 통과다. 고정 CE는0.3191→0.2364→0.2398이지만 실제 성능 개선은 확인되지 않았고 Tower 배치/처치는0/3이다. [완료 결과](repair_learning_results.md)를 우선하며 아래 접수·복구 기록은 이력이다.

후속 복구: 버전1은24판 비교 후 정책1227을 선택하고 Target MSE를 완료했지만, 첫 SFT의 `DistributedContext`가 env rendezvous의 MASTER_ADDR를 요구해 중단됐다. SFT·PPO 업데이트는0회다. 선택 점수는1215=0.0356644,1227=0.0397326(시작률은10/12,9/12)이며 고정 기준을 유지했다. MSE 검증은기존0.000629893을 개선하지 못해 원래 head가 보존됐고,60epoch 전부 초기 가중치보다 검증 선택 점수가 낮지 않았음을 확인했다.

이를 한 번의 file rendezvous와 두 SFT 단계의 context 재사용으로 수정했다. MASTER_ADDR/PORT 없이 실제 CPU Gloo 통신·gradient 동기화·context 재사용을 검사하고 총95개 회귀 검사와 추가 입력 검증을 통과했다. [복구 버전2](https://www.kaggle.com/code/dannyahn/gga-repair-sft-mse-ppo?scriptVersionId=390062055)는15:36 UTC에 접수됐으며24판 비교·MSE 기록을 SHA 검증해 재사용한다. 원본 데이터/정책은 보존하고, 새 실행 증거는 `.tools/repair-learning-v2/`를 우선한다. 아래 버전1 접수 기록은 당시 상태다.

2026-12-29 14:09 UTC에 dannyahn의 [버전1](https://www.kaggle.com/code/dannyahn/gga-repair-sft-mse-ppo?scriptVersionId=390025955)을 접수했다. 로컬94개 회귀 검사와 추가 입력 검사를 통과했고 비공개413MB 입력 업로드를 완료했다.14:13 UTC 로그는 GPU 배정·오프라인 사전 검사 통과·실험 프로세스 진입을 확인하며, 모델 로딩 완료·시작 모델 선택·SFT/PPO 업데이트는 아직 확인되지 않았다. 이후 상태는 `.tools/repair-learning-v1/latest-status.json`과 원본 로그를 우선한다.5분 간격 모니터를 실행했다.

사용자가 요청한 새 실험이다. 이전 정책1215→1227의12라운드 실행은 완료 상태로 보존하며, 그때 수집한 on-policy 버퍼를 새 보상 PPO에 재사용하지 않는다. 로컬 실행 증거는 `.tools/repair-learning-v1/`, 노트북은 [repair_learning_pipeline.ipynb](../kaggle/repair_learning_pipeline.ipynb)다. 준비·접수·GPU 배정·실제 단계는 deployment, receipt, latest-status를 구분해 확인한다. 이 문서는 실행 계획이며 결과를 선행 주장하지 않는다.

## 실행 순서

1. 동일 RTX Pro6000·Internet OFF·Qwen3-VL-4B-Thinking·동일 하네스에서 정책1215와1227을 비교한다. Target·Tower·Memory·Asteroid 각3시드(9515001~9515003)로12판씩 실행한다. 게임별 평균 정규화 목표 점수의 평균 + 0.02×시작 성공률로 선택하며, 동률은1215를 선택한다. Tower 목표는 웨이브 보너스가 아닌 실제 kill_points다. 선택에 사용한 검증 시드를 최종 비교에도 쓰므로 봉인된 test 점수로 주장하지 않는다.
2. 선택 모델의 Target motion head를 기존 가중치에서 MSE 학습한다. 공개된 현재/이전 이미지·선택 box만 입력으로 쓰고, 원래 native object의 미래 위치는 훈련 정답으로만 사용한다. 학습2,234행·검증1,157행이며 에피소드는 분리돼 있다. 원래 head도 최선 검증 가중치 후보로 남겨 무조건 새 가중치로 교체하지 않는다.
3. 검증된 기존 성공 시연207행으로 짧은 bootstrap SFT를 한다. 37게임을 모두 포함하며 중첩된 sub-agent 반환의 skip·제거된 자동 제어기 정답도 필터링한다. 고정 CE 검증32행은 학습에서 제외한다.
4. 현재 모델의 실제 궤적에서 실패 지점을 고르고 후보4개를 비교한다. 모델이 만든 직접 행동·관찰/실험·위임·대안을 포함하며, 동일 모델의 후속 플레이를 paired seed로 두 번 확인한다. prefix 픽셀·입력·요청 검사를 완화하지 않는다. 강제 후보·교정 정답은 SFT 전용이고 PPO 경험으로 취급하지 않는다.
5. 별도 수집용 공개 절차 안내로 관찰→실험→검증→기억→실제 행동/복귀 시연을 모은다. 모델이 모든 호출과 입력을 작성한다. 실제 점수 향상이 없는 완료 절차는 protocol-only SFT로 분류하며 native success로 표시하지 않는다. 새 정답48행·paired root2개·완료 절차2개가 최소 gate다. 미달 시 자료·체크포인트를 보존하고 다음 단계 완료를 주장하지 않는다.
6. 새 교정 정답을2회 표집하고 기존 성공 시연을 섞어2epoch SFT한다. SFT 후 같은12판을 평가해 언어 SFT/MSE의 효과와 뒤의 PPO 효과를 구분한다.
7. **37게임×2판=74판을 모두 수집한 뒤 전체 유효 호출2epoch PPO**, 이를2라운드 실행한다. 총148판이 계획량이다. 게임별 반복 판이 생겨 같은 게임의 다른 에피소드 MC return을 baseline으로 사용할 수 있다. 각 PPO 라운드 뒤 기존 성공 시연을 게임당 최대3개씩 별도 CE 복습하며 PPO 중요도 비율과 섞지 않는다. PPO와 복습 전체가 중단되면 기존 actor/optimizer/RNG로 rollback한다.
8. 마지막 정책으로 동일4게임×3시드12판을 평가한다. 선택 모델→SFT 후→PPO 후의 원점수·실제 목표·시작 성공·도구/역할·반복 행동·입력 소유권을 보존한다. 공식 Kaggle 점수가 아니다.

## 보상 복구

기존 native score·처치·피격·미스·미로 delta는 유지한다. Legacy startup tracker는 명시적으로0으로 두되, 실제 MC가 소비하는 native clock ledger에 아래 보조 보상을 별도로 연결했다. 따라서 옛 lifecycle reward와 이중 합산하지 않는다.

- 실제 menu/setup→유효 playing 전환: 한 번만 +0.005. 처음부터 playing인 게임은 지급하지 않는다. 재시작으로 반복 지급하지 않는다.
- 8초 grace 이후 시작 전 메뉴 지연: 초당−0.0002, 에피소드 최대−0.01.
- 끝까지 시작하지 못함: −0.025.
- 같은 discrete click/key tap이4회 이상 반복되고 실제 실행 ack·거의 없는 화면 변화·목표/상태 변화 없음이 함께 확인됨: 회당−0.001, 에피소드 최대−0.015.
- skip·대기·hold·sequence·진행 중 프로그램·실제 진행·화면 전환은 반복 벌점 대상에서 제외한다. 이벤트는 효과가 끝난 native frame에 귀속한다.

성공 없이 의미 없는 행동을 모두 일률적으로 벌주지 않는다. 보조 보상은 native score와 구분해서 `repair-reward.json`과 `call-value-credit.json`에 기록한다. 이전 보상으로 수집한 캐시는 새 계약에서 거부한다.

## 좌표 MSE 도구와 입력 소유권

언어 모델에도 별도 좌표/도구 수업을 제공한다. native 학습 split에서32개 공개 관측을 골라 `predict_point` 요청과 실제 head 응답 뒤의 좌표 정답을 각각 SFT한다(64행). 별도 validation split의8개 관측16행을 고정 검증에 더한다. 미래 정답 좌표는 target에만 있고, 프롬프트에는 공개 이미지·선택 영역·실제 head 추정만 들어간다. 이 보조 지도는 실제 게임에서 명중한 궤적으로 표시하지 않는다. PPO 뒤 복습에도 학습 split의8개 관측16행을 포함한다.

`predict_point(box,horizon_s)`는 모델이 선택한 현재 공개 영역에 대해 좌표·불확실성만 반환한다. 자동 조준·표적 선택·클릭 교체·자동 기억·미로/패들 제어를 추가하지 않는다. 모델이 반환된 좌표를 사용할지 판단하고 다음 입력을 명시적으로 요청해야 한다. read budget·동일 관측 캐시·마지막 내부 호출에서 조회 제외 규칙을 적용한다.

motion head의 훈련 도메인은 움직이는 원형 표적이므로 다른 게임에서의 일반화는 가정하지 않는다. 실제 게임 평가에 native truth 브라우저를 설치하지 않는다. 학습한 head는 actor 체크포인트에 함께 저장하며, 기존 disabled placement head로 입력을 자동 보정하지 않는다.

## 운영과 재현

`python -m scripts.prepare_repair_learning` → `python -m scripts.preflight_critic_ppo --root .tools/repair-learning-v1` → `python -m scripts.run_critic_ppo --root .tools/repair-learning-v1` 순서다. 추가 native-input 검사 엔트리는 `repair_learning_cycle.py --startup-check`다. 업로드는 dannyahn의 새 비공개 Dataset/노트북을 사용하고 API 접수 intent/receipt로 중복 실행을 막는다.

세션 상한은11시간이다. 완료 라운드 tensor는 checkpoint 저장 후 검증된 무손실 압축으로 보관하고1GiB 여유 공간을 사전 검사한다. source·checkpoint·수집 자료는 보존한다. 자동 모니터링은5분 간격이며, API429에는 반복 요청을 중단하고 입력 회수 제한과 학습 오류를 구분한다.

핵심 결과 파일은 `model-selection.json`, `target-motion-mse-training.json`, `correction-gate.json`, `repair-training-plan.json`, `validation-*.json`, `sequential-state.json`, `repair-comparison.json` 및 최종 checkpoint manifest다. GPU를 사용한 모델 실행·학습 성공 여부는 로컬 검사 결과와 구분해서 보고한다.
