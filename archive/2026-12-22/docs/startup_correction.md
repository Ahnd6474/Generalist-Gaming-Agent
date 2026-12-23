# 시작 실패 보상과 시작 버튼 교정 학습

사용자 요청으로 시작 실패도 학습하도록 보상을 수정하고, 검증된 시작 동작을 지도학습한 뒤 장기 RL을 이어간다.
현재 설정 config/joint_official_startup_v4.json, 출력 runs/joint-official-startup-v4,
현재 상태 data/state/joint_official_long.json 및 qwen_training.json.

## 확인한 문제

이전 KL 실행의 Asteroid Capitalist60회 중38회는 약120초 내내 메뉴에 있었다.
모델은 버튼 라벨 Play를 키 이름으로 출력하거나 잘못된 좌표500,550 등을 반복 클릭했다.
38회 모두 게임 metric이 없어 모든 호출의 return이 None이었고 optimizer에서 제외됐다.

시작 화면은1600×1000 원본 관측, 실제 canvas1920×1080이1600×900으로 표시된다.
Play 버튼의 화면 중심800,625를 공식 입력 도구 click으로 눌러 playing으로 전환됨을 확인했다.
이 좌표는 데이터의 교정 target이다. 런타임 agent에 자동 클릭 코드나 DOM 조회를 넣지 않았다.

## 학습 전용 시작 보상

training/startup_reward.py와 joint_online.finalize_interval에서 원래 게임 점수와 별도 성분으로 계산한다.

- 확인된 menu→menu 대기: 게임 시간1초당 -0.001.
- menu→playing 또는 유효한 terminal 전환: 에피소드 최초1회 +0.05.
  해당 관측 간 메뉴 대기 시간 비용도 차감한다. 자동 시작 게임은 이 보너스를 받지 않는다.
- 끝까지 시작하지 못하고 메뉴에서 에피소드가 끝나면 -0.1 추가.
- invalid action·호출·토큰·추론 시간 비용은 기존 설정을 유지한다.
- 이미 시작한 게임을 재시작해 시작 보너스를 반복 얻을 수 없다.
- loading/unavailable·잘못된 판독으로 게임 점수를 만들어 넣지 않는다.
  브라우저 driver 실패 에피소드는 시작 보상까지 포함해 모든 호출을 계속 격리한다.

원래 score_delta/game_reward_valid와 startup_reward/startup_events/reward_source를 따로 기록한다.
게임 점수는 그대로이며 보상이 없는 유효 메뉴 구간만 학습 가능한 보조 신호가 된다.
정규 Cavebots 개발 평가는 learn=False이므로 이 보상을 적용하지 않는다.
privileged reader와 lifecycle state는 학습 credit/provenance에만 있고 모델 관측에는 추가하지 않는다.

기존38개 실패 에피소드의 기록을 새 규칙으로 재계산해, 전에 제외됐던2171호출 모두에
음의 return이 생기는 것을 확인했다. 원래 게임 metric은 여전히 missing이다.
data/startup_correction/v1/reward-audit.json은 보상 재계산 감사이며,
오래된 행동을 현재 정책의 on-policy rollout처럼 사용해 optimizer를 갱신한 기록은 아니다.

## 실패 교정 데이터

생성기 training/startup_data.py, 데이터 data/startup_correction/v1.

- 총158개 고유 main 입력/정답: Asteroid156, OffLine1, Blarglike1.
- 실제 실패38회에서152개 입력을 뽑아 올바른 click800,625로 교정했다.
- 새로운 시작 사례와 Space 키 anchor를 포함해 다른 게임에도 무조건 클릭하도록 학습하지 않는다.
- teacher 동작을20개 새 브라우저 환경에서 실제 실행했다.
  Asteroid12개, OffLine4개, Blarglike4개 모두 menu→playing 확인.
- 과거 교정 label은 동일 pinned 메뉴 geometry에 대한 동작 검증이다.
  과거 에피소드 내부 상태를 그대로 복원해152회 모두 재실행했다는 의미는 아니다.
- GPU 데이터 로더에서152개 과거 입력의 token IDs/attention/pixel tensor 등을 원래 저장된 rollout과
  정확히 비교했다. 데이터에 숨은 score/reader/teacher DOM 정보를 모델 입력으로 넣지 않는다.
- 공식 학습3게임의 train-*에서만 만든다. Cavebots와 evaluation-*는 교정 데이터에 쓰지 않는다.
- manifest/files SHA와 이미지 내용 주소를 검사한다. 입력은 원래 graph/main JSON 프롬프트를 유지한다.

## 교정 지도학습과 RL

training/startup_curriculum.py는 같은 Qwen 공유 언어 LoRA/optimizer로 응답 토큰 CE를 학습한다.
정답 클릭·키 입력을 게임 보상으로 위장하지 않는다. supervised objective는 game return을 받지 않고
역할별 RL EMA baseline을 갱신하지 않는다. current/ref71 전체 vocabulary KL을 함께 계산한다.

초기 최대24 CE 업데이트,8회마다 Asteroid의 별도40001~40008 seed에서 실제 모델만으로 시작을 평가한다.
8/8 성공이면 초기 단계를 마친다. KL 상한으로 거부되면 threshold를 완화하지 않고 RL로 넘어간다.
각 배치에는 Asteroid 교정4개, OffLine/Blarglike anchor1개, 기존 gameplay/coach 등의 KL 보존 입력1개를 둔다.
CE LR2e-6이며, 기존과 동일하게 beta0.02/target0.02 nats/token의 전체·역할별 평균 제한과
모델/Adam/RNG 복구·LR backoff를 적용한다. 체크포인트마다 승인 여부를 남긴다.

이후 새 시작 보상으로 실제 게임 RL을 이어가고,30 RL episode마다 교정2배치를 다시 학습한다.
전체 교정 승인 상한64회, 사용한 row IDs와 SFT 카운터를 별도 기록한다.
RL updates_completed와 sft_updates_completed는 다른 카운터다.
모델 정책 버전에는 두 종류의 승인된 가중치 갱신이 모두 반영된다.

시작 검증은20초/최대8결정/temperature0.6의 실제 시간 환경이며 teacher 동작 없이 모델이 직접 행동한다.
같은8개 development seed를 전후 비교한다. 이는 학습 게임 내 seed 개발검증이며 숨은 대회 test나
미지 게임 일반화의 증명이 아니다. 정규 Cavebots 평가는 기존30회 주기를 유지한다.

## 상태 연속성과 안전 검사

이전 KL 실행 중 마지막 Blarglike rollout은 확률 재계산 불일치 검사에 걸려 승인되지 않았다.
마지막 정상 정책218/optimizer/EMA/RNG/다음RL episode185가 저장돼 있고 여기서 새 세그먼트로 복구한다.
이전 failed 상태와 원시 trace는 그대로 보존했다. 실패를 정상 완료로 고쳐 쓰지 않았다.

불일치 기준 mean0.15/max1.0을 완화하지 않는다.
PolicyParityError가 나면 부분 gradient를 제거하고 해당 rollout 전체를 격리한다.
모델·정책 버전·EMA가 바뀌지 않았는지 확인하며, 이 오류가 반복되면 기존 무업데이트9회 guard로 멈춘다.
다른 예외나 비유한 값은 계속 failed로 처리한다.

Reference는 여전히 정책71 고정이다. 기존 parent/BEST정책164와 자료는 보존한다.
최초 시작2026-12-11 18:35:25 KST / 마감2026-12-14 18:35:25 KST를 유지한다.
실행 GPU1 A6000, GPU0 기존 프로세스는 유지한다. 새 Torch/CUDA 설치나 원본 데이터 재다운로드는 없다.

~~~bash
# 처음 전환
.tools/qwen-env/bin/python scripts/run_joint_long.py \
  --continue-from-run runs/joint-official-long-kl-v2

# 현재 v3가 정지된 뒤 동일 설정과 소스로 재개
.tools/qwen-env/bin/python scripts/run_joint_long.py --resume-run
~~~

소스는 새 manifest로 고정하며, 이전 소스는 .tools/pre-startup-source에 보존했다.
migration.json에 원래 시간·정책218 SHA·커서185·부모 failed 상태를 남긴다.

## 검증

단위/회귀93개 통과, Ruff 및 diff whitespace 검사 통과.
menu failure 음의 return, 1회 성공 보너스, 자동 시작/reader 누락 배제, 브라우저 fault 격리,
평가 보상 미적용, CE와 RL return 구분, EMA 보존, KL rollback, 실패 checkpoint 복구를 검사했다.

실제 Qwen GPU probe는 정책218→219의 교정 CE5개 + coach KL 보존 입력1개로
실제 가중치 변경을 확인했다. 사후 KL 전체0.0005072/역할최대0.0012772로0.02 이하,
reference71 및 RL baseline 불변을 확인했다. 시험 정책219는 본 실행에 섞지 않았다.
같은 probe에서 실제 브라우저의 의도적인 시작 실패에는 음의 return,
실제 클릭 성공에는 양의 return이 생기고 원래 점수는 양쪽0으로 유지됨을 확인했다.
증거 .tools/startup-gpu-probe/verification.json.


## 현재 실행 v4와 실제 결과

초기 v3는 정책218에서 교정 CE15회를 승인해 정책233까지 저장했다.
교정 전8시드 시작0/8,8회 교정 후에도0/8이었다.
정책233에서 추가 교정을 시도할 때 새 배치의 평균 KL이 상한을 넘어
1e-5→5e-6→2.5e-6→1.25e-6의 제안을 모두 거부하고 모델·optimizer를 복구했다.
KL 상한을 완화하지 않았다.

현재 설정 config/joint_official_startup_v4.json / 출력 runs/joint-official-startup-v4.
원래 정책233·SFT카운터15·다음RL episode185와 원래 마감을 보존해 이어갔다.
현재 교정 recipe는 CE LR1e-5/초기 최대48회, 전체 승인상한64회이며, 실제 승인 LR과
추가 거부 여부는 supervised-updates.jsonl에 남는다. RL LR과 KL 설정은 이전 그대로다.
추가 제안이 거부돼 초기 단계는15개 승인 상태로 종료하고 새 시작 보상 RL로 넘어갔다.

동일8개 seed/20초/최대8결정/temperature0.6의 모델 단독 검증:
정책218은0/8, 정책233은2/8 시작 성공. 성공한40002/40006의 메뉴 체류는 각각약2초였다.
첫 입력은 각각click800,600 / click720,590로 실제 버튼 내부를 눌렀다.
아직6/8이 시작에 실패해 시작 버튼 문제가 완전히 해결됐다고 주장하지 않는다.
이전v3의원시전평가와v4의후평가를보존했다. 새SFT는과거지표를지워좋아보이게만들지않았다.

실제 재개한 Blarglike8186에서도 menu 대기구간의게임metric은missing인채로
startup waiting reward가음수, 최초playing전환startup reward가양수로기록됐다.
이후정규게임metric이유효해지면기존game reward로계속학습한다.
data/startup_correction/v1/reward-audit.json 및 실제train-00185-*/transitions.jsonl을참고한다.


재개 후 첫 새보상 RL 업데이트까지 저장·검증했다:
Blarglike8186/episode185의72개 호출/1222토큰이 모두 유효return을 받아
정책233→234 실제가중치변경, grad norm0.005671050,
사후 평균/역할최대KL0.000179082<0.02,reference71불변.
trainable SHA 22949747083ada83bc394cc1701c38b2bd47d9e1c1b41063d5512761bf5077d6.
현재 다음episode186 OffLine8187을플레이중이며 계속학습한다.
