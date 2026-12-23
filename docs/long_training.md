# Kaggle 11시간 지도학습 + PPO

**최종 상태:** [버전4 결과](kaggle_longtrain_v4_results.md)를 확인했다. SFT454step·정책712와 PPO 첫 cycle27step·정책713은 저장됐으나, 약4시간31분 후 다음 cycle의 확률 일치 검사 오류로 종료됐다. 아래는 계획과 시작 시점 기록이며 현재 실행 중 상태가 아니다. PPO 후 전체 평가는 없다.

2026-12-22 [GGA V1 버전4](https://www.kaggle.com/code/dannyahn/gga-v1)에 장기 학습을 업로드했다. Qwen3-VL-4B-Thinking·RTX Pro 6000·비공개·Internet OFF를 유지한다. 모델은 실제 정책258 adapter에서 초기화하고 optimizer는 새 학습용으로 만든다. 이전 문서의 정책71은 이 모델의 가중치가 아니므로 유지했다고 주장하지 않는다.

2026-12-22 15:19 UTC 실행 로그에서 **실제 SFT 5/454 optimizer step**, 최근 teacher CE loss **0.8268**을 확인했다. 현재는 SFT 단계이며 PPO는 아직 시작하지 않았다. 전체15게임의 정답5,413개가 실제 입력으로 인코딩됐고 누락 게임은 없다. 이 시점 기록은 `.tools/kaggle-gga-v1/v4-start-verification.json`, 원본 로그는 `remote-v4-stream.log`에 보존한다. 이후의 실행 상태를 이 시작 기록으로 대신하지 않는다.

실제4B NF4 GPU 사전 검사도 통과했다. 두 실제 생성 응답에서 behavior/old-policy log-probability 오차 평균0.00247·최대0.06663, 초기 reference KL0, 유한 gradient norm 약0.491을 확인했다. 사전 검사 전후 가중치 SHA는 같으며 optimizer 갱신은 없었다. SFT step은 이 검사 이후 별도로 실행됐다.

## 실행 예산과 단계

요청한 총 실행 예산은 약11시간이다. 준비 시간까지 포함한 절대 종료 시각을 설정하고, 마지막 약45분은 평가에,5분은 결과 묶음 저장에 남긴다. 실제 종료는 SFT·게임·업데이트 경계에서 결정한다. Kaggle 플랫폼 제한이나 강제 종료 시 마지막 순간의 저장 성공을 가정하지 않는다.

1. 입력·게임·의존성을 검증한다. 실제 GPU에서 생성 확률과 old-policy 재계산의 일치, KL·gradient의 유한성을 검사한다. 이 사전 검사는 optimizer를 갱신하지 않는다.
2. 검증된5,413개 정답을1epoch SFT한다. 모든 원본 정답을 방문한다. 작은 게임의 복습은384개 수준으로 제한하며, 시작 정답만 있는 두 게임은64개로 제한한다. 약7,252번의 정답 방문, batch16 기준454개 optimizer step을 계획한다. 실제 수는 `sft-data.json`·`sft-progress.json`에 기록한다.
3. SFT 모델로16게임×2시드를 평가해 PPO의 기준을 만든다. 이 평가는 SFT 전후 효과 비교가 아니다.
4.15개 학습 게임에서 각각4후보를 직접 플레이하고, 한 cycle의60판을 모두 수집한 뒤 공용 LoRA를 PPO로 업데이트한다. 최대12cycle이지만 시간 예산이 먼저 끝나면 저장·일시정지한다.
5.2cycle마다 전체 평가를 수행하고, 예산 종료 시에도 시간이 허용하는 범위에서16게임 평가를 수행한다. 미완료 평가는 완료로 표시하지 않는다.

## 지도 자료

입력은 [비공개 학습 Dataset](https://www.kaggle.com/datasets/dannyahn/gga-longtrain-data-v1)이다.5,415개 중 장면에서 사용할 수 없는 Pong tracking 정답2개를 기록하고 제외했다. 기존1,058개 자료에 새 학습 시드의 검증된 시연을 합치고 정확히 같은 prompt/target만 중복 제거했다. 평가 trace나 평가 시드를 학습에 사용하지 않는다.

-26개의 새 시연은 명시된 native 목표를 달성한 경우만 보존했다. Tower는6개 설치·2wave·목숨20, Mines는 두 seed 모두71칸·승리, Memory는8쌍 완성 등의 결과를 검증했다. Pong의 목표는2득점 우세이며 전체 경기 승리를 뜻하지 않는다. Invaders는 살아 있는 상태에서200점 이상인 부분 시연으로, 첫 wave 완주 자료가 아니다.
- off_line·Blarglike는 새 seed8건에서 menu→playing을 확인한 **시작 동작만** 지도한다. 초기 화면과 정답이 동일해 각각1개 고유 정답으로 남았다. 이 두 게임의 일반 플레이 정답을 확보했다고 주장하지 않는다.
- 학습 게임15종은 모두 포함한다. Cavebots는 평가 전용이다. 새 시연 seed1881001·1881002, Invaders1881101·1881102, 시작 검증1881201~1881204는 평가 seed1775001·1775002와 분리했다.
- main·coach·critic·perceive·skill의 호출, 반환, 반환 뒤 실제 행동을 함께 지도한다. 하위 에이전트의 옛 `action:{tool,params}`도 실제 의미를 유지해 통일된 `op/tool/name/args` 형식으로 변환한다. memory와 구체적 행동 권고도 생성 schema에 포함한다.
- SFT와 실행에 같은 좌표 안내·응답 계약·thinking 접두부 종료를 적용한다. SFT는 온도1의 CE이며 PPO KL·old/reference 추가 forward를 매 SFT step에 적용하지 않는다.

데이터 manifest SHA256은 `3f2edcd36d344a946a237ecf6a0f53227ef23b3a2c4e6b5ac060f7503a927e50`, ZIP SHA256은 `89ed426ce44b37629283861274dc7c5ca2e8f6c33c8099dcee8cb9001de99633`이다. 원본5415개와 원래 시연은 `.tools`에 유지한다.

## PPO와 KL

공용 언어 LoRA rank8에 token PPO-Clip0.2·2epoch, learning rate1e-6을 적용한다. SFT learning rate는1e-5다. 고정 reference는 실제 정책258 adapter이며 SHA256은 `badeeb189f9cb24d8bea5037252bf5d704a905ea2af5712e7d94bef13c95a2d9`다. KL beta0.02, old-policy target KL0.02를 사용한다. target KL은 다음 업데이트의 조기 종료 기준이며 post-step hard bound가 아니다.

게임별 native 전체 성과와 기존의 실행 경계별 delta·보상 귀속을 사용한다. 점수가 없는 동률 후보를 호출 비용 차이만으로 학습하지 않는다. 각 trajectory의 업데이트 응답은 역할을 보존해 최대8개를 표집하고 포함확률로 보정한다. 실제로 선택하지 않은 도구/역할의 샘플은 만들지 않는다. 학습 seed는1885000부터 cycle별로 바뀐다.

v4는 JSON 제약 생성 때의 **같은 허용 token 집합**을 old/current/reference에 재현한다. 같은 prefix·실제 기록된 schema로 확률을 재정규화한다. 마스크 밖의 확률0 위치는 KL에서 안전하게 처리하고, support가 다르거나 실제 behavior token이 허용되지 않으면 갱신하지 않는다. 전체 vocabulary 분포나 마스크를 경험 전체에 대해 CPU/디스크에 저장하지 않는다. 캐시된 rollout 재개 시에도 원문 trace의 schema로 복원한다.

## 저장·평가·재개

SFT10step마다, epoch/SFT 종료, PPO 공동 업데이트 후에 adapter·optimizer·RNG·진행 위치·SHA를 atomic checkpoint로 저장한다. 최신3개, initial·SFT final·bootstrap, 고정 검증 seed에서 가장 높은 내부 평가값을 기록한 checkpoint를 보존한다. Cavebots는 이 모델 선택 점수에서 제외한다.

완료해 업데이트에 사용한 cycle의 `rollout.pt` 임시 tensor cache만 정리한다. 원본 transitions·화면·점수·보상 귀속 로그는 보존하고 미완료 cycle의 tensor는 유지한다. SFT 입력 tensor도 SFT가 끝나면 메모리에서 해제한다. 정리는 이 실행의 출력 경로·완전한 체크포인트만 대상으로 하며 옛 로컬 데이터나 원격 학습 파일을 건드리지 않는다.

출력은 `/kaggle/working/gga-longtrain-results`다. 정상 종료·예산 일시정지 후 `/kaggle/working/gga-longtrain-resume.zip`과 `gga-longtrain-session.json`을 만든다. 재개에는 같은 버전의 controller, 원래 모델·게임·학습 Dataset과 마지막 완전한 checkpoint가 필요하다. `RESUME_CHECKPOINT`는 optimizer/RNG까지 복원하며 code/data/환경이 다르면 정확한 재개를 거부한다. 최종 결과는 내부 실제 플레이 평가이며 공식 Kaggle 점수가 아니다.

## 로컬 검증

기존91개 회귀 테스트와 새11개 테스트가 통과했다. 실제 소형 Transformers 생성의 behavior log-probability 재계산, masked KL의 유한 gradient, 실제 PPO optimizer 갱신·고정 reference 유지, 캐시 schema 복원, checkpoint 보호·정리, held-out 제외 모델 선택과 복습 표집을 검사했다. 실제4B GPU 사전 검사와 SFT 진행은 실행 로그로 별도 확인한다.

주요 파일은 `kaggle/masked_policy.py`, `kaggle/ppo_preflight.py`, `kaggle/training_retention.py`, `scripts/prepare_kaggle_longtrain.py`다. 배포·검증 기록은 `.tools/kaggle-gga-v1/v4-longtrain-preparation.json`과 `v4-local-review.json`, 데이터 검사는 `.tools/longtrain-data-v1/contract-audit-final.json`에 있다.
