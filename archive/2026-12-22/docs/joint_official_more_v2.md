# 수정 프롬프트 적용 후 추가 공동 RL v2

사용자 요청 "더 학습 해봐"에 따라 2026-12-11T07:44:15+09:00 추가 실행을 시작했다.

## 실행 조건

- 부모: runs/joint-official-main-v1/final, 정책26.
- 재개 초기 trainable SHA: ed98552a1db202de8d0356b539fb65c71b30070d335cc5957c2d401a9ea01ce9.
- 부모 adapter 파일 SHA6a4a7fee... 및 검증된 프롬프트 소스 SHA 일치 확인.
- 프롬프트: role-scoped-json-v3. 이전 공통 return 예시 프롬프트로 되돌리지 않는다.
- 공유 Qwen3.5-4B NF4/언어 LoRA rank8, on-policy REINFORCE/역할별 EMA.
- LR1e-6, temperature0.6, max_pixels65536, 응답96토큰.
- 학습 게임 OffLine/Asteroid Capitalist/Blarglike 각20회, 총60회, 각최대120게임초/128결정.
- 새 train seeds7101~7160. 이전6101~6130 및 평가5101/5102와 겹치지 않는다.
- Cavebots5101/5102를 학습 전후 각각 평가한다. 양쪽 모두 같은 수정 프롬프트다.
- diagnostic_delegate_first=false. 위임은 강제하지 않으며 실제 호출된 서브 출력만 학습에 참여한다.
- GPU1 RTX A6000 한 장. 기존 준비된 ML 환경/기본 모델 사용, Torch/CUDA 재설치나 데이터 재다운로드 없음.
- 설정 config/joint_official_main_v2.json. 이전 부모/모델/원본 궤적은 보존한다.

## 현재 상태

공유 훈련 lock을 보유한 supervisor 273101, child 273104로 실행 중이다.
사용자 채팅이 끝나도 독립 프로세스로 계속 실행된다.
상태 data/state/joint_official_main.json / data/state/qwen_training.json,
출력 runs/joint-official-main-v2,
로그 data/state/joint_official_main_v2.log,
감독기 로그 data/state/joint_official_main_v2_supervisor.log.
초기 모델/optimizer/EMA 복구 후 기준 평가2회를 먼저 실행하고 학습60회, 후평가2회를 이어간다.
시작 확인 시점에는 초기 Cavebots 기준 평가 중이며, 실제 업데이트 수는 상태/learning.jsonl로 확인한다.

latest/는 최근 완료 업데이트, final/은 전체 실행과 후평가 완료 뒤 생성된다.
이번 감독기는 완료 시 summary 기준으로 평가/학습 카운트를 다시 계산해 이전 stale active_episode 문제를 방지한다.
보상 판독 불가 에피소드는 업데이트를 건너뛰므로 60에피소드가 60 optimizer step을 보장하지 않는다.
정책경사 loss는 이전 SFT의 cross entropy와 직접 비교하지 않는다.

## 비교 주의

기존 프롬프트 v1→v3의 +44.7%는 같은 가중치의 프롬프트 효과였다.
이번에는 프롬프트를 고정하고 추가 학습 전후를 비교해야 학습 효과를 판단할 수 있다.
두 공개 개발 seed의 작은 비교이므로 숨은 대회 테스트 일반화나 통계적 유의성을 주장하지 않는다.


## 첫 실제 업데이트 확인

OffLine seed7101은87결정/최고원점수63으로완료됐다.
시작화면미측정1호출을뺀main86호출/1377응답토큰으로정책26→27을실제로갱신했다.
gradient norm0.00701804, 가중치변경전후SHA차이와latest adapter/learner.pt저장을확인했다.
첫에피소드는main만행동했고서브출력은없었다. 이번업데이트를coach출력학습이라고부르지않는다.
가중치파일SHA799a99ac69665a3e56b403c7de57b1a3271a075c383f12e889c169dd9895e10a.
확인시점에는다음Asteroid seed7102를정책27로플레이중이었다.
초기Cavebots평가기준은5101 raw62/0.10333333, 5102 raw87/0.145다.
이전프롬프트A/B의82/84와시점/실행조건이다르므로이번학습효과로섞어계산하지않는다.
증거 startup-verification.json, 최신진행은state/progress/learning.jsonl을다시읽는다.



## 완료 확인 — 2026-12-11

추가60에피소드/개발평가4회는11:18 KST에exit0으로종료됐다. 약3시간36분소요.
실제optimizer업데이트45회, 보상측정구간이없던15회제외, 정책26→71.
학습참여호출은main3408/coach13/perceive3/critic1이며각호출gradient norm>0을확인했다.
최종adapter16,232,448원소모두finite, 마지막업데이트와final/policy.json의가중치SHA일치확인.

Cavebots동일수정프롬프트/120초/두seed비교:
5101:62→82, 5102:87→86. 원점수평균74.5→84,
정규화평균0.12416667→0.14, 상대+12.7517%.
한seed는하락했고2개공개개발seed라통계적일반화나숨은대회성능증거는아니다.
이는프롬프트A/B의+44.7%와별개의추가학습전후비교이며섞지않는다.

Asteroid학습20회는모두0점으로미해결이고Blarglike도대부분1점이다.
4625결정중protocol fallback74(약1.6%), main return0.
주된잔여문제는Play/play를키보드키로보내는54건이며브라우저driver_error는없었다.
summary의invalid_decisions130에는종료시행동거절등이포함돼모두LLM형식오류라고하지않는다.

최종 runs/joint-official-main-v2/final,
파일SHA6fa39e40acd83361bd4b2657ff0b2be5e146063ddc5f62116487cb82c0e9dd42.
검증증거completion-verification.json. 새학습은자동시작하지않았다.
