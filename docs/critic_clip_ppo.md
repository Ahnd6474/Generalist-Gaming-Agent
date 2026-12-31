# 정책1194: 호출별 critic와 PPO-Clip

사용자의 최신 지시에 따라 **clipping을 주된 제어로 사용한다**. 고정 reference KL 벌점은0, target-KL 중단은 끈다. 정책71 가중치가 필요하지 않다. 매 버퍼 수집 직전의 actor를 old policy로 고정하며, KL은 변화량 진단으로만 기록한다.

실행 노트북은 [critic_clip_ppo_policy1194.ipynb](../kaggle/critic_clip_ppo_policy1194.ipynb), 학습기는 [critic_ppo_cycle.py](../kaggle/critic_ppo_cycle.py)다. 실제 모델은 Qwen3-VL-4B-Thinking·정책1194의 language LoRA이며, RTX Pro6000·Internet OFF 설정을 유지한다. 기존 자동 제어기·실시간 입력 교정·문맥 복구와 Target motion head를 유지한다. 오보정된 static coordinate head는 비활성 상태로 보존하며 두 head는 이번 PPO에서 동결한다.

## 학습 방식

- 게임을 멈추지 않는 실제 플레이에서 main·sub-agent·도구 호출의 원본 입력, JSON schema, 토큰과 behavior log-probability를 수집한다. 실제 실행하지 않은 응답·가짜 host skip·문맥 유지보수는 actor 표본으로 만들지 않는다.
- 최종 생성 응답을 보기 전인 마지막 prompt 토큰의 decoder hidden state를 포착한다. 추가 LLM 호출 없이, detach한 feature와 공개된 역할·남은 시간·스택 깊이 등으로 선형 head와512→128 MLP를 학습한다. native 정답·미래 점수는 모델 입력에 넣지 않는다.
- native score-only probe의 시간순 장부에서 최고 성과 증가를 한 번만 지급한다. Tower는 실제 `kill_points`를 사용하며150점 웨이브 보너스를 제외한다. 실제 목숨 감소·Target miss·Maze signed potential/벽 충돌을 별도 항목으로 기록하고 부정 보상은 제한한다. 이미 흐른 실시간으로 최종 성과가 줄어들기 때문에 별도 호출/토큰/시간 비용을 중복 부과하지 않는다.
- 각 호출에는 **그 시점 이후 팀 return-to-go**를 계산한다. 이는 조회 도구의 인과적 기여도라는 주장이 아니다. 이전 물리 제어의 owner 장부는 별도로 보존한다. child return은 episode 종료로 처리하지 않는다.
- critic-free MC, 선형 critic GAE, MLP critic GAE를 동일한 새 수집 버퍼·동일 시작 actor·동일 개발 평가4종으로 짧게 비교한다. critic은 episode를 통째로 분리한 검증 MSE·explained variance를 기록한다. 작은 개발 패널의 우승은 최종 일반화 성능의 증거가 아니다. 이후 critic 검증이 나쁘면 MC로 전환한다.
- 초기 clip0.1·학습률5e-7·PPO epoch1·gradient norm0.5를 사용한다. 모든 역할이 actor를 공유한다. 실제 old/current JSON 확률을 먼저 대조하고, 이후 KL 진단은 sampled k3로 계산하여 매 표본의 old-policy 중복 forward를 줄인다. 유한성·버퍼 신선도·동결 parameter를 검사하며 중단된 업데이트는 원복한다.
-37게임을 순회하며 게임당 두 episode를 수집한다. 호출이 많은 게임이 학습을 독점하지 않도록 게임/episode 균형 가중치와 episode당 최대8개 균등 표집을 적용한다. 원본 장부와 critic 표본은 축약하지 않는다.37게임 순회를 마치기 전에 시간이 끝날 가능성은 있으며 실제 coverage를 기록한다.
- 검증된 성공 시연 CE를 소량 별도로 섞는다. native-event 확인이 없는574행은 복습 대상에서 제외한다. 강제로 넣은 분기 후보는 CE 교정 자료로만 쓰고 PPO importance sampling에 포함하지 않는다.

## 기회비용·분기 추정의 범위

기회비용은 우선 실제 시간이 흐르는 환경의 성과와 남은 시간을 조건으로 한 value가 학습한다. 별도의 시간 벌점을 더하지 않는다. `V(s)`만으로 임의 후보 행동들의 인과적 우열을 계산할 수는 없다.

5버퍼마다 최대240초의 제한된 분기 감사를 연결한다. 현재 모델 후보4개와 같은 모델 continuation을 짧게 비교하며, 이 controlled-clock 분기의 actor 표본은 실시간 PPO에서 **모두 제외**한다. 검증된 강제 교정만 CE에 최대2개 더한다. 이는 전 후보의 정확한 counterfactual advantage나 COMA를 구현했다는 뜻이 아니다. 분기 재생 불일치·수집 한계는 보고서에 남긴다.

## 평가·저장·시간

남은 GPU 할당량은 업로드 전 API 기준5시간14분41초였다. 이번 실행의 최대 예산은4시간45분이며, 마지막75분을 저장·38게임 평가에 남긴다. 세션 시작·모델 초기화도 예산에 포함한다. 실제 optimizer 시작은 별도로 로그에서 확인한다.

Target·Memory·Tower·Asteroid의 개발 패널로 주기 점검하고, 여러 게임의 큰 퇴행은 KL과 관계없이 중단한다. 각 버퍼에 actor·optimizer·RNG·critic·progress를 원자적으로 저장한다. 마지막 학습 상태와 개발 패널 기준 최선 상태를 구분해서 보존하며 최종 비교에는 선택된 체크포인트를 사용한다.

전체38게임 비교는 기존 정책1194의 동일 game/seed/sampling seed·시간 설정을 재사용한다. 기존 controls는 문맥 복구 전이므로 이 비교에는 하네스 변경과 실시간 변동도 포함된다. 새 sealed seed는 사후에만 평가하므로 대응 전후 비교라고 부르지 않는다. 이 점수는 공식 Kaggle 제출 점수가 아니다.

로컬 검증은 실제1194 adapter504텐서의 digest·두 head 복원·37종 순회·독립 worker startup·25개 단위 검사를 포함한다. 로컬 CPU 검증만으로 GPU 학습 성공을 주장하지 않는다.

## 실행·확인

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.prepare_critic_ppo
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.preflight_critic_ppo --revision2
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.run_critic_ppo --revision2
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.watch_critic_ppo --revision2 --once
```

실행 노트북: https://www.kaggle.com/code/flowkite/gga-critic-clip-ppo-policy1194

실행 버전2는2026-12-28 05:50 UTC 접수했다. 버전1은 legacy smoke의 양수 KL 검사 잔존을 발견해 GPU 배정 전 취소했고, 전용 startup으로 고쳤다.

실행 receipt·해시·시각별 상태·최종 모델은 프로젝트의 `.tools/critic-ppo-v2/`에 보존한다. 입력·버전1 기록은 `.tools/critic-ppo-v1/`에 그대로 둔다. 제출된 source를 이후 로컬 수정으로 바꾸지 않는다. 재개는 완전한 체크포인트를 입력으로 연결한 뒤 노트북의 `RESUME_CHECKPOINT`로 지정한다. 동일 버전의 수집 버퍼를 다른 actor에 재사용하지 않는다.


## hyeonsoo15 후속 실행 준비

**버전2 중단과 원본 검증:** 본 PPO22단계가 로그에 남았으나 optional 분기 감사의 `cost_cap` 누락으로 종료됐다. 마지막 PPO loss는−0.85994였다. 안전하게 저장된 정책1201에는 본 PPO16단계·선택 파일럿4단계·복습 CE3단계가 들어 있으며 마지막6개 PPO update는 저장 전에 유실됐다. 정책1201과 파일럿 최선1195의 모든 체크포인트 파일을 SHA로 회수·검증했다. 설정 계약에 `cost_cap=0`을 명시하고 선택적 감사 전에 actor를 저장하도록 바꿨으며, 관련 회귀 검사 포함26개 검사를 통과했다.

정책1201의 actor·optimizer·RNG·critic을 이어가는 버전3은2026-12-28 09:35:30 UTC 접수했다. 원래1194와 최선1195도 별도 보존한다. 새 세션 최대3시간30분 중75분을 최종 평가에 남기며, 원래 실행의 GPU 사용과 합쳐 기존4시간45분 예산 안에 둔다. 재개 직후 Target·Memory·Tower·Asteroid를 먼저 평가하고 MC를 이어간다. 새 on-policy 표본을 수집하며 저장되지 않은6단계를 복원했다고 주장하지 않는다. 재개 패키지·startup·26개 검사·로그는 `.tools/critic-ppo-hyeonsoo15-v3/`에 있고 기존 실패 trace는 그대로 보존한다.

원본 `sentinel-3` trace(정책1199·seed4405001)를 회수했다. Target1366·Asteroid50은 원래1194와 같아서 이 패널에서의 개선은 확인되지 않았다. Tower는 최대5개 실제 타워·native `kill_points`60·원점수110을 기록했다. 첫 배치는87.2초, 첫 처치 증가는100.0초였고106.4초에 처치 점수60·wave1 prep을 확인했다.110점 중50은 웨이브 완료 보너스다. 기존150점/처치0과 구분되는 실제 처치 성과지만 배치가 늦고 한 시드 결과다. 증거는 `.tools/critic-ppo-hyeonsoo15-v2/tower-native-audit.json`과 회수한 episode·transitions다. 정책1201은 평가 전에 중단돼 성능을 아직 확인하지 못했다.

**MC 본 학습 확정:** 사용자가 MC 기반 PPO 계속 진행을 선택했다.08:33 UTC 로그에서 `selected_advantage=mc`, 본 학습 첫 버퍼의 실제 PPO6단계와 복습 CE1단계, 정책1197을 확인했다. 선택한 파일럿4단계를 포함한 actor 누적은10단계이며, 비교 후 버린 선형/MLP8단계는 이 수에 포함하지 않는다. 당시 본 학습 최신 PPO loss는−0.15513이었다. 실행 중 루프는 `selected_advantage`를 유지하며 MC를 critic 방식으로 자동 변경하지 않으므로, 중단·재시작 없이 그대로 진행한다. 이 기록은 중간 상태이며 성능 개선의 최종 판정은 아니다.

**최신 수정:** 새 계정 패키징의 `competition_sources=[]`가 이전에 해결했던 GPU 배정 문제를 재발시켰다. 과거 flowkite도 같은 구성에서 T4가 배정됐고 대회 입력 연결 뒤 RTX Pro6000을 받았다.2026-12-28 07:51:59 UTC에 대회 입력만 `['generalist-gaming-agent']`로 복구한 hyeonsoo15 버전2를 접수했다. 노트북·actor·자료·시간·Internet OFF 설정은 동일하며, 서버 저장 설정과 로그의 `ALLOCATED_GPU NVIDIA RTX PRO 6000 Blackwell Server Edition`까지 확인했다. 최신 receipt·설정 차이·로그는 `.tools/critic-ppo-hyeonsoo15-v2/`다. 아래 버전1의 실패 기록은 보존한다. 준비·접수 코드에 대회 연결·Internet OFF 검사를 추가해 같은 누락을 차단한다.

사용자가 제공한 새 계정 인증은 Windows DPAPI로 암호화하여 Git에서 제외한 `.tools/kaggle-hyeonsoo15-identity/`에만 저장했다. 인증 검사에서 본인 username과 GPU 미사용30시간을 확인했다. 토큰은 노트북·데이터셋에 포함하지 않는다.

기존 flowkite 버전2는 모델 로딩·학습 전 평가4판을 마쳤지만 첫 학습 rollout의 옛 `StartupReward` 생성자가0 계수를 거부해 실패했다. actor update는0이다. 기존 체크포인트·trace·평가 결과는 보존한다. `critic_gameplay.native_only_startup`은 명시적인 zero-reward 구현을 런타임에 연결하고 예외에도 원래 binding을 복원하며, pinned runtime 파일은 수정하지 않는다. 회귀 검사는 실제 legacy 생성자의 거부와 새 구현의0 보상·binding 복원을 재현한다.

후속 실행은 같은1194와 기존 개발 평가4판을 재사용하고 학습 표본은 새로 수집한다. 평가 seed·모델 digest·GPU 조건을 보존하며 기존4판을 새로 실행한 것으로 세지 않는다. 예산은4시간45분으로 유지한다. 같은 local ZIP을 원본 SHA·라이선스와 함께 새 계정의 비공개 Dataset으로 연결한다. 대회 제출이나 추가 참가 등록은 하지 않는다.

준비·업로드·접수·로그와 모델 검증 결과는 `.tools/critic-ppo-hyeonsoo15-v1/`에서 확인한다. 새 실행은2026-12-28 06:40:58 UTC에 hyeonsoo15 버전1로 접수했다. [실행 노트북](https://www.kaggle.com/code/hyeonsoo15/gga-critic-clip-ppo-policy1194). 접수 직후에는 QUEUED였으나07:47 UTC 확인에서 ERROR로 종료됐다. RTX Pro6000을 요청했고 서버에 저장된 `machine_shape`도 `NvidiaRtxPro6000`인데 실제 `torch.cuda.get_device_name(0)`는 `Tesla T4`였다. 약18초의 장치 검사에서 중단되어 모델 로딩·수집·PPO는0이며 loss도 없다. 수정한 시작 보상 경로는 이번 GPU 실행에서 도달하지 못했다. 계정 GPU 사용량은25.698초로 확인됐다. 근거는 `hardware-audit.json`과 원본 로그이며, 플랫폼이 다른 GPU를 배정한 이유는 아직 확정하지 못했다. 다른 장치로 변경하거나 재실행하지 않았다.

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.preflight_critic_ppo --root .tools/critic-ppo-hyeonsoo15-v1
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.upload_critic_profile_assets
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.run_critic_ppo --root .tools/critic-ppo-hyeonsoo15-v1
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.watch_critic_ppo --root .tools/critic-ppo-hyeonsoo15-v1 --once
```
