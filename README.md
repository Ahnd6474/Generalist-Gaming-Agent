# Generalist-Gaming-Agent

현재 컴퓨터의 로컬 작업 경로는 **`C:\Users\HOME\Documents\GitHub\Generalist-Gaming-Agent`**입니다. 2026-12-16 서버의 최신 코드·설정·문서를 이 경로로 동기화했습니다. 과거 문서에 남은 D: 경로는 다른 컴퓨터에서 작성한 이력입니다.

장기 학습은 `dshs-7e5eb360`의 `/home/kasm-user/Generalist-Gaming-Agent/runs/tool-grpo-long-v1`에서 계속 실행합니다. 최신 상태는 서버의 `owner-state.json`, `run-state.json`, `latest.json`을 확인합니다.

## 도구 선택 GRPO 단기 실험 완료 (2026-12-15)

정책1176에서 같은게임·시드의4후보를비교하는 GRPO를 GPU2장으로 실행해 정책1179를 저장했습니다.
실제 token확률·입력·호출비용·실행경계보상원장을 연결했고, reference71/좌표1080을 고정했습니다.
후보20개 중3그룹에서18 Adam step을 적용했습니다. 실제학습은12플레이/217응답/출력4,906token으로연결검증용파일럿규모입니다. Pong동률그룹은건너뛰고 Breakout확률불일치그룹은격리했습니다.

새시드8게임 전후32판의 정규화macro는 **0.183503→0.199030, 약8.5% 상승**했습니다.
Memory2/2→5/4쌍, Asteroid60/540→720/830은개선했지만 Breakout100/362→0/0·Target평균하락·Tower한판미시작이남았습니다.
추가새시드서브진단8판에서는전후모두4/4서브성공이라, 특정평가/샘플링조건에서의불안정성을확인했습니다.
주평가와사후진단을분리했고 기본정책으로승격하지않았습니다.

최대old-policy KL .004872(<target.02), reference71 beta.02/clip.2 유지.
117회귀/Ruff·실제확률/모델/optimizer/두rank RNG/소스/기존파일보존검증통과, 모든작업종료입니다.
[방법·후보별대조·전게임점수·서브퇴행·재현CLI](docs/tool_grpo_pilot.md).
서버체크포인트 runs/tool-grpo-v2/final, D:미연결로서버만반영/commit·push없음.

## 객체 선택 교정·Pong 추적 SFT 비교 완료 (2026-12-15)

객체 ID/순서 교정, 카드 선택 가능 상태, 중복 조회 제어와 공개 픽셀 패들 추적을 추가하고 정책1272를 저장했습니다.
실제8게임×2새시드×3조건48판 비교에서 **전체 정규화 평균은0.165823→0.149282→0.112984로 하락**했습니다.
조건은1176기존/1176수정실행기/1272추가SFT입니다. 기본 정책으로 승격하지 않았습니다.

Pong120초 득실점은 기존0–3/0–2에서 최종1–0/2–0, Breakout은70/80에서120/182로 개선했습니다.
반면 Memory는3/3→1/0쌍, Target은1199/1684→942/589로 하락했습니다.
객체 목표 검증4/24→11/24, 반환 후 재조회1/6→0/6이나 첫 항목 오선택3/24는 남았습니다.
실게임 vision144→38회로 줄면서 wait_change12→85회가 늘어 대기 선택 편향이 남았습니다.

105회귀/Ruff·모델/optimizer/데이터/소스/좌표1080/reference71 보존 검사 통과.
모든 작업 종료/PPO중단 유지, D:미연결로 서버에만 반영했고 commit/push는 하지 않았습니다.
[설계·교정 자료·전게임 점수·실패 분석·복원 방법](docs/object_tracking_sft.md).

## 도구 사용 SFT·실제 게임 비교 완료 (2026-12-15)

main/skill의호출선택·반환후응답·오류복구·도구없는직접행동을지도해정책1176을저장했습니다.
기존1080의좌표용LoRA/head는고정했습니다. 검증30개CE .661174→.057600,
tool이름라벨일치3/17→11/17, 반환값변형single-response검사값사용0/9→9/9입니다.
단객체ID는반환목록을읽지만첫항목을고르는편향이남아교사대상선택은0/3이었습니다.

| 새시드8게임의정규화macro | 1080+도구 | SFT1176 | 같은1176+형식정규화 |
|---|---:|---:|---:|
| 전체8종 |0.121773|0.176125|0.183332|
| 수집6종 |0.153250|0.207125|0.216583|
| 공식2종 |0.027344|0.083125|0.083576|

원SFT비교32판과별도형식정규화진단16판을완료했습니다.
형식어댑터는요청한Game입력명·인자를보존하고namespace만교정하며원모델로그를유지합니다.
Pong/Maze/Tower는아직0점이고Cave는시작회복을확인한정도입니다.
정규화진단은같은시드재사용이며독립sealedtest가아닙니다.
[데이터·학습·전게임점수·반환값검사·한계](docs/tool_use_sft.md).
69회귀/Ruff/저장본finite·optimizer·모델/좌표/reference보존검증통과.
모든실험종료/PPO중단유지, 기본정책자동승격없음.

## 이전 실험: 선택형 도구 구현·실제 비교 (2026-12-15)

객체조회·객체ID행동 외에 행동효과확인, 짧은입력프로그램, 변화대기, main/skill 공유메모를 추가했습니다.
모델이호출·복귀를선택하는방식이며 고정게임별라우터가 아닙니다.
정책1080 가중치를 고정해8게임×2시드×2조건32판을평가했습니다.
정규화평균은 **0.227406→0.161730으로 하락**했습니다.
Asteroid는개선됐지만 Breakout/Target은하락했고 새도구를기본실행기로승격하지않았습니다.

자율호출 vision25/effect3/object_action1/input_program1, wait_change/notes0.
Asteroid의800ms키입력은실제로실행됐으나 조회결과활용·호출지연이남았습니다.
55회귀·Ruff·별도native도구연동검사를통과했습니다.
[도구설계·전수결과·범위·한계](docs/public_tools_experiment.md), runs/public-tools-v1/comparison.json 참고.
옵트인연구용진입점 submission/tool_entrypoint.py, 모든실험종료/PPO중단유지입니다.

## 완료: 실행기 교정·복습 SFT v2 (2026-12-15)

좌표 head의 큰·불확실한 보정을 거부하고, 다음 정상 관측의 공개 픽셀로 Target 추적·카드 반복 회피를 적용했습니다.
수정한 공식 복습 표집으로 정책1080 SFT를 완료하고, 같은959+수정실행기32판과 새1080+동일실행기32판을 실제 게임에서 비교했습니다.

| 정규화 macro 평균 | 959 원실행기 | 959 수정실행기 | 새1080 수정실행기 |
|---|---:|---:|---:|
| 수집12게임 |0.085166|0.120239|0.141746|
| 공식4게임 |0.015184|0.035232|0.031517|

동일959에서 Memory 같은카드 연속클릭은21→1회, Target 좌표 기준 이미지 나이는 약2.7초→50~75ms로 줄었습니다.
빠른픽셀경로는16~25ms지만 Qwen 전체 호출은 여전히약2초입니다.
추가SFT의 수집게임 평균은 올랐으나 공식게임과 일부게임은 하락해1080을 기본정책으로 승격하지 않았습니다.
각게임2개 재사용시드의 기술적비교입니다. [전게임 결과·수정·학습·한계](docs/runtime_sft_v2.md)와
runs/runtime-sft-v2/comparison.json 참고. 44회귀검사·Ruff통과, 모든실험종료, PPO는계속중단상태입니다.

## 이전 실험: 성공 시연 SFT·실제 평가 (2026-12-15)

PPO838을 저장·중단하고 새12게임 성공 시연36판으로 main·sub-agent CE120회와 좌표head600회를 학습해 정책959를 저장했습니다. 전후32판씩과 head 제외6판을 실제 게임에서 평가했습니다. **전반적인 점수는 개선되지 않았습니다.** 새12게임의 정규화 평균0.09746→0.08517, 공식4게임0.07744→0.01518입니다. 새 게임의10초 내 시작 관측은15/24→20/24로 늘었지만, 좌표head 회귀·카드 반복·추론 지연이 남았습니다.

[데이터·실제 결과·실패 분석·복습 표집 수정](docs/success_demonstration_sft.md)에 기록했습니다. 959는 실험 후보로 보존하고 기본 정책으로 승격하지 않았습니다. PPO는 계속 중단 상태입니다. [이전 12게임 PPO 준비 기록](docs/general_training_ready.md)도 보존합니다.

Kaggle Generalist Gaming Agent 대회를 위한 게임 에이전트와 학습 기반 코드입니다.
LLM/VLM 행동 인터페이스, 공개 게임 4개의 로컬 점수 판독기, 외부 웹 게임 등록,
화면·행동·보상 수집 및 월드 모델용 시퀀스 로더를 제공합니다.
저장 데이터로 학습하는 offline 학습기와 경험을 모으며 갱신하는 online 학습기도 포함합니다.

## main 반환 후 행동·좌표 head SFT 결과

[행동 정답 데이터·좌표 head·MSE SFT와 실제 게임 평가](docs/main_point_sft.md)를 완료했습니다.
학습513/검증158개, 행동CE96step 및 좌표head800step에서 검증MSE best100step을 선택했습니다.
실제 게임30판과 별도 무행동4판을 확인했고, **행동SFT의 실제 점수 향상을 확인했습니다.**

| 실제 게임 원점수평균 | 부모730 | 행동SFT만 | SFT+좌표head |
|---|---:|---:|---:|
| Off Line |46|46.5|64|
| Asteroid |5|855|825|
| Blarglike |1|1|1|
| Cavebots |24.75|46.75|110.25|

앞의3게임은 각60초·2시드, Cavebots는120초·4시드입니다.
Cavebots 10초내시작은1/4→1/4→4/4, 같은시드 무행동대조는94였습니다.
좌표head가모든게임에서추가우위를주지는않았고 Blarglike의진행은개선되지않았습니다.
검증main정답일치11/32→31/32, 좌표MSE .0269→.00403,
41회귀·저장본weights/optimizer/reference71·실제head적용검증을통과했습니다.
체크포인트는 runs/main-point-sft-v1/train/final(827), 상태는완료입니다.
현재head는기존token-only PPO에바로연결할수없으며 좌표확률/ratio연결이필요합니다.

## 보상·좌표·반복 교정 A/B 결과

**짧은 A/B 학습과 실제 게임 평가를 완료했지만, 교정 B의 일관된 성능 향상은 확인하지 못했습니다.**
[설정·실제 점수·실패 사례·검증 보고서](docs/behavior_ab_experiment.md)에 기록했습니다.
같은 정책730/Adam에서 각각12판·PPO6배치를 학습해 A736/B744를 저장했습니다.
모델 게임평가48판과 별도 무행동대조4판을 완료했습니다.
Cavebots 학습후 원점수평균은 A70.50/B69.25, B학습전103.25, 무행동대조94였습니다.
좌표예약평가는 A3/8→3/8, B0/8→0/8로 개선되지 않았습니다.

실행 시점 보상 귀속, 시작·진행 보상 분리, 좌표/반복 교정 경로는 구현했습니다.
B의 실제 보상347행과 미실행11개 sample의return=None 처리,
체크포인트 유한성·Adam step·reference71/SHA 불변을 검증했고 회귀124개가 통과했습니다.
정책71 고정 KL penalty(beta.02), PPO clip.2/old-policy targetKL.02를 유지했습니다.
현재 data/state/qwen_training.json과 runs/ppo-ab-behavior-v1/run-state.json은 완료 상태입니다.
이번 실험 뒤 새 장기 학습으로 자동 전환하지 않았습니다.

이전72시간 PPO는12월14일18:15KST 정책730으로 정상 종료했습니다.
[행동·보상 진단](docs/ppo_behavior_diagnosis.md), [PPO 설명](docs/joint_ppo.md),
[이전 병렬 RL](docs/parallel_joint_rl.md), [시작 실패 교정](docs/startup_correction.md),
[고정 KL 실행](docs/joint_kl_control.md), [장기 운영 기록](docs/joint_official_long.md)을 보존합니다.

## 메인·서브 agent 공동 강화학습

정책26에서 수행한 60에피소드 추가 공동 RL은 정책71로 완료됐습니다. [추가 실행 v2](docs/joint_official_more_v2.md)에서 설정·상태·로그를 확인하세요.

메인과 sub-agent의 허용 연산을 분리한 JSON 프롬프트를 적용했습니다. 수정 내용과 고정 모델 비교는 [메인 return 오류 수정](docs/delegation_prompt_fix.md)을 참고하세요. 같은 가중치의 16회 실제 플레이 비교 결과는 [게임 점수 비교](docs/prompt_gameplay_comparison.md)에 기록했습니다.

기존 SFT를 중단하고 수행한 공식 게임 공동 RL 30에피소드 본 실행은 완료됐습니다. 설정·상태·로그는 [본 실행 안내](docs/joint_official_main.md)를 참고하세요.

고정 라우터 대신 메인이 coach/critic/perceive/skill을 호출하고 결과를 받아 복귀하는 실행기를 추가했습니다.
공유 Qwen3.5-4B LoRA를 공식 공개 게임의 실제 플레이 보상으로 함께 업데이트합니다.
기본 graph 진입점과 --agent graph/subagents가 이 실행기를 사용합니다. 기존 경로는 graph-legacy입니다.
학습 방식·공개 게임 분리·실행 명령과 한계는 [공동 강화학습 문서](docs/joint_subagent_rl.md), 실제 GPU 역전파·재개·게임 점수는 [실행 검증 결과](docs/joint_subagent_rl_results.md)를 참고하세요.

## 데이터 준비: 수집·정제·검증 통합 실행

**Windows x64에서는 [data/Start.cmd](data/Start.cmd)를 실행하세요.** 저장소를 ZIP으로 다운로드해 압축을 풀거나 clone하면 Python/Git/WSL 추가 설치 없이 공개 원본 수집부터 전수 검사·복구·정제·재검증까지 이어집니다. [전체 사용법](data/README.md).

현재 GitHub의 `data/`에는 약 105MB의 수집·정제 도구만 들어 있습니다. 재수집 대상은 **5,284파일 / 약 490GB**이며, 정제 공간을 고려해 **550GB 이상 여유**를 권장합니다. 다운로드 주소·버전·크기·SHA256은 `config/collection.lock.json`으로 고정했습니다. 기존 수집 DB가 있는 개발 폴더 대신 새로 clone/압축 해제한 폴더에서 시작하세요.

`Status.cmd`로 상태를 보고 `Stop.cmd`로 중단한 뒤 다시 `Start.cmd`로 재개합니다. 로그인 자동 재개는 `Enable-Autostart.cmd`로 직접 켭니다. 모든 필수 단계가 통과하면 `data/READY.json`이 생성되고, 학습용 목록은 `data/curated/catalog.jsonl`, GUI 후보는 `data/curated/miniwob/records.jsonl.gz`에 준비됩니다. 원래 행동 공간은 유지하며 모든 외부 데이터를 공식 GGA 궤적으로 변환했다는 의미는 아닙니다. Kaggle 공식 데이터는 별도로 받습니다.

## 폴더 구성

```text
external_games/             # 외부에서 모은 게임 원본·웹 빌드·출처·판독기
generalist-gaming-agent/    # 공식 대회 데이터와 실행 코드
submission/                # LLM/VLM 행동 인터페이스와 제출 에이전트
training/                  # 점수 판독기·게임 등록·학습 환경·데이터 수집
data/games/                # 등록 후 해시를 고정한 외부 게임 복사본 (자동 생성)
data/trajectories/          # 수집한 화면·행동·보상 데이터 (자동 생성)
examples/tiny_runner/      # 외부 게임 등록을 검증하는 작은 예제
docs/training.md           # 학습 기반 상세 사용법
tests/                     # 인터페이스·수집·브라우저 통합 테스트
```

GitHub에는 코드·설정·문서와 `data/collector/`의 실행 패키지를 저장합니다. 생성되는 원본·정제본·체크포인트·로그 및 가상환경은 `.gitignore`로 제외합니다. 저장소를 clone하는 것만으로 수집 데이터가 함께 내려오지는 않으며, `data/Start.cmd`로 직접 재구축합니다.

## 이전 수집·검사 이력 — 배포본에 포함하지 않음

아래 수치는 개발 PC에서 수행했던 이전 수집본의 이력입니다. 이 데이터와 보고서는 GitHub 배포본에 포함하지 않습니다. 이전 watcher/로그인 바로가기는 종료·해제했으며, 아래 이력은 현재 실행 상태나 배포 파일에 포함된 데이터 양을 뜻하지 않습니다.

**최초 전수 검사·수정 완료(2026-12-07 20:17 KST):** 요청 시점 저장 완료 자료 **1,300파일 / 279.479 GB**의 전체 해시·구조화된 학습 레코드·학습 이미지를 검사하고 수정본을 재검증했다. 이미지 검사 항목은 **47,730,549개**이며 동일 바이트 캐시 재사용을 포함한다. 파일 판독 오류·미처리 문제·수정 실패는 0개다. 완료 증거는 `data/audit/completion_summary.initial.json`, 당시 목록은 `data/audit/catalog.initial.jsonl`에 보존했다. 이후 완료된 다운로드는 별도 묶음으로 자동 검사 중이며 현재 진행은 `data/audit/report.json`과 `watch_status.json`을 따른다.

Git LFS 누락 **407개 파일 참조** 및 파일명 오류를 복구한 ZIP 3개는 `data/curated/github/`에 저장했다. 성공 GUI 후보 49,091개는 전체 이미지 디코딩·공식 정적 행동 검사·JPEG 변환·정확 중복 제거 후 **38,028개**로 정제해 `data/curated/miniwob/records.jsonl.gz`에 저장했다. 원본 해상도를 유지한 JPEG는 3,597개다. 수정본 전체의 해시·개수·원본 행동 대응·중복 부재를 재검증했다. 데이터 검사·수정·다운로드 복구 테스트 29개도 통과했다(`data/audit/code_tests.json`).

GameZone PNG 9개는 iCCP 색상 프로필 체크섬만 복구하고 픽셀·프로필 내용의 동일성을 확인했다. `data/curated/environments/`에 관련 게임 2개의 수정 환경을 만들었다. 비어 있는 이미지 2개가 필요한 환경은 제외했다. BabyAI 빈 에피소드 5,360개는 행별 제외 목록에 기록했다. 복원 근거가 없는 화면·좌표·행동을 추정해 채우지 않는다.

학습 코드에서 누락된 공식 에셋 **62개**도 검증된 ZIP에서 `generalist-gaming-agent/assets/`로 복원해 고정 SHA256과 대조했다. 결과는 `data/audit/official_asset_restore.json`에 있다. 실제 브라우저 게임 실행·보상/성공 판정의 의미적 정확성은 이번 데이터 검사의 범위에 포함하지 않는다. 외부 원본은 각자의 native 형식으로 검증했으며 모두 GGA 행동으로 변환했다는 의미가 아니다.

학습 자료는 원본 대신 `data/curated/catalog.jsonl` 및 `scripts/curated_data.py`로 선택한다. 미검증 파일·오류 행은 제외하고 원래 split을 보존한다. 로더는 검사 이후 변경된 원본도 거부한다. Small Worlds 종료·경계 문맥 42,200프레임은 그대로 보존하면서 행동 학습 대상에서만 mask로 제외했다. 유효한 원본 전이는 2,623,646개다. Windows 로그인 시 `GGA Data Audit.lnk`로 검사·수정도 이어간다. 이후 완료되는 다운로드도 `watch_audit.py`가 추가 검사한다. 최초 스냅샷 완료와 전체 다운로드 대기열 완료는 다르다. 아래 6차 수집 수치는 당시 이력이다.

**6차 확대가 최신(2026-12-07):** 공식 ZIP 725개 항목과 API **1.3**을 직접 검사했다. 공개 게임은 4개이며, 대량 정답 행동 파일 대신 게임 실행 환경과 도구 인터페이스를 제공한다. 실제 인자·시간·해상도 차이와 자료별 적합성은 [형식 분석](research/GGA_FORMAT_ANALYSIS.md)에 정리했다.

새 대상 **40파일 / 26.665 GB**를 추가했다. MiniWoB 화면·행동 36파일과 텍스트 SFT 2파일, **38파일 / 8.392 GB는 저장 완료**했고 Procgen 추가 2샤드 **18.273 GB는 수집 중**이다. 전체 대기열 **5,284파일 / 489.978 GB**, GitHub **256개 저장소** + HF **12개 데이터셋**이다. 계획량과 완료량은 다르며 최신 상태는 `data/state/expansion6_report.json`, 실시간 진행은 `data/state/status.json`을 따른다.

MiniWoB 실제 인덱스는 **130과제 / 90,066에피소드 / 453,134행동**이다. 원본에서 참조 화면이 없는 248,886행동 등을 제외하고 클릭·이동 136,572개가 공식 도구 스키마를 통과했다. 성공 에피소드의 후보 **49,075개**를 `data/processed/miniwob/successful_schema_candidates.jsonl.gz`로 제공한다(이미지는 원본 tar 경로로 참조). 공식 게임 시연이나 실시간 실행 검증 완료 자료는 아니다. 별도 SFT 6,508행은 이미지가 없는 텍스트/BrowserGym 행동이다.

현재 상한 **495 GB**, 최소 여유 **50 GB**, 동시 **4개**, 전체 대기열 완료 뒤 예상 여유 약 **55 GB**. SQLite 체크포인트·부분 파일·원본 해시·출처와 라이선스를 저장하며 Windows 로그인 시 이어받는다. 이전 5,244개 ID 및 이전 완료 1,258파일의 manifest 해시와 실제 크기 보존을 확인했다. 복구·선택·좌표 테스트 15개 통과. 모든 작업은 위 프로젝트 폴더에서 계속한다.

## 1–5차 수집 이력 (아래 용량과 설정은 당시 기준)

**5차 추가분 저장 완료:** 신규 GitHub 183개 ZIP + ARACHNID 6파일, 총 **189파일 / 114.74 MB**를 실제 저장했다. ARACHNID **2,831행**의 상태·행동·보상 구조를 전체 검사했다. 전체 수집 대상의 확정 크기는 **463.313 GB / 5,244파일**이며 완료량과는 다르다. 나머지는 계속 수집 중이다. 신규 소스 라이선스·커밋·파일 검증과 기존 완료 970파일 보존 결과는 `data/state/expansion5_report.json`에 저장했다. 게임 ZIP은 환경 코드이며 전문가 플레이 시연으로 집계하지 않는다.

**5차 확대가 최신:** 게임 저장소 **183개**와 ARACHNID 상태·행동 데이터 **6파일**을 추가해 총 **5,244파일**, GitHub **256개 저장소** + Hugging Face **10개 데이터셋**으로 늘렸다. ARACHNID는 이미지가 없는 게임 상태 전이 자료이며 제공자의 인간 플레이 수집 설명은 독립적으로 입증하지 않았다. 기존 이미지 시연과 구별해 저장한다. 최신 완료량·보존 검증·추가 데이터 검사는 `data/state/expansion5_report.json`, 실시간 진행은 `data/state/status.json`을 참고한다. 아래 4차까지의 용량과 수치는 이전 이력이다. 상한 465 GB / 최소 여유 80 GB / 로그인 후 자동 이어받기는 유지한다.

**4차 확대 반영:** 총 수집 대상은 **5,055파일 / 463.198 GB**, GitHub **73개 저장소** + Hugging Face **9개 데이터셋**이다. 아래 표의 자료에 **JAT BabyAI 39종 과제의 train 326파일(2.392 GB)**과 MIT 라이선스 게임 저장소 **48개**를 추가했다. BabyAI는 지시문·상징 관측·행동·보상 기록이며 이미지 시연과 별도로 분류한다. GitHub 신규 ZIP 48개는 다운로드 완료했다. 전체 완료량은 `data/state/status.json`, 이번 추가·기존 파일 보존 검증은 `data/state/expansion4_report.json`에서 확인한다. 전체 계획량을 다운로드 완료량으로 해석하지 않는다.

상한 465 GB와 디스크 여유 80 GB를 유지한다. 현재 대기열 완료 후 예상 여유는 약 82 GB다. 모든 새 자료의 라이선스·고정 리비전·완료 체크포인트를 저장하며, 로그인 후 자동 이어받기도 유지한다. 아래 3차 확대의 460 GB / 25개 저장소 수치는 이전 이력이다.

4차 추가분 **374파일 / 2.427 GB 전부 저장 완료**. BabyAI 326개 전체의 footer와 행동 배열 길이를 집계한 결과 **372만 에피소드 행 / 122,924,780 행동 단계**다(중복 제거 전 원본 기록 수). 39종 과제 모두 관측·행동·보상 길이 표본 검사를 통과했다. 전체 대기열의 나머지 파일은 백그라운드에서 계속 수집한다. 검사 결과: `data/state/babyai_validation.json`.

| 출처 | 저장 대상 | 용도와 한계 |
|---|---|---|
| [JAT](https://huggingface.co/datasets/jat-project/jat-dataset) | Atari 57게임의 train shard **152개 전체**, 약 **60.17 GB** | 화면·행동·보상이 있는 전문가 시연. Atari와 BabyAI의 train만 수집하며 test는 제외한다. Atari 동작은 대회 키보드/마우스 규격으로 변환이 필요하다. |
| JAT BabyAI | **39종 과제 / train 326파일 / 2.392 GB** | 봇의 지시문·상징 관측·이산 행동·보상 기록. 화면 데이터가 아니며 별도 purpose로 구분한다. |
| [Procgen 플레이 기록](https://huggingface.co/datasets/EpicPinkPenguin/procgen) | 16게임에서 train shard 34개, **278.91 GB** | PPO 전문가의 화면·행동·보상·종료 신호. 게임별 첫 shard를 먼저 선정한 뒤 추가 shard를 순환 선택한다. 전체 755 GB 중 일부이며 OpenAI가 직접 배포한 데이터셋은 아니다. |
| [CoinRun / Jasmine](https://huggingface.co/datasets/p-doom/coinrun-dataset) | train ArrayRecord와 메타데이터 3,858파일, **39.99 GB** | **무작위 정책**의 화면·행동 기록. 물리·동작 결과 학습용이며 전문가 시연으로 취급하지 않는다. 원본 전체 5천만 프레임 중 일부만 선택했다. |
| [Small Worlds 원본](https://huggingface.co/datasets/maxmill/small-worlds-pixel-platformer) | 전체 434파일, 약 0.98 GB | 합성 2D 플랫폼 게임의 프레임·행동·보상·에피소드 경계. train/val/test/probe_ledge 분리 보존. train 약 202만 프레임은 제공자의 설명이며 현지 검증 결과와 구분한다. |
| [ABA Games v1.0](https://github.com/abagames/crisp-game-lib-games), [v1.1](https://github.com/abagames/crisp-game-lib-11-games) | 고정 커밋 ZIP | 브라우저 게임 환경. 플레이 기록이 아니며, 추후 실행 환경과 정책을 연결해 기록을 생성해야 한다. |
| [WebGames](https://github.com/convergence-ai/webgames), 2048, Hextris, Clumsy Bird, JavaScript Racer/Tetris/Breakout | 고정 커밋 ZIP | 추가 게임 환경. 라이선스 원문 보존. 코드 실행·의존성 설치는 수행하지 않는다. |
| [ABA Games v1.2–1.5](https://github.com/abagames/crisp-game-lib-12-games), agentic-gamedev-games, crisp-game-lib, [100-games](https://github.com/NnopponS/100-games), Procgen, Crafter, MiniWoB++ | 추가 고정 커밋 ZIP 7개 | 브라우저 게임, 절차적 게임 및 마우스·키보드 조작 환경. 기존 게임과 중복될 수 있으므로 인덱스에서 소스 해시를 함께 기록한다. |
| [Jasmine](https://github.com/p-doom/jasmine) | 포맷 처리 참고 코드 ZIP | CoinRun ArrayRecord 로더 참고용. 게임 환경이나 플레이 데이터로 집계하지 않는다. |
| [Gameplay Captions](https://huggingface.co/datasets/asgaardlab/GameplayCaptions) | 전체 139 Parquet + README, **66.66 GB** | 제공자 기준 75,979개 게임 화면과 모델별 설명. 행동 라벨은 없다. 원본 `validation` split을 보존한다. |
| [Gameplay Images](https://huggingface.co/datasets/Bingsu/Gameplay_Images) | 이미지·라벨과 메타데이터 6파일, **2.69 GB** | 제공자 기준 10게임 × 1,000장. 화면 분류용으로 행동 시연과 구분한다. CC-BY-4.0 출처 고지를 유지한다. |
| [Gameplay Walkthrough QA](https://huggingface.co/datasets/taesiri/Gameplay-Walkthrough-QA) | train 5 Parquet + README, **0.85 GB** | 텍스트 Q&A와 영상 참조 정보. 원본 영상은 받지 않는다. `bad_jsons` split 제외. |
| [Competitive Game Dataset](https://huggingface.co/datasets/yyyyyyjjjjzzz/competitive-game-dataset) | Arrow 및 메타데이터 24파일, **7.54 GB** | 체스·커넥트포·틱택토의 모델 생성 행동/설명/엔진 평가 기록. 화면·키보드 행동 시연이 아닌 전략 학습 보조 자료. |
| [Playable](https://huggingface.co/datasets/playable/playable-05) | JSONL + README, 약 **3.3 MB** | 게임 코드 작성 예제. 코드를 데이터로만 저장하고 실행하지 않는다. |
| GameZone, sausi-7/games, web-games, html-minigames, playable-data, tower_game, HTML5-Asteroids, AI GameStore | 추가 고정 커밋 ZIP 8개 | 라이선스 검증 후 선정한 게임 환경과 코드. 중복 HTML은 해시를 기록하며 실제 실행 가능 여부는 아직 검증하지 않았다. |

2026-12-07 세 번째 추가 요청으로 **약 460 GB / 4,681파일**까지 확대했다(일부 GitHub ZIP 최종 크기는 다운로드 완료 후 확정). 직전 380.4 GB 계획보다 약 80 GB가 추가됐다. 상한은 **465 GB**, 최소 디스크 여유 공간은 **80 GB**, 동시 다운로드는 4개다. GitHub는 총 **25개 저장소**, Hugging Face는 **9개 데이터셋**이다. GitHub 중 Jasmine은 로더 참고 코드다. 설정은 `config/sources.json`에서 변경한다. 같은 디스크에 저장하므로 정전 후 재개에는 도움이 되지만 디스크 고장에 대한 별도 백업은 아니다. 각 확대 전 DB·설정 스냅샷은 `data/state/backups/`에 있다. 디스크 여유가 부족해지면 대기열을 지우지 않고 일시 중단한다.

라이선스 `other`만 표시된 GameWorld 기록, 비상업 조건의 D2E, 게임패드 모델인 NitroGen은 이번 다운로드에서 제외했다. 대회 비공개 게임 탐색이나 평가 데이터 수집은 하지 않는다. 저장소 라이선스와 개별 에셋의 권리는 다를 수 있으므로 원래 고지와 라이선스를 유지한다.

## 실행과 중단

전수 검사와 수정은 다음 명령으로 재개한다. 기존 검사 프로세스가 실행 중이면 중복 시작하지 않는다. `-Follow`는 이후 다운로드 완료 파일까지 이어서 검사한다. `data/audit/completion_summary.json`의 `snapshot_audit_and_repairs_complete`가 현재 스냅샷의 완료 여부이고, 다운로드 전체 완료 여부와는 다르다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Start-Audit.ps1 -Resume -Follow
```

검사에 사용한 Windows 패키지는 `requirements-audit-windows.txt`, WSL ArrayRecord 패키지는 `requirements-audit-linux.txt`에 고정했다. 현재 `.venv`와 `.venv-audit-linux`에 설치돼 있다. 공식 정적 검증기는 `py -3.11`을 사용한다. `data/audit/STOP`을 만들면 후속 반복 검사와 다음 로그인 시 자동 재개를 중단한다(현재 검사 중인 파일을 즉시 취소하는 명령은 아니다).

프로젝트 폴더에서 PowerShell로 실행한다. Python 3.9 이상, Git, Windows 기본 `curl.exe`를 사용하며 다운로드에는 외부 Python 패키지가 필요 없다. GitHub ZIP은 Windows 인증서 저장소를 사용하는 curl로 내려받는다. TLS 검증을 비활성화하지 않는다.

```powershell
# 백그라운드 시작 / 사용자 중단 해제 후 재개
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Start-Collector.ps1 -Resume

# 진행 상황
python .\scripts\collect.py status

# 안전하게 중단. 자동 로그인 재시작도 중단 상태를 존중한다.
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Stop-Collector.ps1

# 재시도 횟수를 소진한 파일 재시도 (수집기 종료 후)
python .\scripts\collect.py retry

# 다운로드한 게임 소스 인덱스 갱신
python .\scripts\inventory.py
```

공식 대회 파일은 그대로 두고 `submission/`, `training/`에서 구현합니다.

## 준비

Python 3.11 이상에서 저장소 루트 기준으로 실행합니다.

```powershell
uv sync --locked
uv run python -m playwright install chromium
uv run python -m training list
```

## 외부 게임 모으기

가져온 게임은 **`external_games/<게임명>/`** 아래에 모으면 됩니다.
웹 빌드와 점수 판독기를 다음처럼 두세요.

```text
external_games/my_game/
  web_build/       # index.html과 실행에 필요한 JS/WASM/이미지 등
  reader.js        # 현재 점수·게임 상태를 반환하는 판독기
  SOURCE.md        # 원본 URL, 버전/커밋, 라이선스, 조작법
  LICENSE          # 원본 라이선스 파일
```

게임 원본과 생성 데이터는 기본적으로 Git에서 제외하고 폴더 안내만 추적합니다.
등록할 때 빌드를 `data/games/`로 복사하고 출처·파일 해시·분할을 저장합니다.

```powershell
uv run python -m training import --source external_games/my_game/web_build --id my_game_v1 --reader external_games/my_game/reader.js --description "Game objective" --controls "Arrow keys" --license MIT --source-url "https://example.org/my-game" --reference 100 --family my_game --split train
```

`--license`, `--reference`, 설명·조작법은 실제 게임에 맞게 지정합니다.
관련 버전은 같은 `--family`로 묶어 학습/검증 분할에 섞이지 않게 합니다.
판독기 형식과 ZIP 다운로드 방법은 [상세 사용법](docs/training.md)을 참고하세요.

## 학습 데이터 수집

```powershell
uv run python -m training collect --games off_line --agent random --seconds 30
uv run python -m training collect --games train --agent random --episodes 2 --seconds 30
uv run python -m training check-dataset data/trajectories
```

`--games train`은 외부 게임을 등록한 뒤 사용할 수 있습니다. 화면·행동·입력 스케줄·
점수 변화량·종료 신호가 저장됩니다. 학습 환경은 호출 사이에 정지하는 fixed-step
방식이며, 대회 실시간 성능은 공식 하네스로 별도 평가합니다.
로컬 점수 판독기는 비공개 공식 판독기와 별도로 구현했습니다.

자세한 API와 시퀀스 로더 사용법: [학습 기반 사용법](docs/training.md).

## Offline / online 학습

학습 의존성을 추가로 설치합니다. 기본 PyTorch 빌드는 CPU용입니다.

```powershell
uv sync --extra learn --locked
```

offline 학습은 저장한 `train` split의 경험으로 가중치를 갱신합니다.
online 학습은 같은 모델을 브라우저 환경·replay buffer에 연결합니다.

```powershell
# 저장 데이터로 학습
uv run --extra learn python -m training train-offline --data data/trajectories --updates 1000 --output runs/offline

# 외부 게임을 플레이하며 이어 학습 (등록된 train 게임 필요)
uv run --extra learn python -m training train-online --games train --resume runs/offline/latest.pt --steps 10000 --output runs/online

# 저장한 정책을 갱신 없이 평가 (등록된 validation 게임 필요)
uv run --extra learn python -m training evaluate --checkpoint runs/online/latest.pt --games validation --output runs/evaluation
```

공개 게임 데이터로 시험하려면 수집 시 `--games off_line`, offline 학습 시
`--split sample`, online 학습·평가 시 `--games off_line`을 사용합니다.
학습 결과에는 `latest.pt`, `actions.json`, `metrics.jsonl`, `summary.json`이 생성됩니다.

현재 학습기는 **이산 행동 기반 IQL 정책·가치망 + 잠재 상태 예측 보조 학습**입니다.
2개 관측의 화면과 조작 상태를 입력으로 작은 CNN을 학습하며, 정책 갱신에는 실제 경험을
사용합니다. 월드 모델은 다음 잠재 상태·화면·보상·종료를 예측합니다.
학습 명령·설정·재개와 행동 어휘의 범위는 [학습기 사용법](docs/learning.md)에 정리했습니다.

## LLM 에이전트 실행

이미지를 받을 수 있는 로컬 Chat Completions 호환 모델 서버를 먼저 실행합니다.
서버 모델 이름과 주소를 설정한 뒤, 저장소 루트에서 아래 명령을 실행하세요.
별도 Python 클라이언트 패키지는 필요하지 않으며 게임 실행 의존성은 공식 하네스가 요구합니다.

```powershell
$env:GGA_LLM_MODEL = "your-served-vision-model"
$env:GGA_LLM_BASE_URL = "http://127.0.0.1:8000/v1"
Set-Location generalist-gaming-agent
python -m gga.runner --game off_line --agent ../submission/agent.py --minutes 1
```

로컬 학습 환경에 연결할 때는 저장소 루트에서 다음과 같이 실행합니다.

```powershell
uv run python -m training collect --games off_line --agent llm --seconds 30
```

번들 Chromium은 Linux용입니다. Windows에서 게임을 실행하려면 공식 하네스에
필요한 Playwright 및 Windows용 Chromium을 별도로 준비하거나, Linux 환경을 사용하세요.
모델 이름을 지정하지 않으면 초기화 시 오류를 표시합니다.
서버 실행과 모델 다운로드는 이 인터페이스가 수행하지 않습니다.

## 동작

- 게임 설명·조작법, 화면, 실제 입력 상태, 직전 입력 결과를 모델에 전달합니다.
- 최근 프레임은 기본 2장으로 제한하고 원본 크기를 유지합니다. 좌표는 원본 화면 픽셀입니다.
- 모델 응답은 다음 JSON 한 개입니다. 선택 가능한 도구와 인자 스키마도 프롬프트에 포함됩니다.

```json
{
  "tool": "sequence",
  "params": {
    "steps": [
      {"keys": ["ArrowRight"], "duration_ms": 200},
      {"keys": [], "buttons": [], "duration_ms": 0}
    ]
  },
  "memory": "오른쪽으로 이동 중. 다음 관측에서 장애물 확인.",
  "lesson": "생각하는 동안에도 게임이 진행되므로 짧은 행동 후 재관측한다."
}
```

`memory`는 최대 2,000자로 현재 게임 안에서 유지합니다. 생략하면 기존 내용을
유지하고 새 게임에서는 초기화합니다. 선택적 `lesson`은 최대 500자씩 4개를 게임 간
유지합니다. 최근 행동 요청은 6개까지만 보관하며, 실행 성공 여부는 항상
하네스의 `last_action`, `held`, `program`을 기준으로 판단합니다.

응답은 공식 `gga.protocol.validate`로 좌표·키·시퀀스·지속 시간을 검증합니다.
실제 적용 시점의 키 상태에 따른 거부는 다음 관측에서 확인합니다.
잘못된 응답이나 서버 오류에는 `skip`을 반환하고 메타데이터에 오류와 지연 시간을
기록합니다. `skip`은 현재 실행 중인 입력을 유지합니다.

현재는 동기식 기준 구현으로, 매 관측마다 모델을 한 번 호출합니다.
백그라운드 전략 모듈과 빠른 제어기는 아직 포함하지 않습니다.

## 설정

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `GGA_LLM_MODEL` | 필수 | 서버가 제공하는 비전 모델 이름 |
| `GGA_LLM_BASE_URL` | `http://127.0.0.1:8000/v1` | API 기본 주소 |
| `GGA_LLM_API_KEY` | 없음 | 서버가 인증을 요구할 때 사용 |
| `GGA_LLM_TIMEOUT_S` | `3` | 소켓 연결·읽기 타임아웃, 최대 30초 |
| `GGA_LLM_MAX_TOKENS` | `512` | 출력 토큰 상한 |
| `GGA_LLM_MAX_IMAGES` | `2` | 요청당 화면 수, 1~4장 |
| `GGA_LLM_RESPONSE_MODE` | `json` | `json` 또는 네이티브 함수 호출 `tools` |

재시도는 하지 않습니다. 소켓 타임아웃은 요청 전체의 엄격한 시간 제한이 아니므로,
서버도 출력·처리 시간을 제한하고 대회 하네스의 90초 제한보다 일찍 반환하도록 구성하세요.
`tools` 모드는 서버/모델의 도구 호출 지원 및 파서 설정이 필요합니다.
이미지 수 제한 역시 서버에서 설정한 멀티모달 한도와 맞춰야 합니다.
참고: [vLLM 멀티모달 입력](https://docs.vllm.ai/en/latest/features/multimodal_inputs/).

Kaggle 제출 시 `submission/agent.py`, `submission/llm_interface.py` 두 파일을
`/kaggle/working/`에 함께 복사하고, 오프라인에서 로컬 모델 서버를 먼저 준비하세요.
실제 대회 실행은 제공된 추론 서버와 제출 노트북 절차를 사용합니다.

## 검증

저장소 루트에서 모델이나 GPU 없이 인터페이스 테스트를 실행할 수 있습니다.

```powershell
uv run python -m unittest discover -s tests -p test_llm_interface.py -v
uv run python -m unittest discover -s tests -p test_training.py -v
```

데이터 수집·전수 검사·수정 테스트는 설치된 감사 전용 환경에서 `.venv\Scripts\python.exe scripts\run_audit_tests.py`로 실행합니다. 해당 환경은 Python 3.9이고 공식 게임 코드는 Python 3.11 이상을 요구하므로 테스트 실행 환경을 구분합니다.

실제 Chromium 통합 테스트는 `GGA_RUN_BROWSER_TESTS=1`로 활성화합니다.

다른 추론 엔진을 연결하려면 `complete(request) -> Chat Completions 응답 dict`를
구현하고 `Agent(backend=..., config=LLMConfig(model="..."))`로 주입하면 됩니다.

## 공개 데이터 수집 상태 및 운영

2026-12-07 기준, 수집 대상은 **5,244파일 / 463.313 GB**이며 완료량과는 다릅니다. 5차 추가분 189파일(신규 GitHub ZIP 183개 및 ARACHNID 파일 6개, 114.74 MB)은 저장 완료했습니다. 전체 진행은 `data/state/status.json`, 추가분·보존 검증은 `data/state/expansion5_report.json`을 참고하세요. 게임 ZIP은 환경 코드이며 전문가 시연으로 집계하지 않습니다.

수집기에는 Python 3.9 이상, Git, Windows 기본 `curl.exe`가 필요합니다. 백그라운드 시작·재개와 안전한 중단은 다음 명령으로 수행합니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Start-Collector.ps1 -Resume
python .\scripts\collect.py status
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Stop-Collector.ps1
python .\scripts\collect.py retry
```

`retry`는 수집기를 종료한 뒤 실행합니다. 자세한 파일별 진행·체크포인트·복구 정보는 `data/state/`에 보존됩니다. 디스크 여유가 부족하면 대기열을 삭제하지 않고 수집을 일시 중단합니다.

## 다른 PC에서 수집하기

현재 배포본은 [data/](data/)의 수집·정제·검증 통합 도구입니다. `Start.cmd` 하나로 전체 파이프라인을 실행합니다. 이전 약 9.9MB 수집 전용 패키지는 초기 버전이며, [현재 사용법·빌드 방법](docs/DATA_TOOLKIT.md)을 따르세요.

## 상황별 모델 호출 그래프

Qwen3.5-4B를 공유하는 DAG 에이전트를 `submission/graph_agent.py`로 실행할 수 있습니다.
입력 조건과 비용에 따라 직접 행동·계획·비평 경로를 선택하고, 실제 보상으로 router를 학습·저장합니다.
`python -m training collect --games train --agent graph`로 기록하며,
`--learn-graph-router runs/graph/router.json`을 지정할 때만 train 게임에서 router를 학습합니다.
설정은 `config/model_graph.json`, 실행·학습 및 논문 대비 구현 범위는 [모델 호출 그래프 문서](docs/model_call_graph.md)를 참고하세요.

## Qwen3.5-4B GUI 행동 SFT

검증된 GUI 후보를 `python -m training.qwen_data convert --output data/qwen_sft/miniwob-v1`로 변환합니다.
`python -m training.qwen_sft --data data/qwen_sft/miniwob-v1`는 LoRA 학습 계획을 확인하며, `--run`을 지정할 때만 실제 학습합니다.
데이터 분할·검증, 수집 자료별 적용 범위, 학습 방법은 [Qwen SFT 문서](docs/qwen_sft.md)를 참고하세요.

## 외부 게임 행동 변환과 학습 준비

Atari·BabyAI·Procgen·Small Worlds·CoinRun 변환기는 `training/native_data.py`입니다. 게임별 원래 행동 ID를 domain과 함께 보존하고, expert 정책과 무작위 정책의 역동역학 자료를 분리합니다. Atari의 네 프레임 채널, BabyAI 기호 관측, terminal/episode 경계를 각각 처리합니다.

`python -m training.native_data convert --data data/qwen_sft/native-v2`로 게임별 예산의 초기 학습 세트를 만들고, `python -m training.qwen_curriculum`으로 역동역학 → native 정책 → GGA GUI의 실행 계획을 확인합니다. `--run`을 명시할 때만 전체 학습합니다. 전용 환경은 `requirements-qwen.txt`, 학교 GPU용 실행 묶음은 `python scripts/prepare_qwen_job.py`로 준비합니다. 원본 490GB와 모델 가중치는 실행 묶음에 포함하지 않습니다.

행동 형식, 평가 split, 적용 범위와 GPU 점검은 [외부 게임 학습 문서](docs/native_training.md)를 참고하세요.

## 전체 수집 코퍼스 스트리밍 학습

전체 수집 파일의 사용·보존·제외 사유와 상한 없는 지연 변환은 training/full_corpus.py, 2-GPU 학습은 training/full_sft.py를 사용한다. 이미지 복제 없이 원본을 읽어 변환하며 검증 split과 기존 최종 모델을 보존한다. 게임 코드 보조학습과 실제 행동 시연을 구분한다. 현재 실행·재개·한계는 [전량 학습 운영 문서](docs/full_corpus_training.md)를 따른다.


## 3일 예산으로 추가 지도학습

전체 원본은 보존하면서, 게임/행동별 표본·최대8스텝 시연·무손실 격자 표기·토큰 길이별 배치로 Qwen3.5-4B를 학습합니다.
데이터의 원본 단위/유효 행/GUI 고유 화면 수와 실행 범위는 [데이터 구성 보고서](docs/data_composition.md)에,
이전 병목 실측은 [학습 성능 보고서](docs/training_performance.md)에 기록했습니다.
설정은 config/training_balanced_72h.json, 현재 실행 상태는 data/state/qwen_training.json입니다.
3일 과정은 균형 있게 선택한 표본을 학습하며, 전체 raw frame을 한 번씩 소비했다는 뜻이 아닙니다.


## 실제 게임 평가와 그래프 학습

현재 adapter를 고정한 실제 시간 평가, 실행 검증형 실패 교정, 노드별 SFT 준비, 에피소드 return 기반 그래프 라우터 학습은 [graph curriculum 문서](docs/graph_curriculum.md)를 따른다. 진행 중인 72시간 본학습과 별도로 실행한다.


### GRPO 학습 속도 최적화 (2026-12-16)

두 A6000에서 실제 Memory G4 그룹의 업데이트가 457.68초에서 379.91초로 줄었다(17.0% 시간 감소, 1.205배 처리량). 같은 72개 응답과 trajectory weight를 문맥 비용에 따라 GPU에 균등 배정한다. 원래 모델 커널·정밀도·정책71·full-vocabulary KL·확률 검증·rollback은 유지한다. 재배정으로 minibatch 구성은 달라진다. 게임 진행 시간을 포함한 전체 본학습 단축률과 게임 점수 개선은 별도 측정이 필요하다.

옵트인 preset은 `config/tool_grpo_fast_v1.json`; `scripts.prepare_tool_grpo --config config/tool_grpo_fast_v1.json --out runs/NEW --check`로 검사한다. 제공 preset은 부모1176의 5그룹 파일럿이며 새 장기 학습은 시작하지 않았다. [측정·검증·운영 문서](docs/tool_grpo_speed.md) 참조.


### 도구 GRPO 장기 학습 (2026-12-16)

정책1179의 Adam·rank RNG를 이어받는 GPU2장 장기 실행 설정은 `config/tool_grpo_long_v1.json`이다. 외부12게임+공식Asteroid에서 G4 후보비교, 유효300그룹 목표/최대72시간. 정책71·full KL·PPO clip·실제 확률검증과 GPU 균형화를 유지한다. 주기 평가·원자적 저장·제한된 재개를 연결했다. 실제 상태는 `runs/tool-grpo-long-v1/owner-state.json`, `run-state.json`, `latest.json`에서 확인한다. [운영 및 평가 문서](docs/tool_grpo_long.md).
