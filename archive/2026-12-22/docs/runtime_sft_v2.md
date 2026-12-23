# Runtime repairs + balanced replay SFT v2

User request (2026-12-15): fix coordinate-head overcorrection, repeated clicks and inference latency, rerun SFT with corrected replay, then compare real games.
Remote root: /home/kasm-user/Generalist-Gaming-Agent. Canonical Windows D: root is unavailable; no C: mirror edits or commit/push.

## Runtime changes

- FastGroundedPolicy omits full-vocabulary behavior-score export and CPU input copies during inference. KV caching and the original stochastic decoding temperature .6 remain enabled.
- The inference-only backend refuses PPO/SFT log_distribution; no synthetic behavior probabilities are supplied.
- MAIN's pointer action is deferred with a physical skip. The next ordinary agent.step receives the new public observation and executes the queued pointer intent. No hidden mid-inference screenshot/DOM/native-state query is added.
- The coordinate head can refine clicks by at most8 original pixels and moves by16; confidence must be at least.55. Large/uncertain corrections preserve the language point.
- Public-pixel skills recognize capabilities from public description/controls, never game identifiers. A MAIN pointer action authorizes a maximum3-second/12-step lease, after which control returns to MAIN.
- Skills track currently visible colored targets and small paddle balls. Card skill detects repeated rectangle geometry, remembers only revealed face pixels, waits for flip animations and excludes pairs whose visible faces disappeared after a mismatch.
- Skill execution is deterministic image processing, not a newly learned world model or an LLM sub-agent. Actual MAIN/perceive/coach/critic/skill language calls remain shared-Qwen calls. Fast actions are logged explicitly with no model samples.
- Stationary documented hold-to-fire programs may be extended to3000ms to bridge a model call. Movement/dive programs are not extended.
- Current runtime is evaluation-only. Deferred/fast actions need explicit reward-credit linkage before use in token PPO; runtime_rollout rejects learn=True. PPO remains stopped.

Modules: submission/visual_motor.py, training/fast_grounded_policy.py, motor_agent.py, runtime_rollout.py, runtime_sft_eval.py.
Runtime source SHA is pinned per experiment and checked before each episode. Candidate and control must have identical runtime SHA.

## SFT recipe

Parent language checkpoint: runs/general-success-sft-v1/train/final (policy959).
Coordinate-head transfer initialization: runs/main-point-sft-v1/train/final (827).
Training entrypoint training.runtime_sft_train; output runs/runtime-sft-v2/train.
The earlier838 and959 checkpoints and original datasets remain intact.

Same success-only dataset: train5021/val2778 rows from36 native successful short-goal episodes, no evaluation-seed trajectories.
120 updates ×8 calls:
- 3 main act, uniform over all12 games, alternating per-game startup priority.
- 1 main call.
- 2 sub-agent returns, cyclic role coverage.
- 2 prior replay examples, game+kind round-robin, covering actual official starts/fire and synthetic UI.
Thus720 new-game draws +240 replay draws. The earlier959 accidentally used only synthetic UI replay.

Fresh SFT Adam LR1e-5, clip1. Reference71 remains frozen, full-vocabulary KL penalty beta.02.
Coordinate features are recomputed only after language CE.
Head loss: normalized MSE +.05 spatial heatmap CE +.02 target-size-normalized visible-box violation loss.
Native prior-start point examples are mandatory in replay feature selection; other point examples are balanced by game/kind.
Head selection uses macro-game MSE plus.02 macro box-miss rate, rather than MSE alone.
Selected head and matching Adam state are saved together. Head remains bound to the updated trunk SHA.

## Evaluation

Original registered assets, real-time unpaused clock, model+public-pixel skills only; no teacher/oracle start or hidden-state policy.
All12 imported games and official4, two seeds each.
Imported seeds994001/994002; official995001/995002. Maze/Blarglike120s, others60s.
Same max_calls4/depth3/max_tokens128; decision cap512 permits fast physical steps without shortening the episode.

Three comparisons:
1. Archived959/original runtime (runs/general-success-sft-v1/after).
2. Same959 + repaired runtime (runs/runtime-sft-v2/control), separating runtime changes.
3. New SFT + same repaired runtime (runs/runtime-sft-v2/after), separating the training recipe.

Control initially used GPU0 while SFT used GPU1. After SFT completed, the remaining21 control cases and then32 candidate cases were sharded across both GPUs. The11 already committed control cases were preserved; the interrupted uncommitted case was archived and rerun.
A preliminary control attempt was source-guard stopped after scoping card-only feedback away from non-card skills. That attempt is archived/excluded, never mixed into final metrics.

## Validation and limits

44 regression tests passed at completion, including bounded coordinate refinement, next-normal-observation deferral without a second model call, stale-card avoidance, mismatch memory, pixel targets/balls, box gradients and balanced replay.
CPU skill-only target probe:8hits/0misses/645score. This is component validation, not Qwen gameplay.
Qwen+runtime 15s smoke: Target481; fast skills13–24ms, full Qwen calls remain around1.5s or longer with multiple graph calls.
Card descriptor matching is heuristic and imperfect; failures and repeated-object metrics must be checked in actual gameplay.
Two evaluation seeds are descriptive evidence, not a generalization guarantee. The reused test seeds were previously diagnosed; no evaluated trajectories enter SFT.
No packages, models or large datasets were downloaded or reinstalled.

## 완료 결과 (2026-12-15)

SFT 정책1080 저장, 동일959+수정실행기 대조32판과 새1080+동일실행기32판을 완료했다.
기존838/959 각32판과도 동일 시드로 대조했다. 이번 신규 실제 게임 평가는64판이다.
두 GPU를 대조/학습에 나누어 사용하고, 학습 종료 후 남은 평가를 두 GPU에 분할했다.
모든 소유 학습·평가 프로세스는 종료했으며 PPO는 계속 stopped다.

### 실제 정규화 점수 (게임별 평균의 macro 평균)

| 범위 | 이전838·원실행기 | 이전959·원실행기 | 같은959·수정실행기 | 새1080·수정실행기 |
|---|---:|---:|---:|---:|
|수집12게임|0.097458|0.085166|0.120239|0.141746|
|공식4게임|0.077442|0.015184|0.035232|0.031517|

수집12게임에서 실행기 수정만으로 .085166→.120239, 그 뒤 SFT로 .141746이다.
SFT의 추가 이득은 약17.9%이며 개선4게임/하락3게임/동률5게임이다.
공식4게임은 실행기 수정 .015184→.035232, 추가SFT 후 .031517로 약10.5% 하락했다.
공식 성능은 과거838의 .077442에도 미치지 못했다. 새1080을 기본 정책으로 승격하지 않았다.
두 재사용 시드의 기술적 비교이며 통계적 확정이나 미지 게임 일반화 결과로 해석하지 않는다.

### 전 게임 원점수 (같은2시드, 미시작/유효읽기없음은 —)

| 게임 | 959 원실행기 | 959 수정실행기 | 1080 수정실행기 |
|---|---:|---:|---:|
|asteroid_capitalist|— / —|370 / 30|20 / 740|
|blarglike|1 / 2|1 / 1|1 / 2|
|cavebots|— / —|— / 56|— / —|
|external_2048_v2|16 / 24|16 / 36|56 / 60|
|general_breakout_v1|80 / 10|60 / 40|20 / 10|
|general_dive_v1|0 / 0|0 / 0|0 / 0|
|general_gravity_v1|29 / 29|29 / 29|110 / 42|
|general_invaders_v1|200 / 210|250 / 290|210 / 60|
|general_laser_v1|— / 0|0 / 0|0 / 0|
|general_maze_v1|0 / 0|0 / 0|0 / 0|
|general_memory_v1|0 / 0|6 / 3|2 / 4|
|general_mines_v1|0.7042 / 0.7042|0.1408 / 0|0.5634 / 0.5634|
|general_pong_v1|0 / 0|0 / 0|0 / 0|
|general_target_v1|0 / 0|826 / 851|518 / 1211|
|general_tower_v2|— / —|0 / 0|— / —|
|off_line|47 / 47|46 / 47|46 / 47|

Cavebots는 수정실행기 대조 중 한 판만56점을 읽었고 새1080은 두 판 모두 시작하지 못했다.
Tower는 새1080 두 판 모두 미시작, Pong/Maze/Dive/Laser는 유의미한 진행 개선을 확인하지 못했다.
Breakout/Invaders/Memory는 실행기 대조보다 SFT 후 하락했다. Mines는 대조보다 회복했지만 원959보다 낮다.
Target/Gravity/2048은 추가SFT 후 평균이 상승했다. Target 정규화는 원점수와 다른 단위이므로 그대로 평균 비교했다.

### 좌표·반복·지연 증거

같은959에서 Memory 원점수0/0→6/3쌍, 같은카드 연속클릭10/11→1/0회.
새1080은2/4쌍, 같은카드 반복0/1회로 반복은 억제됐지만 점수는 대조보다 낮았다.
같은959에서 Target0/0→826/851, 새1080은518/1211이다.

Memory 좌표 기준 이미지 나이 중앙값2.7/2.625초→.05/.05초,
Target2.75/2.7초→.075/.05초(새1080 .1/.1초).
공개픽셀 skill 처리 중앙값은 Memory약16~19ms, Target약24~25ms였다.
수집게임 에피소드별 step 중앙값의 중앙값은 원959 2.605초→수정959 1.758초,
새1080 1.826초다. Qwen 호출 중앙값은 각각2.562/1.994/2.110초로 여전히 초 단위다.
이 차이는 픽셀 skill 우회와 추론 기록 비용 축소를 포함하며 LLM 전체 호출이25ms가 됐다는 뜻이 아니다.

실제 물리행동에 기록된 head 판정은 대조: 낮은확신135/큰이동35/허용0,
새1080: 낮은확신127/큰이동15/허용2였다.
대부분 head를 거부하고 원언어좌표를 보존했다. 작은목표 head 정확도 자체가 해결됐다는 증거는 아니다.
head가 거부된 원언어좌표는 여전히 오래된 프레임에 근거할 수 있다.
요약기는 이 경우 최신사진의 시각을 잘못 붙이지 않고 원계획 이미지 나이를 유지한다.
키보드 action_sequence는 pointer 지연 통계에서 제외한다.

수집게임 invalid decision은 수정959 21→새1080 49로 증가했다
(공식은32→8). 반복 회피 개선만으로 MAIN/호출 유효성까지 해결된 것은 아니다.
실행기 개선에는 공개픽셀 휴리스틱이 포함된다. 실제 SFT의 추가효과는 같은수정실행기 두 열로 판단해야 한다.

### 학습·보존·검증

정책1080: runs/runtime-sft-v2/train/final.
언어 CE120update, 실제960draw=신규720+복습240.
복습8종 각30, native 공식시작/발사120+synthetic120을 실제 batch 기록으로 확인했다.
main720, perceive/coach/critic/skill 각각60회이며 모든 역할의 양의 gradient를 확인했다.
좌표head600step 중 best240의 head+Adam240을 함께 저장, 언어Adam120 유지.
reference71 고정 beta.02 KL penalty를 유지했으며 새PPO를 실행하지 않았다.

고정24개 검증 probe CE .156898→.053234(전체2778개 평균이 아님).
새trunk 전이head 검증 MSE .044935→.009547, 선택점수 .061434→.023317.
이 값은 과거v1과 다른trunk/표본의 head fitting 결과이므로 직접v1우위로 해석하지 않는다.
trunk f88574158f5662925d259bf1a832f68693e323a4484b621b3fc0e53bc98e8bb8,
head 420afdea53ca5a3115c0d3ba6288e8e5260a5a5c6da734dd100e1be5f9f606e3.
44회귀검사와Ruff통과, finite/optimizer step/head-trunk결합 확인.
기존838/959/ref71 파일해시 보존, 평가중weights불변과 대조/신규 runtime SHA동일 확인.

기계판독 결과 runs/runtime-sft-v2/comparison.json, 간략표 comparison.md.
.tools/runtime-sft-v2/completion.json, final-verification.json, training-distribution.json,
final-tests.json, final-ruff.json에 검증근거를 저장했다.
실행 소스는 .tools/runtime-sft-v2/source-at-evaluation/manifest.json과 같은폴더에 복제·SHA고정했다.
초도 source-guard 종료와 병렬전환 중단case는 별도보존·최종32판에서 제외했다.
추가학습/평가/다운로드/배포를 자동시작하지 않는다.
