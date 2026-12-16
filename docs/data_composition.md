# 수집 자료의 실제 구성과 3일 예산

집계 시각: 2026-12-10T02:13:14.050516 (KST). 카탈로그 참조 파일5284개, 현재 파일 크기 합 490,202,131,150bytes.
기존 감사 snapshot489977862940bytes와 현재 합의 차이는 수선된 아카이브 등 현재 참조 파일 기준 차이이며, 새490GB 수집을 실행한 것이 아니다.
카탈로그의 raw records, episode, frame, sequence chunk, 파생 SFT 행은 단위가 서로 다르다.

## 행동 자료: 평가 자료를 제외한 원본 수

| 자료 | 학습용 종류 수 | 내용 | 학습용 원본 행동/전이 수 |
|---|---:|---|---:|
| BabyAI / JAT | 35 | 기호 격자·언어 지시 → 전문가 행동 | 113,070,652 |
| Atari / JAT | 51 | 그레이스케일 4프레임 이력 → 전문가 행동 | 22,563,918 |
| Procgen | 14 | RGB 게임 화면 → 전문가 행동 | 61,028,574 |
| CoinRun | 1 | 관측 쌍 → 무작위로 수행된 행동 추론 | 55,185,433 |
| SmallWorlds | 1 | 유효 전이; scripted만 정책, 나머지는 역동역학 | 1,990,385 |

- BabyAI: 35 train/4 heldout task. 학습용3340000 episode,113070652 action step.
  7×7×3 물체/색/상태와 방향·mission을 보존한 기호 자료이며 이미지 시연이 아니다.
- Atari: 51 train/6 heldout game. 학습용9019 episode,22563918 action step.
- Procgen: 14 train/2 heldout game. 학습용30 parquet,61028574 frame/action record.
- 위 native train 게임은100개이다. SmallWorlds는별도합성환경, random CoinRun은 Procgen의coinrun과 게임 종류가 겹친다.
- CoinRun385600 sequence chunk는 독립 episode385600개라는 뜻이 아니다. 각 chunk 마지막2step은 기존 정렬 계약에 따라 제외한다.
- SmallWorlds1990385개는 유효 전이 수이다. 전부 전문가 정책이라고 취급하지 않는다.
- 255829347은 위 raw 행동 수에 SmallWorlds를 정책/역동역학 각각 쓸 수 있다고 가정한 상한이다.
  frozen validation overlap rejection, random chunk end exclusion, scripted 정책 제한 후 실제 SFT 수와 다르다.
- 검증/테스트/heldout12game은 train에 넣지 않는다.

## GUI 자료

검증된 candidate38028개 중 train29369,validation8659.
train은36 task family/56 task 변형이며 click29111/move245/press_key13개다.
고유 JPEG는 train2789/validation808개(합3597). 29369개를 모두 서로 다른 화면이라고 해석하면 안 된다.
원본 tar의428592 records와 candidate38028개도 같은 단위가 아니다. 스크린샷 누락/정렬 불명확/원본 실행 오류는 기존 감사에서 제외됐다.
Provider reported success 기반의 GUI 시연이며 일반 게임 성공 능력을 검증한 자료가 아니다.

## 보조 자료

아래는 카탈로그 원본과 전수 변환기를 실행해 계산한 train 파생 행 수다.
긴 텍스트 분할과 다중 QA 때문에 원본 행 수보다 파생 행 수가 클 수 있다. 전부 행동 전문가 시연이 아니다.

| 출처/종류 | 원본 단위 | 변환 가능한 train 파생 행 |
|---|---|---:|
| Gameplay Images | screenshot10000개 | 8,979 |
| Gameplay Walkthrough QA | source row144840개 | 1,267,620 |
| BrowserGym 계열 | DOM/action source row6508개, 이미지 없음 | 4,734 |
| Competitive board games | source row34498개 | 15,729 |
| Symbolic inverse | source row2831개 | 2,831 |
| Playable text/chat | source row222개 | 1,208 |
| 게임 소스 코드 | ZIP255개 중 train230/heldout25개 | 62,061 |

게임 코드 ZIP은 코드 이어쓰기 보조학습에 쓰인다. ZIP255개가 새로운 게임255종의 성공 플레이 시연이라는 뜻은 아니다.
실제 대회형 게임의 키보드/키 유지/연속 조작 성공 시연은 이 GUI 자료만으로 충분하다고 할 근거가 없다.

## 3일 과정의 범위

사용자가 첫 학습 목표 시간을 약3일로 지정했다. 전량 원본은 보존하고 full-v1 lazy converter도 유지한다.
원본2.56억 후보를 개별 질의로 한 번씩 모두 처리하는 장기 full pass를 다시 실행하지 않는다.
전 학습 후보 출처4756개를 검토했고4755개에서 표본을 얻었다. 한 출처는 현재 변환기의 출력이0행이었고 해당 경로를manifest에 보존했다.
budget-v1 후보는 144,323 대화, 고유 GUI29369개×3 명시적 replay를 포함한다.
native 선택 행동은 194,239개이고 GUI replay 목표는88107개다.
이 숫자는 한 epoch의 선택 자료이며, 전체 raw를 소진했거나 replay가새고유시연이 되었다는 뜻은 아니다.

기본 선택:
- native100game에 각최대2048action, 파일별quota와서로다른episode/window로 분산.
- 최대8연속step을 source/episode/stage 경계 안에서만multi-turn으로 묶음. 경계가없는Procgen은single-frame.
- random CoinRun은파일당최대4개inverse transition. 전문가 정책으로학습하지않음.
- SmallWorlds의scripted policy와inverse를구분하고검증mask를보존.
- GUIunique29369를유지하고3회replay를명시. native보다너무작은raw비중을완화.
- aux는후보전수변환에서표본을얻되, 최종학습에서는실제정답토큰기준약10%상한으로추가조정.
  유효표본이있는각aux출처의최소1개는유지한다.
- 최종선택행수/정답토큰분포는budget-v2 manifest의balanced_selection/length_statistics에기록.

## 추가 최적화

- MiniGrid cell legend는147개숫자를49개cell code+현재관측의정확한legend로표현한다. 디코더roundtrip을검사한다.
- 공통지시문은episode초기컨텍스트로옮기되, 초기prefix가미래관측에의존하지않게구성한다.
  각turn은초기defaults와현재turn필드를조합하며policy target앞에미래frame을놓지않는다.
- 모든assistant action을지도한다. 실제Qwen tokenizer에서8행동/232정답토큰보존을확인했다.
- 길이별고정bucket과padded token budget4096,max4예제/GPU. 긴입력은batch1/2로자동조정.
  DDP rank의batch수와epoch길이를고정해중간checkpoint재개를지원한다.
- 기존검증된FLA와sparse logits를함께사용한다.
- 원본audit SHA/path/size/mtime가일치하면이미끝낸감사증명을재사용하고, 달라진파일은전체SHA를재계산한다.
- CPU에서입력길이/정답토큰수만cache하고pixel_values를Arrow에중복저장하지않는다.
- deadline직전두rank가동시에저장·종료한다. HF의큰max_steps remaining_time을실제ETA로표시하지않는다.

상태는data/state/qwen_training.json,변환은data/qwen_sft/budget-v1/progress.json,
최종자료는data/qwen_sft/budget-v2/manifest.json,출력은runs/qwen35-balanced-72h-v1이다.

BabyAI 설명 근거: [MiniGrid 공식 문서](https://minigrid.farama.org/environments/babyai/index.html).

## 최종 실행 확인

- 최종 학습 대화: 142,881개. 고유 GUI29369개×3 replay 포함.
- 한 epoch의 정답 토큰 비중: 정책 60.58%, GUI 28.45%,
  역동역학 6.13%, 기타 보조 4.85%.
- 같은8행동을 비교한 BabyAI 한 구간: 독립질의 5616입력토큰 -> 압축시연 1381토큰,
  75.41%감소. 원관측을완전히복원했고8행동/248정답토큰을동일하게보존했다.
  이는 해당입력의토큰절감이며전자료GPU속도가같은배율로개선됐다는주장이아니다.
- 실제2GPU checkpoint6→9→12 중간epoch재개검증통과. 전체자료최장입력을포함한16step train/eval/save통과.
- 관련unit tests55개/ruff검사통과.
- 본학습출력: runs/qwen35-balanced-72h-v1/sft. primary pipeline=balanced_72h.
- 예산종료: 2026-12-13T02:07:00.070076+09:00. 5분전저장/종료여유를확보하며예산시간은고정이다.
- .tools/budget-ddp-proof.json, .tools/paired-compact-proof.json, run preflight-proof.json에검증결과를기록했다.
- 위전문가구분은소스메타분류에근거한다. 모든episode 성공/새Kaggle게임승률을이번작업에서재평가한것은아니다.
