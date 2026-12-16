# 전체 게임 성능을 위한 수집 게임 구성

갱신: 2026-12-15 (KST).
사용자 목표는 Blarglike 보완을 포함한 전반적인 게임 성능 향상이다.
특정 게임과의 유사성만으로 선별하지 않고 능력·행동 방식·시간 규모·시각 스타일을 함께 본다.
이 문서는 후보 및 실험 설계이며 실행용 학습 config가 아니다.

## 능력별 후보

| 능력군 | 실제 확보한 후보 | 학습할 행동/판단 | 조사 상태 |
|---|---|---|---|
| 시각 좌표·선택 | 100-games/45-target-shooter, 07-whack-a-mole, 38-bubble-shooter | 작은 타깃, 조준, 클릭/유지/방향 선택 | Target 입력/명중/종료/초기화 검사 완료. 나머지는 소스 확인 |
| 연속 제어·물리 예측 | 100-games/04-pong, 03-breakout, 17-lunar-lander | 움직임 예측, 패들 추적, 관성·추력, 키를 누르고 놓는 타이밍 | 소스 및 기능표 확인. 실제 실행 검사는 아직 없음 |
| 전투·동시 입력 | 100-games/12-space-invaders, 13-asteroids; intfai/monster-quest | 이동과 공격 동시 수행, 회피, 체력·적 우선순위 | 소스 및 컨트롤 확인. 실제 실행 검사는 아직 없음 |
| 타이밍·장애물 | 100-games/14-frogger, 67-gravity-flip, 42-endless-runner | 기다렸다 이동, 점프/중력 반전, 입력 길이 | 소스/기능표 확인. 실행 검사는 아직 없음 |
| 경로·중간 목표 | 100-games/25-maze-runner의 Classic/Keykeeper; Procgen Maze/Heist | 지도 읽기, 벽 회피, 열쇠→출구, 재계획 | 브라우저 Maze 2맵×2모드 검증. Procgen은 runtime/adapter 필요 |
| 기억·관측 관리 | 100-games/06-memory-match, 11-simon-says | 본 정보를 저장·회수, 기억을 이용한 다음 행동 | Memory 8쌍 완료/초기화 확인. Simon은 추가 검증 필요 |
| 자원·장기 전략 | 100-games/92-treasure-dive, 71-tower-defense; Crafter | 산소/돈/생명 예산, 회수/소비/업그레이드, 보상 지연 | Dive 수집/회수/죽음/재시작 확인. TD 소스 확인. Crafter 별도 환경 필요 |
| 보드·논리 추론 | 등록된 original 2048; 100-games/08-minesweeper, 21-connect-four, 95-laser-reflect | 수 읽기, 제약·불확실성, 공간 변화 예측 | 2048 기존 train 등록. Laser 1단계 성공/전체 해 존재 검증. 나머지 미실행 |
| 보조 GUI 조작 | MiniWoB++ click-button-sequence/click-shape/drag-items/use-slider | 메뉴 시작, 정확한 선택, drag/slider, 여러 동작 순서 | 해당 과제 HTML이 실제 수집 ZIP에 있음. 게임 능력 평가의 대체재는 아님 |

기존 조사 증거: docs/collected_game_candidates.md 및
.tools/game-candidate-audit-v1/{inventory,report,target-recheck-v2}.json.
이전 미로 우선순위는 Blarglike 전이 목적의 국소 순위이며 전체 게임용 전역 순위가 아니다.

## 첫 통합 묶음 제안

12개를 시작점으로 한다:
Pong, Breakout, Space Invaders, Gravity Flip,
Maze/Keykeeper, Memory Match, Target Shooter,
Treasure Dive, Tower Defense, original 2048, Minesweeper, Laser Reflect.

이 12개가 모두 학습 준비를 마친 것은 아니다.
6개 브라우저 게임의 앞선 검사와 2048 등록 상태를 재사용하고,
새 후보에 대해 실행/종료/재시작/점수 판독과 GGA 입력 시계 검사를 추가해야 한다.
학습을 시작하거나 기존 정책을 변경하지 않았다.

- 순서는 모든 게임을 한 번에 시작하기보다 조작 SFT→짧은 능력별 RL→혼합 RL로 한다.
- 기본 조작 SFT에는 tap/hold/release, 동시 이동+공격, pointer 위치와 실행 도구를 포함한다.
  키 누르기 자체를 정답으로 삼지 말고 입력 후 관측된 진행과 목표를 함께 확인한다.
- 게임 수에 비례하여 무작위로 뽑으면 다수 아케이드가 분포를 지배할 수 있다.
  우선 능력군별로 샘플링하고, 군 안에서 게임/난이도/seed를 뽑는다.
  초기 균등 비중은 실험 시작 가설이지 최적 비율이 아니다.
- 긴 지평 과제도 첫 학습은 쉬운 난이도/짧은 하위 목표에서 시작한다.
  Tower Defense의 wave 시작, 돈 소비, Treasure의 미반납 보물을 성공 점수로 오인하지 않는다.
- 메인 agent의 sub-agent 호출 및 반환 후 행동도 위 혼합 환경에서 수집한다.
  main 직접 실행, 계획/시각 확인/비평 호출의 정확도, 호출 시간과 호출 후 개선을 따로 평가한다.
  고정 라우터 선택이나 모든 행동 전 강제 호출로 문제를 바꾸지 않는다.
- Target 등의 좌표 학습은 현재 MSE head와 기존 token PPO의 호환 문제를 먼저 해결해야 한다.
  head MLP만 고정해도 공유 Qwen 특징 업데이트로 물리 좌표가 바뀔 수 있다.

## 같은 구현/스타일에 치우치지 않기

100-games는 준비가 쉬운 시작 묶음이다. 여러 게임이 UI/공통 코드를 공유하므로
100개 제목을 100개의 독립적인 일반화 증거로 취급하면 안 된다.
후속으로 별도 구현/관측 스타일인 Procgen, Crafter,
abagames/crisp-game-lib-games, MiniWoB++를 교차한다.
수집된 crisp 묶음에는 template 포함 172개의 docs/*/main.js가 있으며,
실제 독립 게임 수·실행 준비 수로 바로 해석하지 않는다.
게임별 입력 방식/제약과 의존성을 추가 검증해야 한다.

## 확보한 offline 자료의 역할

- EpicPinkPenguin/procgen: 36파일, 16게임의 프레임/행동 궤적 파일 확인.
- JAT: 478파일 중 catalog 분류상 프레임/행동152, symbolic/instruction/action326.
  Atari 프레임 자료와 symbolic 자료를 같은 시각 관측으로 간주하지 않는다.
- small-worlds-pixel-platformer: 434파일. train용 native175, metadata219,
  evaluation_only40으로 구별되어 있다. 평가 전용을 학습에 넣지 않는다.
- p-doom/coinrun-dataset: random-policy dynamics 자료다.
  시각/동역학 학습 후보로 사용하되 전문가 성공 시연으로 간주하지 않는다.

여기서 expert라는 표현은 catalog/provider의 분류다.
행동 정렬·성공·품질을 독립적으로 전수 확인했다는 뜻이 아니다.
온라인 RL은 실행 환경이 필요하고, 궤적 파일만으로 reset/step 환경이 생기지 않는다.

## 전체 성능 평가

- 같은 학습 step/시간/추론 예산에서 공식-only와 혼합 학습을 비교한다.
- 공식 점수는 그대로 보고하고, 게임별 성능과 능력군 평균을 함께 공개한다.
  한 게임의 점수 범위가 전체 평균을 독점하지 않도록 비교 스케일을 명시한다.
- 처음 보는 게임/계열을 보류한다. 같은 게임의 새 seed와 새 게임 전이는 구별한다.
  같은 100-games UI만 보류해 얻은 결과를 외부 스타일 일반화로 확대하지 않는다.
- 무행동, 시작만, 단순 계속 발사 등 게임별 저비용 대조군과 비교한다.
  Gravity Flip의 자동 거리 증가나 idle/자동 전투의 점수를 학습된 실력으로 오인하지 않는다.
- 정확도 외에 시작 지연, 실제 진행, 유효 입력, 생존/승률,
  추론 지연, 반복/무효 행동, 호출 후 개선을 측정한다.
- 일부 능력만 개선하고 다른 게임이 퇴행하는지 게임별 표로 확인한다.

## 구현 상태

현재 official-only PPO validator는 외부 game ID를 거부한다.
등록/reader/clock/held-key/terminal/split 연결과 회귀 검사가 선행되어야 한다.
일반 Playwright smoke는 GGA 하네스 적합성 또는 모델 성능을 입증하지 않는다.
현재 학습/모델/공식 평가 분리는 변경하지 않았다.

## 출처

- 수집 manifest: data/curated/catalog.jsonl
- [고정 100-games](https://github.com/NnopponS/100-games/tree/96857ba2d7d3fde6a3cc51e5e34ec808bb920165)
- [Procgen](https://github.com/openai/procgen)
- [Crafter](https://github.com/danijar/crafter)
- [crisp-game-lib-games](https://github.com/abagames/crisp-game-lib-games)
- [MiniWoB++](https://github.com/Farama-Foundation/miniwob-plusplus)
