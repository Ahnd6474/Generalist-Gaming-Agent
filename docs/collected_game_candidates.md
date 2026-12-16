# 수집 게임의 추가 학습 후보 조사

사용자 목표는 **전체 게임 성능 향상**이다. 아래의 미로 우선순위는 Blarglike 전이에 관한 국소 분석이다. 전체 능력별 구성과 첫 12게임 묶음은 [general_game_curriculum.md](general_game_curriculum.md)를 따른다.

조사일: 2026-12-15 (KST). 서버의 기존 수집 파일만 사용했다.
새 다운로드·패키지 설치·GPU 사용·모델 학습은 하지 않았다.

## 확인 범위

- `data/curated/catalog.jsonl`에서 환경 용도 256개 항목을 확인했다.
  모두 실제 파일이 존재하며 상태는 pass 253개, filtered 3개다.
- 238개 ZIP에 HTML 진입점이 있다. HTML 존재는 단독 실행 가능 판정이 아니다.
  빌드 도구·CDN·서버·주변 에셋이 필요한 경우가 있다.
- 아래 6개 게임은 수집된 NnopponS/100-games의 고정 버전에서 추출하여
  CPU Chromium으로 실제 키보드·마우스 입력을 검사했다.
- 검사는 환경의 실행/보상 판독 가능성 검증이다. Qwen 성능이나 PPO 개선 결과가 아니다.
  미로 경로와 카드 짝 검사는 검증용 oracle 정보를 이용했다. 이 기록을 그대로
  학생 입력이나 공개 관측만 사용하는 시연 데이터로 취급해서는 안 된다.
- 검사 도구와 추출 파일은 `.tools/game-candidate-audit-v1/`에 두었다.
  수집 원본과 기존 모델/학습 코드는 변경하지 않았다.

## 먼저 연결할 후보

| 우선순위 | 수집 게임 | 학습 목적 | 실제 확인 | 필요한 연결 |
|---|---|---|---|---|
| 1 | 25-maze-runner: Classic / Keykeeper Maze (plus) | 벽 회피, 경로 계획, 열쇠→출구 중간 목표 | 10×10 서로 다른 2맵, 2모드 모두 탈출/초기화 성공. 실행 이동 69/77 및 51/73회 | GGA 입력·시계 적합성, terminal/won reader, 시드/크기 split |
| 2 | 92-treasure-dive | 보물 회수, 산소 예산, 귀환, 위험 회피 | 키 입력으로 잠수·수면 복귀, 점수10 획득. 산소100→74.19→100, 사망 OUT OF AIR 및 재시작 | score/bag/oxygen/terminal reader, 고정 시간 step과 held-key 지속 시간 |
| 3 | 06-memory-match | 관측한 정보를 기억하고 다음 호출에서 활용, 좌표 클릭 | 8쌍/16장 완료, 성공 overlay 및 초기화 | 공개로 뒤집힌 카드만 쓰는 시연 수집, matched-pairs reader, 숨은 DOM 정답 차단 |
| 4 | 45-target-shooter | 이동 대상 좌표, 명중/실패 피드백, 실행 지연 | 고정 시간 상태에서 실제 mouse 좌표 클릭으로 1명중/150점. 30초 종료/초기화 | 시계 고정과 움직임 재현, score/hit/miss reader, 연속 좌표 PPO 또는 별도 head SFT |
| 5 | 95-laser-reflect | 공간 추론, 행동 결과 예측, 다단계 계획 | 실제 두 거울 회전으로 1단계 성공/2단계 진입, 초기화. 6단계 모두 방향 조합 해 존재 확인 | 점수/단계/최종 종료 reader, hint 차단, 고정 6단계 암기 방지 평가 |
| 6 | 31-sliding-puzzle (plus) | 3×3부터 계획·클릭 학습 | 인접 타일 물리 클릭으로 moves=1, shuffle 초기화 확인 | 완주 검증 추가, solver 또는 curriculum, 승리 보상. moves 증가를 보상하면 안 됨 |

Blarglike 전이 목표에서는 Maze/Keykeeper와 Treasure Dive를 우선한다.
Memory Match는 현재 거의 쓰이지 않는 메모리 및 sub-agent 반환 활용을 따로 평가하기 좋다.
조준 head 보강은 Target Shooter가 적합하나 움직이는 작은 표적과 추론 지연을 함께 다뤄야 한다.
Laser는 고정 레벨만으로 일반화 개선을 주장하기 어려워 후순위다.

### 검사 증거

초기 9케이스 중 8개 성공. Target Shooter 첫 실패는
Playwright locator.click이 움직이는 타깃의 안정화를 기다린 검사 방식 문제였다.
좌표 mouse.click과 페이지 시계를 고정한 재검사에서 명중·종료·초기화를 확인했다.
초기 실패 기록을 보존했으며 성공으로 덮어쓰지 않았다.

- `report.json`: 9개 원 검사, 상태 complete
- `target-recheck.json`: 첫 시계/좌표 재검사 실패 보존
- `target-recheck-v2.json`: 최종 명중/종료/재시작 성공
- `inventory.json`: 환경 소스 전 항목의 파일 존재와 ZIP 진입점 검사
- `selection.json`: 버전 고정, 우선순위 및 준비 상태
- `*-initial.png`, `*-final.png`, `target-recheck-hit.png`: 화면 증거

## 이미 확보한 다른 유망 후보

- gabrielecirulli/2048: `external_2048_v2`로 이미 train 등록되어 있다.
  이산 키 입력 계획 및 반복 행동 교정에 사용 가능하다.
  현재 공식 전용 PPO에 자동으로 포함되는 상태는 아니다.
- openai/procgen: 소스 ZIP 및 EpicPinkPenguin/procgen의 16게임 궤적 파일이 존재한다.
  특히 Maze/Heist/ Miner가 탐색·중간 목표·계획 후보다.
  현재 검사 환경에는 procgen이 설치되지 않았으며 별도 런타임 및 native 환경 adapter가 필요하다.
  기존 ML 환경에 구형 빌드 의존성을 설치하지 않았다.
- danijar/crafter: 소스와 에셋 ZIP 존재. 자원 관리/생존/장기 목표 후보다.
  현재 환경에 crafter는 설치되지 않았다. native reset/step/render와 GGA Observation/Action
  변환을 구현·검증해야 한다. 브라우저 게임 직접 연결보다 준비 작업이 많다.
- intfai/monster-quest: 정적 HTML/Canvas, 방향키/WASD 이동·J/Space 공격·Enter 시작.
  전투→포털→다음 단계 구조로 수집 코드 확인상 유망하다.
  이 조사에서는 실제 실행 검사를 하지 않았으므로 runtime-ready로 표시하지 않았다.

## 첫 묶음에서 보류할 후보

- Rayne/js13k-lost-robot: catalog filtered 상태, 원본 빌드에 kontra/sass/sat 등 필요.
  정제본이 있다는 사실만으로 실행 가능하거나 적격한 것으로 처리하지 않는다.
- js13kGames/dungeon-something: Socket.IO/Express 서버 및 구형 Node/Gulp 빌드 필요.
  이름만으로 단순 싱글 플레이 미로라고 분류하면 안 된다.
- js13kGames/back-to-exploration: README상 Space 중심 게임. 이름과 달리 미로 탐색 교사로 볼 근거 없음.
- convergence-ai/webgames: 유망한 브라우저 과제 묶음이지만 React/Vite 빌드와 과제별 검증기 연결 필요.
  첫 브라우저 정적 게임 묶음보다 준비 비용이 크다.
- 화면/캡션/텍스트 자료 및 녹화 궤적: offline SFT 등에는 쓸 수 있어도 그 자체가 온라인 RL 환경은 아니다.
- MiniGrid/MiniHack: 이번 catalog에서 환경 소스 수집을 확인하지 못했다. 이미 확보한 게임으로 안내하지 않는다.

## 실제 RL에 넣기 전 변경점

1. `training/joint_online.py:validate_config`는 현재 PUBLIC_GAMES 4개만 허용하고,
   그 외에는 official public games only 오류를 낸다. 게임 이름만 config에 넣어서는 실행되지 않는다.
2. 외부 게임 등록, 입력·프레임 시계 검증, reset/terminal reader와 native reward 정의가 필요하다.
   본 조사의 일반 Playwright 검사는 GGA lockstep/full_viewport/held-key 적합성 검증을 대체하지 않는다.
3. 초기 대조: 공식 학습만 vs 공식+Maze/Keykeeper/Treasure. 같은 모델·예산으로
   학습 후 공식 게임과 보류 seed에 고정 정책 평가를 실시해야 한다.
4. 게임별 보상 스케일과 학습 표본을 맞추고, 시작 보상이 진행 보상을 압도하지 않도록 한다.
   Maze의 단순 moves, Treasure의 미반납 bag, 퍼즐의 클릭 횟수를 양의 목표 점수로 삼지 않는다.
5. 지도학습 교사는 학생 관측에서 볼 수 있는 정보만 사용하고 숨은 카드 값/게임 내부 지도는
   학생 프롬프트에 넣지 않는다. 지도 생성 도구의 특권 정보 사용 여부를 별도 기록한다.
6. 현재 연속 좌표 MSE head는 token-only PPO와 바로 호환되지 않는다.
   좌표 행동의 분포/logprob/ratio를 연결하거나 head SFT를 분리해야 한다.
   head MLP만 고정해도 공유 Qwen 특징이 변하면 좌표 출력은 바뀔 수 있다.
7. seed, 난이도, 게임/계열 단위 분리와 공식 평가 제외를 유지한다.
   동일한 100-games 템플릿을 공유하므로 다른 게임으로의 일반화를 별도로 검증한다.

## 버전과 출처

- 100-games: commit `96857ba2d7d3fde6a3cc51e5e34ec808bb920165`,
  SHA256 `7c32a2a5cdf6b958a417d5d286cbf3ad18832ea53f1f210e527c10ad015e1dd4`.
  수집 원본: `data/raw/github/NnopponS__100-games/96857ba2d7d3fde6a3cc51e5e34ec808bb920165.zip`
- [고정 소스](https://github.com/NnopponS/100-games/tree/96857ba2d7d3fde6a3cc51e5e34ec808bb920165)
- [Procgen 공식 설명](https://github.com/openai/procgen)
- [Crafter 공식 설명](https://github.com/danijar/crafter)
