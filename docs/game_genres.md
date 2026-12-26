# 보유 게임의 장르·학습 자료 분류

**후속 수집 완료:** 시연이 없던10개를 보강하고 추가6개 환경을 수집·정제했다. 최신 등록은36개, 보유 원본108개, SFT35종2,682행·검증577행이다. [이번 결과·제약](genre_collection_round.md), 최신 개별 목록은 `.tools/game-inventory-v2/registered-games.csv`다. 아래 표는 수집 전 조사 기록으로 보존한다.

현재 통합 실행 묶음 `.tools/diversity-training-v2`와 보유 원본을 대조했다. **등록 실행 환경 30개, 보유 원본 구현 106개, SFT 자료 19종·1,854행**이다. 원본만 있는 76개는 아직 실행·판독·학습 검증을 마친 환경이 아니다. 동일 개념인 Tetris·2048의 서로 다른 구현은 별도 build로 집계했다.

분류는 [프로젝트 분류 기준](../config/game_taxonomy.json)에 고정했다. 주 장르는 겹치지 않게 하나씩 배정하고, 계획·추적·기억·관성 제어 같은 능력은 별도 태그로 보존한다. 공식 Kaggle 장르 분류는 아니다. 원저자의 `arcade/board/brain` 같은 포털 분류도 따로 보존한다.

| 주 장르 | 등록 환경 | SFT가 있는 게임 | SFT 행 | 보유 원본 구현 | 현재 등록 게임 |
|---|---:|---:|---:|---:|---|
| 논리·공간 퍼즐 | 8 | 5 | 492 | 20 | Maze, Laser, 2048, Mines, Tetris 두 구현, Sliding Puzzle, Lights Out |
| 슈팅·조준 | 3 | 3 | 340 | 9 | Invaders, Target, Asteroid Capitalist |
| 공·패들 아케이드 | 2 | 2 | 368 | 4 | Pong, Breakout |
| 이동·회피·생존 | 4 | 1 | 140 | 17 | Gravity Flip, Flappy Bird, Snake, Catch Falling |
| 물리·비행·정밀 타이밍 | 1 | 0 | 0 | 3 | Lunar Lander |
| 탐험·던전·자원 회수 | 2 | 2 | 139 | 2 | Treasure Dive, Blarglike |
| 전략·건설·자원 관리 | 3 | 2 | 174 | 5 | Tower Defense, Cookie Clicker, Cavebots(평가 전용) |
| 대전 보드게임 | 2 | 1 | 18 | 7 | Tic-Tac-Toe, Connect Four |
| 기억·리듬·반응 | 3 | 1 | 149 | 10 | Memory, Whack-a-Mole, Piano Tiles |
| 레이싱·주행 | 1 | 1 | 1 | 3 | Off Line |
| 언어·계산·퀴즈 | 1 | 1 | 33 | 9 | Math Sprint |
| 스포츠 | 0 | 0 | 0 | 9 | 등록 전 원본: Fishing, Archery, Basketball, Penalty Kicks, Golf, Bowling, Darts, Curling, Pool |
| 카드·확률·위험 선택 | 0 | 0 | 0 | 4 | 등록 전 원본: Blackjack, Golf Solitaire, Slot Machine, Dice Battle |
| 창작·샌드박스 | 0 | 0 | 0 | 4 | 등록 전 원본: Pixel Painter, Etch A Sketch, Falling Sand, Fireworks |

SFT 행에는 도구 조회·하위 에이전트 호출·복귀도 포함된다. 독립 게임 판수, 물리 행동 수, 성공 판수와 다르다. 기존 19종 모두 충분한 성공 시연이 있다는 뜻도 아니다. Blarglike·Off Line은 각 1행뿐이고, Cavebots는 의도적으로 학습에서 제외했다.

## 확인한 편중

1. **등록 30개 중 24개(80%)가 같은 100-games 컬렉션 계열**이다. 106개 원본 중에서도 100개가 이 컬렉션이다. 서로 다른 미니게임이지만 공통 테마·보조 코드·UI가 많다.
2. 퍼즐·패들·슈팅이 SFT 1,200행으로 약64.7%를 차지한다. 반대로 주행은1행, 보드게임은18행, 관성 비행은0행이다.
3. 현재 등록군에는 스포츠·카드·창작 장르가 없다. 이 장르들의 원본은 이미 로컬에 있지만 실행·판독·시연 연결이 남았다. 확률·샌드박스 게임은 단순 점수 증가만으로 유용한 정답을 정의하기 어려우므로 과제·채택 기준도 필요하다.
4. 주요 화면은2D다. 독립 픽셀아트 플랫폼 게임, 실제3D 공간 탐색, 다른 구성의 스포츠·레이싱 UI를 보강할 필요가 있다. 장식용3D 효과를 실제3D 게임 경험으로 세지 않는다.

엔진·구현 계열도 분리했다. 현재 등록군은 100-games의 vanilla JS/DOM/Canvas24개와 Cirulli2048·Jake Gordon Tetris·Off Line의 별도 JS 구현 각1개, Phaser1개, GameMaker HTML51개, Ebitengine/Go-WASM1개다. **독립 JS 구현 수가 곧 서로 다른 게임 엔진 수는 아니다.**

## 시연이 없는 10개와 수집 판정 기준

| 게임 | 주 장르 | 채택할 결과 |
|---|---|---|
| Flappy Bird | 이동·회피 | 실제 파이프5개 이상 통과 |
| Snake | 이동·경로 선택 | 사과4개 이상 획득 |
| Tetris(100-games) | 공간 퍼즐 | 실제 줄2개 이상 제거; drop 점수와 구분 |
| Tetris(Jake Gordon) | 공간 퍼즐 | 별도 구현에서 실제 줄2개 이상 제거 |
| Whack-a-Mole | 반응·조준 | 실제 타격8회 이상; 폭탄·빈 구멍 입력 제외 |
| Lunar Lander | 관성·비행 | 실제 안전 착륙1회 이상 |
| Piano Tiles | 리듬·반응 | 올바른 타일10개 이상 연속 처리 |
| Connect Four | 대전 보드게임 | 실제 승리 또는 별도 판독으로 확인한 무승부 |
| Sliding Puzzle | 계획 퍼즐 | reset/hint 없이 현재 퍼즐 해결 |
| Catch Falling | 추적·회피 | fruit points80 이상, 마지막 생명2 이상 |

이는 **앞으로 수집할 때의 목표 기준**이다. 이번 분류에서 해당 성공 시연을 새로 확보했다고 주장하지 않는다. 무한 게임의 양성 구간과 유한 퍼즐·대전의 완주를 구분하며, 단순 입력 승인이나 시작 성공을 성공 플레이로 바꾸지 않는다. 행동 선택은 공개 화면·조작 설명·실제 도구 결과에 근거하고, native 판독은 수집 후 채택/제외 검사에만 사용한다.

장르 보강 순서는 관성·비행/리듬/대전 보드의 빈 시연을 우선 채우고, 원본이 있는 스포츠·언어·카드를 실행 환경에 연결하면서 **별도 엔진·스타일의 플랫폼·주행·3D 게임을 병행 수집**하는 것으로 정리했다. 같은 컬렉션의 타이틀 수만 늘리지 않는다. 순수 무작위 결과에 의존하는 게임은 후순위다.

## 재현·전체 목록

```powershell
python scripts/inventory_game_genres.py --out .tools/game-inventory-v1
```

수집기나 게임을 실행하지 않는 읽기·분류 작업이다. 원본 archive SHA, 현재 runtime metadata SHA, 실제 train.jsonl SHA·행 수를 확인하고 다음 파일을 생성한다.

- `.tools/game-inventory-v1/summary.md`: 장르별 등록·SFT·보유 원본 수
- `.tools/game-inventory-v1/registered-games.csv`: 등록30개의 개별 장르·조작·구현 계열·시연 행 수
- `.tools/game-inventory-v1/owned-source-games.csv`: 원본106개 전체 목록
- `.tools/game-inventory-v1/inventory.json`: 출처·입력 해시·주 장르·보조 능력 태그·근거
- `.tools/game-inventory-v1/collection-plan.json`: 시연 없는10개와 장르별 추가 수집 목표, 아직 실행 전

Tiny Runner 테스트 fixture, 중복 복사본·구버전, 학습 묶음에서 제외한 Racer는 본 게임 수에 넣지 않았다. 생성된 데이터나 기존 학습 프로세스는 이번 분류에서 변경하지 않았다.
