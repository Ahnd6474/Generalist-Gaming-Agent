# 외부 게임 수집 폴더

학습에 사용할 외부 게임 원본을 게임별 하위 폴더에 보관합니다.

```text
external_games/<game_name>/
  web_build/       # index.html과 필요한 로컬 자산
  reader.js        # 점수·상태 판독 JavaScript 함수 본문
  SOURCE.md        # 원본 URL, 버전/커밋, 라이선스, 목표와 조작법
  LICENSE          # 원본 라이선스 파일
```

이 폴더의 게임 파일은 Git에서 제외합니다. 등록한 실행 복사본은 `data/games/`,
플레이 기록은 `data/trajectories/`에서 관리합니다.

저장소 루트에서 등록·수집하세요.

```powershell
uv run python -m training import --source external_games/my_game/web_build --id my_game_v1 --reader external_games/my_game/reader.js --description "Game objective" --controls "Arrow keys" --license MIT --reference 100 --family my_game --split train
uv run python -m training collect --games my_game_v1 --seconds 30
```

명령의 설명·조작법·라이선스·점수 기준은 실제 게임에 맞게 바꿉니다.
현재 학습·평가 흐름은 [전체 게임 파이프라인](../docs/game_pipeline.md),
등록·수집 명령의 이전 설명은 [보관된 학습 기반 사용법](../archive/2026-12-22/docs/training.md)을 참고하세요.
