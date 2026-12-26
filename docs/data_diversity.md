# 게임 데이터 다양성 확장

후속 [성공 시연·장르 확장](genre_collection_round.md)을 완료했다. 아래는 첫140행 수집의 기록이며, 최신 묶음은 `.tools/genre-training-v1.zip`의35종2,682행·검증577행이다.

[보유 게임 장르 분류](game_genres.md)에 등록30개·보유 원본106개를 장르·구현 계열·SFT 유무로 대조했다. 시연이 없는10개의 수집 성공 기준과, 등록 전 원본에 이미 있는 스포츠·카드·창작 장르를 별도로 정리했다.

2026-12-24 로컬 수집 결과다. 최신 추가 SFT는 Memory·Target·Maze 3종에 집중돼 있었다. 이전 도구 시연은 15종 1,714행이 있지만, Blarglike·off_line은 각각 1행뿐이다. 게임 실행 코드와 유효한 학습 시연을 따로 집계한다.

| 항목 | 이번 결과 |
|---|---:|
| 추가 실행 환경 | 14개 |
| 기존 포함 실행 환경 | 30개, Cavebots 평가 전용 |
| 새 시연을 수집한 게임 | 4종 |
| 새 수집 판수 | 20판, 19판 양성 자료 채택 |
| 정제·문맥 중복 제거 후 새 SFT | 140행 |
| 새 검증 자료 | 32행, 3종 |
| 기존 시연과 합친 SFT | 19종 1,854행 |
| 실행 자산만 있고 SFT 정답이 없는 게임 | 10종 |

새 환경은 Flappy Bird, Snake, Tetris, Whack-a-Mole, Tic-Tac-Toe, Lunar Lander, Piano Tiles, Connect Four, Sliding Puzzle, Lights Out, Catch Falling, Cookie Clicker, Math Sprint와 별도 구현의 Tetris다. 14개 모두 실제 Chromium에서 초기 화면 → 플레이 상태 → 유효한 native 판독을 확인했다. 이는 시작 검사이며 전체 게임 판독기의 완전성이나 신경망 정책 성능을 검증한 것은 아니다.

13개는 이미 확보한 [100-games 고정 원본](https://github.com/NnopponS/100-games/tree/96857ba2d7d3fde6a3cc51e5e34ec808bb920165)을 재사용했다. 외형·엔진 편향을 줄이기 위해 [독립 Tetris 구현](https://github.com/jakesgordon/javascript-tetris/tree/e5c0c42f7dac0f3514a55eff656c6e22e95d68ed)도 68,604바이트 수집하고 등록했다. 파일별 SHA256·커밋·LICENSE를 보존한다. 검토한 Racer는 README에서 그래픽을 다른 게임에서 차용했다고 명시해 등록·학습 묶음에서 제외했고 음악은 다운로드하지 않았다. 새 환경 대부분이 같은 arcade 계열이므로 독립 엔진·시각 스타일 다양성은 여전히 부족하다.

## 실제 수집한 시연

| 게임 | 새 학습 행 | 검증 행 | 양성 판정 근거 |
|---|---:|---:|---|
| Lights Out | 43 | 17 | 5판 모두 모든 불 소등·종료, 7~16번 클릭 |
| Tic-Tac-Toe | 18 | 4 | 5판 모두 Unbeatable 상대 무승부·종료 |
| Math Sprint | 33 | 0 | 학습 4판에서 각각 9·7·5·5문제 연속 정답, 오답 0 |
| Cookie Clicker | 46 | 11 | 5판 모두 실제 생산량 0→11; 생산자 구매 전략은 포함하지 않음 |

CPU 스크립트 교사가 **공개 스크린샷·조작 설명·실제 도구 결과**로 행동을 정했다. Lights Out은 공개 격자를 GF(2)로 풀고, 틱택토는 화면의 X/O를 읽어 minimax를 사용했다. 산술은 OCR로 읽은 식과 답만 사용한다. native 상태는 수집 후 품질 검사에만 쓰며 모델 메시지에 넣지 않는다. 학습된 정책의 점수 개선이나 교사 호출별 인과적 기여도를 주장하지 않는다.

산술 OCR이 불확실해지면 중단한다. 앞서 정확히 실행한 양성 구간만 유지했다. 검증 시드는 첫 식부터 판독이 불확실해 해당 판 전체를 제외했다. 따라서 산술의 별도 검증 자료는 아직 없다. 상대 애니메이션·같은 식을 기다리는 collector-side skip은 SFT 정답으로 넣지 않았다. `scene_snapshot`, `find_ui`, 실제 시작 입력, `verify_transition`, `effect`의 실제 실행 문맥도 보존하되 반복 조회로 행 수를 부풀리지 않았다.

train/validation은 처음부터 시드를 분리하고, train과 겹치는 공개 문맥을 검증에서 제외했다. 최종 140/32행은 전체 교사 응답 수보다 적다. 20판 모두 runtime fallback·거부 입력은 0회다. 픽셀 교사는 현재 800×900의 확인한 레이아웃만 지원하며, 범용 UI 검출기를 구현한 것은 아니다.

## 파일

- 원본·등록 게임: `external_games/diversity-v1/games/`
- 별도 원본: `external_games/independent-v1/javascript-tetris/upstream/`
- 원본 수집·판별 기록: `.tools/diverse-demonstrations-v1/episodes/`
- 새 정제 시연: `.tools/diverse-demonstrations-v1/train.jsonl`, `validation.jsonl`, `images/`
- 시작 검사: `.tools/diverse-games-check-v2/report.json`
- 학습용 통합 묶음: `.tools/diversity-training-v2.zip`
- 통합 정답: `.tools/diversity-training-v2/data/`
- 실행 자산: `.tools/diversity-training-v2/game-runtime/`
- 게임별 부족분·행 수: `.tools/diversity-training-v2/coverage.json`
- 설정 템플릿: `.tools/diversity-training-v2/config/sft-diversity.template.json`

생성물은 Git에서 제외한다. 기존 실행 자산·정책·원격 학습 프로세스는 변경하지 않았다. 490GB 수집기도 실행하지 않았다. 이번에 GPU 학습은 시작하지 않았다.

## 재수집과 검증

저장소 루트에서 필요한 NumPy·Pillow·Playwright 환경과 Chromium을 사용한다. OCR은 `requirements-perception.txt`에 맞춘 별도 Python과 `.tools/perception/bundle`의 검증된 로컬 모델을 사용한다. 학습용 CUDA 환경에 OCR 패키지를 덮어 설치하지 않는다.

```powershell
python scripts/prepare_diverse_games.py
python scripts/fetch_diversity_sources.py
python scripts/check_diverse_games.py --out .tools/diverse-games-check-v3
python scripts/collect_diverse_demonstrations.py --out .tools/diverse-demonstrations-v2 --train-seeds 4 --validation-seeds 1 --seed-base 2070000
```

`prepare_diverse_games`는 약 1.5MB의 기존 고정 archive를 SHA 확인 후 사용하며 다운로드하지 않는다. `fetch_diversity_sources`는 lock의 작은 파일 허용 목록만 받으며, 이미 있으면 SHA만 확인한다. 소스·설정·게임 해시가 바뀌면 같은 수집 출력으로의 재개를 거부한다. 완료된 episode는 원본을 보존하며 재사용한다. 수집 당시 코드·설정의 사본은 `provenance/`에 보존한다. 첫 배치 이후 Snake의 0점 사망 판독과 독립 Tetris의 초기 메뉴 판독을 별도 버전으로 수정했다. 이 두 게임의 양성 시연은 첫 배치에 포함되지 않는다.

통합 묶음을 재생성하려면 `python scripts/package_diverse_training.py --out .tools/diversity-training-v3`을 사용한다. 기존 출력은 덮어쓰지 않는다. 데이터 SHA·정답 스키마·하네스 버전·이미지·검증 시드·실행 자산 preflight를 통과해야 ZIP을 만든다.

## 다음 SFT 연결 시 주의할 실제 설정

기존 노트북에 ZIP만 연결하면 게임 목록은 자동 확장되지 않는다. 통합 묶음의 `data/`를 읽고 `game-runtime/`을 선택한 뒤 설정 템플릿의 게임 목록과 도구 설정을 실행 설정에 적용해야 한다. `model`과 `initial_checkpoint`에는 **실제 정책1110과 일치하는 Qwen3-VL-4B-Thinking 모델·체크포인트 경로**를 지정한다. 템플릿의 경로는 자리표시자이며 새 base로 자동 대체하지 않는다. SFT 후 평가만 설정했고 PPO는 선택하지 않았다.

기존 `require_all_games=True` 검사는 정확히 15개만 허용하므로 확장 템플릿에서는 이를 `False`로 두고, 패키저가 원래 15개를 모두 보존했는지 별도로 검사한다. 29개 학습 환경을 선언하지만 정답이 있는 것은 19종이다. Cavebots는 평가 전용이다. 도구 조회 자료를 무조건 버리는 이전 `grounded_experiment.retention_rows` 대신 `interaction_tools=True`인 전체 SFT 경로를 사용한다.

각 게임은 원본을 모두 방문하되 복습 목표를 가용 정답의 2배·최대 128로 제한한다. 기존 1행 게임이 최대 게임 수에 맞춰 수백 번 복제되는 일을 피한다. Blarglike·off_line 각 1행과 새 게임 10종의 시연 부족은 여전히 남아 있다. 다음 수집은 이 부족분과 다른 엔진·스타일에 우선 배정해야 한다.
