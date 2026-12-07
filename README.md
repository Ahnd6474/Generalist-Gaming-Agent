# Generalist Gaming Agent 공개 데이터 수집

프로젝트 위치: **`D:\files\github\Generalist-Gaming-Agent`**. 기존 폴더의 코드·데이터·상태·가상환경을 모두 이동했고 자동 이어받기 경로도 갱신했다. 대상 저장소의 원래 README는 `README.repository-original.md`에 보존했다.

2026-12-07 시작. 공식 대회 안내에서 **무료·공개 외부 데이터 및 사전학습 모델 사용 허용**을 확인했다. 공식 페이지 사본은 `research/overview.md`, `research/data.md`, `research/rules.md`에 보관한다.

## 현재 수집 범위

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

Windows 시작 프로그램에 `GGA Data Collector.lnk`를 등록했다. **컴퓨터를 켜고 LG 계정으로 로그인하면** 숨김 창으로 자동 재개한다. 컴퓨터가 꺼진 동안에는 다운로드할 수 없다. 로그인 없이 부팅 시 실행하는 서비스는 아니다. 등록 경로는 `data/state/autostart-path.txt`에 있다. 자동 실행을 해제하려면 해당 바로가기를 삭제한다.

## 저장 구조와 복구

- `data/raw/github/`: 원본 저장소 ZIP, 커밋 고정.
- `data/raw/huggingface/`: 원본 NPZ/Parquet/JSON, 데이터셋 리비전 고정.
- `data/provenance/`: 라이선스, 데이터 카드, 전체 파일 목록, 출처 메타데이터.
- `data/state/manifest.sqlite3`: 파일별 대기열·시도 횟수·용량·SHA256·오류. WAL 및 FULL 동기화.
- `data/state/status.json`: 2초 간격 진행 스냅샷. `updated_utc`가 오래되었다면 프로세스 종료 여부를 확인한다.
- `data/state/manifest.json`: 사람이 읽을 수 있는 대기열 사본.
- `data/state/collector.stdout.log`, `collector.stderr.log`: 실행 로그.
- `data/state/environment_inventory.json`: 소스 파일 후보 목록. 실제 플레이 가능 여부를 검증한 목록은 아니다.

Hugging Face 다운로드는 `.part` 파일에 8 MiB 블록마다 flush/fsync한다. GitHub ZIP은 curl의 부분 파일에 저장하고 완료 시 fsync한다. 중단 후 HTTP Range가 지원되면 이어받고, 서버가 무시하면 해당 파일만 처음부터 다시 받는다. 완료 전 파일 크기와 Hugging Face LFS SHA256을 검사한다. GitHub ZIP은 ZIP CRC 검사와 현지 SHA256을 기록한다. 완료 파일을 원자적으로 이름 변경한 후 DB에 완료 표시한다. 중복 프로세스는 OS 파일 잠금으로 막는다. 네트워크 오류는 최대 8회, 지수적으로 간격을 늘려 재시도한다. 소스 설정이 바뀌면 고정 리비전에서 추가 파일을 찾아 대기열에 넣고 기존 완료 기록은 보존한다.

NPZ는 `numpy.load(path, allow_pickle=False)`로 읽는다. Parquet는 별도 환경의 PyArrow/Datasets 등으로 읽는다. Atari는 train 파일만 수집하며, 자체 일반화 검증을 만들 때는 프레임 무작위 분할 대신 **게임 단위**로 학습/검증을 분리한다. Small Worlds의 test와 probe는 학습에 섞지 않는다. 게임 소스 파일 수, 에피소드 수, 프레임 수는 서로 다른 단위다.

Procgen도 train만 수집한다. CoinRun은 Procgen에 포함되는 게임이므로 별도의 새 게임으로 중복 집계하지 않는다. CoinRun은 ArrayRecord 포맷이며 Jasmine 저장소의 로더와 지원 실행 환경이 필요하다. 현재 대회 학습용 통합 포맷 변환은 수행하지 않았다.

새 보조 데이터는 용도별 `purpose` 필드로 구분한다. 화면 분류·캡션, 텍스트 공략, 보드게임 전략, 게임 코드 예제를 시각적 행동 시연으로 합산하지 않는다. Gameplay Captions의 원본 `validation` 이름과 보드게임의 원본 게임별 구분을 유지한다. 이미지 수준 중복 제거와 학습 품질 필터링은 아직 수행하지 않았다.

## 검증

```powershell
python -m unittest discover -s tests -v
```

Range 재개, Range 무시 서버, 잘못된 Content-Range, 손상 파일 격리, 쓰기 후 강제 예외로 인한 중단·재개를 로컬 HTTP 서버로 검증한다.

세 번째 확대 후 총 **12개 테스트** 통과: 네이티브 curl 이어받기, 완료 ZIP 복구, 게임별 균형 선택, 용량 확대 시 추가 선택, 라이선스 리스트 처리, 원본 validation/test 분리도 포함한다. 두 번째 확대 전 완료 파일 480개의 기록·해시 보존은 `data/state/expansion_report.json`, 세 번째 확대 전 보존 검증은 `data/state/expansion3_report.json`에 기록한다.

실제 샤드 내용의 표본 검증은 `scripts/inspect_samples.py`가 담당한다. 선택적 의존성은 `requirements-inspect.txt`에 있으며 수집기에는 필요 없다. 결과는 `data/state/sample_validation.json`에 저장된다. 데이터 카드의 자료형을 가정하지 말고 실제 스키마를 따른다.

세 번째 확대 데이터 표본은 `.venv/Scripts/python.exe scripts/inspect_expansion.py`로 확인한다. 원본 코드 실행 없이 Parquet/Arrow 스키마와 최대 4행, JSONL 구문을 검사하고 `data/state/expansion3_sample_validation.json`에 결과를 저장한다. 전체 파일 SHA256 검증과 표본 내용 검증은 별개다.
