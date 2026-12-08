# 수집부터 정제·검증까지

Windows 10/11 x64에서 `Start.cmd`를 실행하세요. Python, Git, WSL 설치 없이 공개 원본 수집 → 전수 검사 → 복구/제외 → 정제 → 재검증까지 진행합니다. 인터넷 연결과 Windows 기본 curl이 필요합니다. 저장소 전체를 ZIP으로 받거나 clone한 뒤 사용하세요. 분할 파일 한 개만 받아서는 실행할 수 없습니다.

- `Start.cmd`: 다운로드부터 최종 준비까지 실행/재개
- 일시적 네트워크 오류로 재시도가 소진되면 원인을 해결한 뒤 `Start.cmd`를 다시 실행하세요. 수동 실행은 미완료 파일의 재시도 횟수를 초기화하며 완료 파일은 유지합니다.
- `Process.cmd`: 수집이 완료된 파일을 정리·검증
- `Verify.cmd`: 원본 SHA256과 내용 전수 검사를 강제로 다시 수행하고 정제본 재검증
- `Status.cmd`: 현재 단계·완료량·오류 표시
- `Stop.cmd`: 중단 요청. 수집은 이어받고, 검사는 미완료 파일/단계부터 다시 실행합니다. 현재 정제 단계는 끝날 때까지 기다릴 수 있습니다.
- `Enable-Autostart.cmd` / `Disable-Autostart.cmd`: 이 PC에서 로그인할 때 자동으로 이어서 실행하도록 설정/해제. Stop 요청은 자동 실행에서도 유지됩니다. 폴더 이동 전 해제 후 새 위치에서 재설정하세요.
- `Collect-Only.cmd`: 수집만 실행. `Plan.cmd`: 다운로드 계획만 표시

대상은 5,284파일 / 489,977,862,940바이트(약 490GB)입니다. 최초 다운로드에 50GB 여유를 더해 약 540GB가 필요하며, 정제본·복구 객체를 위해 **550GB 이상 여유가 있는 NTFS 디스크**를 권장합니다. 16GB 이상 RAM을 권장하며 기본 동시 처리 수는 2개입니다. 전체 검사에는 많은 시간이 걸립니다. 외부 URL 삭제/접근 제한, 디스크 부족, 수정할 근거가 없는 손상은 오류로 남기며 준비 완료로 표시하지 않습니다.

## 결과 위치

모든 결과는 이 README가 있는 `data` 폴더에 생성됩니다.

| 위치 | 내용 |
| --- | --- |
| `raw/` | 고정 버전 공개 원본 |
| `audit/` | 파일별 SHA256·내용 검사, 오류/제외/복구 근거 |
| `curated/catalog.jsonl` | 검증된 소스 목록, split, 정제 overlay 참조 |
| `curated/miniwob/records.jsonl.gz`, `images/` | 중복/잘못된 항목을 제외한 JPEG·행동 후보 쌍 |
| `curated/github/`, `environments/` | 복구 가능한 게임 아카이브/에셋의 수정본 |
| `curated/verification.json` | 정제본 재검증 결과 |
| `audit/completion_summary.json` | 전체 범위·미해결 오류·검증 한계 |
| `state/logs/`, `state/pipeline.json` | 단계별 로그와 재시작 상태 |
| **`READY.json`** | 모든 필수 단계와 최종 완료 조건이 통과했을 때만 생성 |

정제본은 원본을 보존하면서 잘못된 행을 제외하거나 근거 있는 수정을 적용합니다. 학습 시 `scripts/curated_data.py`의 `iter_records`로 catalog의 overlay와 split을 적용하고, GUI 후보는 gzip JSONL과 그 안의 `image.path`를 사용하세요. JSONL의 이미지 경로는 `data` 기준입니다. 검증되지 않은 raw 자료를 catalog 대신 바로 학습에 넣지 마세요.

Atari/Procgen/BabyAI 등은 각 원래 행동 공간을 유지합니다. 모두를 Kaggle의 통합 행동 라벨로 변환했다는 의미가 아닙니다. GUI 후보는 검토한 공식 코드의 해시를 고정해 스키마/정적 검사를 수행하지만, 게임 플레이의 시간·키 유지 상태·성공 여부까지 검증한 것은 아닙니다. Kaggle 공식 데이터 및 게임 에셋은 배포하지 않으며, 대회에서 별도로 받습니다. 공식 ZIP 없이도 공개 데이터 정제에는 동봉한 검토 코드만 사용합니다.

CoinRun은 고정 목록에 있는 ArrayRecord v1의 simple/Zstd 형식을 Windows에서 직접 읽습니다. 원본 전체 SHA256을 먼저 검사하고 레코드·RGB 길이·행동·footer 수량을 대조합니다. 지원하지 않는 인코딩은 오류로 처리합니다. Riegeli 내부 HighwayHash는 별도로 재계산하지 않습니다.

## GitHub에 들어가는 것

`collector/`의 실행 패키지 조각·체크섬·실행기와 이 사용법만 관리합니다. 조각을 합쳐 SHA256을 확인한 뒤 `.runtime/`에 자동으로 풀어 실행합니다. 실제 데이터·실행 로그·환경은 Git에서 제외됩니다. 분할은 실행 패키지 배포용이며 원본 데이터 압축본이 아닙니다.

빌드: Windows x64 Python 3.11에서 `requirements-toolkit.txt` 설치 후 `python scripts/build_data_toolkit.py`. 출력 ZIP은 `dist/`, 게시용 data 폴더는 `.tools/publish-data/`입니다. 배포 빌드에 원본 데이터나 인증 키는 포함하지 않습니다.
