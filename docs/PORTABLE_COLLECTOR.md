# 다른 PC에서 데이터 수집하기

이 문서는 초기 수집 전용 패키지 설명입니다. 현재는 [수집·정제·검증 통합 도구](DATA_TOOLKIT.md)를 사용하세요. GitHub의 `data/Start.cmd`가 통합 실행 진입점입니다.

이 배포본은 Windows 10/11 x64용 수집기와 고정 다운로드 목록입니다. Python/Git 설치 없이 사용합니다. 원본 데이터는 포함하지 않으며 GitHub/Hugging Face에서 직접 받습니다. 수집한 게임 코드는 실행하지 않습니다. Windows 기본 curl.exe를 사용합니다.

1. `GGA-Collector-Windows-x64.zip` 전체를 충분한 공간이 있는 드라이브에 압축 해제합니다. ZIP 안에서 바로 실행하지 마세요.
2. `Start.cmd`를 실행합니다. 기본 위치는 배포 폴더의 `downloads/data/raw/`입니다.
3. `Status.cmd`로 상태를 보고, 중단하려면 `Stop.cmd`를 실행합니다. 진행 중 네트워크 읽기가 끝날 때까지 기다립니다. 다시 `Start.cmd`를 실행하면 이어받습니다.
4. 재부팅 후 로그인 시 자동 재개하려면 **그 PC에서** `Enable-Autostart.cmd`를 한 번 실행합니다. 해제는 `Disable-Autostart.cmd`. 폴더를 옮길 때는 먼저 해제한 뒤 새 위치에서 다시 켭니다. 사용자 중지 상태는 로그인해도 유지됩니다.

현재 고정 목록: **5,284개 / 489,977,862,940바이트(약 490GB)**. 첫 시작에는 여유 공간 50GB를 포함해 **약 540GB 이상** 필요합니다. 대용량 데이터가 들어갈 NTFS 드라이브를 권장합니다. 인터넷 전송량도 약 490GB이며 속도에 따라 오래 걸립니다. 저장공간 부족이면 다운로드를 시작하지 않습니다.

`data/state/manifest.sqlite3`, `.part` 파일을 지우지 마세요. 정상 파일은 SHA-256/크기를 검사한 뒤 완료 처리하고, 중단된 다운로드는 서버가 Range를 지원하면 이어받습니다. 전원 종료 직전 미완료 쓰기 일부는 다시 받을 수 있습니다. 크기가 달라진 완료 파일은 재수집하지만, 매 재시작마다 기존 완료 파일 전체를 다시 해시하지는 않습니다. 오류가 반복되어 재시도가 소진되면 원인을 해결하고 `Retry.cmd`를 실행하세요.

이 패키지는 **공개 수집 원본을 재현**합니다. 이 PC의 정제본·전수 검사 결과·추가 복구한 Git LFS 객체·Kaggle 공식 파일·학습 모델은 포함하지 않습니다. Kaggle 공식 데이터는 해당 대회 페이지에서 직접 받아야 합니다. 공개 URL이 삭제되거나 접근 제한되면 수집이 실패할 수 있으므로 기존 원본의 영구 백업을 대체하지 않습니다. 라이선스는 각 원본의 조건을 따릅니다. 목록의 license 필드는 출처 메타데이터이며 재배포 권한 보증이 아닙니다.

## 명령줄

```powershell
.\GGA-Collector.exe plan
.\GGA-Collector.exe start --root "E:\GGA-downloads"
.\GGA-Collector.exe status --root "E:\GGA-downloads"
.\GGA-Collector.exe stop --root "E:\GGA-downloads"
.\GGA-Collector.exe retry --root "E:\GGA-downloads"
```

`--root`를 쓸 때는 모든 명령에 같은 경로를 지정하세요. 제공된 자동 시작은 기본 경로 전용입니다. `--workers 2`로 동시 다운로드 수를 줄일 수 있습니다. 기본 여유 공간은 `--reserve-gb 50`입니다. 서로 다른 다운로드 목록은 별도 출력 폴더를 사용하세요.

## 개발 / 빌드

저장소의 `scripts/portable_collect.py`가 기존 `scripts/collect.py`의 재개·검증 로직을 재사용합니다. `config/collection.lock.json`에는 고정 버전 URL, 크기, SHA-256만 포함하고 로컬 진행 상태나 인증 키는 포함하지 않습니다.

Windows x64 Python 3.11의 별도 가상환경에 PyInstaller 6.22.0을 설치하고 `python scripts/build_portable_collector.py`를 실행합니다. `--refresh-lock`은 로컬 수집 DB에서 목록을 새로 내보낼 때만 사용합니다. 결과는 `dist/`, 빌드 작업 파일은 `data/tools/collector-build/`에 저장됩니다. 배포 ZIP을 만든 뒤에는 `downloads/`가 들어가지 않았는지 확인하세요. 실행파일은 코드 서명되지 않았습니다.
