# 재시작 시 작업 인계

## 이후 작업 폴더 지정 (사용자 지시)

모든 후속 프로젝트 작업은 `D:\files\github\Generalist-Gaming-Agent`에서 수행한다. `AGENTS.md`에 명시했고 이전 폴더에는 초기 cwd가 남아 있는 채팅을 위한 경로 안내용 `AGENTS.md`만 두었다. 각 shell 호출에 새 경로를 workdir로 명시한다. 앱 프로젝트 등록은 아직 이전 경로를 가리키며 앱 화면 캡처가 두 번 시간 초과되어 이번 설정 변경에서 UI 연결까지 갱신하지는 못했다. 프로젝트 파일·수집기·자동 로그인 재개는 새 경로를 사용한다.

## 프로젝트 이동 (2026-12-07)

현재 프로젝트 루트는 **`D:\files\github\Generalist-Gaming-Agent`**다. 이전 `gaimu_agento`의 모든 파일을 같은 드라이브 안에서 이동했으며 이동 직후 **5,322개 파일 / 228,814,211,692바이트**의 경로와 크기가 모두 일치함을 확인했다(전체 재해시는 아님). 이동 목록은 `data/state/relocation_inventory.json`. 대상 저장소의 기존 `.git`과 LICENSE는 유지했고 기존 README는 `README.repository-original.md`에 보존했다.

Windows 로그인 바로가기, 가상환경 활성화/실행 스크립트, 백업 위치 포인터, 게임 소스 인덱스 경로를 갱신했다. 과거 보고서/로그 안의 이전 경로는 역사적 기록이며 실제 파일은 현재 루트 아래 같은 상대 경로에 있다. 수집기를 정지한 뒤 이동했으므로 `.part`와 SQLite 상태가 함께 보존된다. 이후 작업과 명령은 반드시 현재 루트에서 수행한다.

## 다섯 번째 확장: 현재 상태 (2026-12-07)

5차 완료 확인(06:42 UTC): 신규 GitHub **183 ZIP**과 ARACHNID **6파일**, 총 **189파일 / 114,739,616바이트 전부 저장 완료**. 전체 대기열 확정 크기 **463,313,112,951바이트**. 기존 완료 970파일의 manifest 해시와 파일 크기 보존 확인. ARACHNID **2,831행 전부 파싱**, 정확히 동일한 행 중복 없음, 상태/다음 상태 JSON·유한 보상·종료 bool 검증. 실제 action 값은 down/left/none/right/up, terminal 1개. 원본 제공자의 인간 플레이 주장은 별도 검증하지 않았다. 게임 소스 인덱스 **2,309후보 / 2,119고유 파일 해시**이며 실제 게임 개수가 아니다. 신규 183 ZIP의 커밋·MIT·완료 상태도 선정 목록과 대조 완료. 06:42:45 UTC 기준 기존 전송 오류의 재시도 상태도 해소됐고 수집기 running, 동시 4파일 유지. 로그인 자동 재개 바로가기 존재 및 STOP 없음 확인.

사용자의 "더더" 요청으로 MIT 라이선스를 검증한 GitHub 게임 저장소 **183개**와 `webxos/arachnid_RL` **6파일**을 추가했다. 총 **5,244파일 / GitHub 256개 저장소 + HF 10개 데이터셋**. 아래 1~4차 수치는 과거 이력이다. 상한 465 GB, 최소 여유 80 GB, 동시 4개 유지. 새 저장소 후보 185개 중 2개는 예상 MIT 원문을 확인하지 못해 제외했다. 목록/사유는 `research/expansion5_verified.json`.

ARACHNID는 제공자가 인간 플레이에서 수집했다고 설명한 상태·행동·보상·다음 상태·종료 신호 JSONL이다. 이미지 시연이 아니며 `human_reported_symbolic_game_transitions`로 분류한다. 6파일은 train.jsonl, 게임 HTML, README, LICENSE 및 메타데이터 2개. 중복 형식 CSV는 제외했다. 게임 HTML과 다운로드한 코드의 실행은 하지 않는다. `data/train.jsonl`처럼 파일명에 하이픈이 없는 split도 보존하도록 infer_split을 수정했고 기존 12개 복구/선택 테스트 통과.

백업 위치는 `data/state/expansion5_backup.txt`에 저장. SQLite online backup 사용. `python scripts/report_expansion5.py`는 기존 ID/완료 파일 보존, 새 다운로드 수, 디스크 예상 여유, ARACHNID JSONL 전체 구조 검사를 수행하고 `data/state/expansion5_report.json`에 저장한다. 진행 수치는 `status.json`에서 확인. 전체 용량은 신규 ZIP 완료 후 확정한다. GitHub ZIP은 환경 코드이며 시연 데이터로 세지 않는다. 실행 가능 여부 미검증.

다운로더는 숨김 백그라운드에서 기존 대기열과 새 자료를 이어받는다. 로그인 자동 재개 유지. PID는 `launcher.pid`; STOP은 사용자 중단 요청 시 유지한다. 코드 소스 중복 후보는 `python scripts/inventory.py`로 인덱스화하며 후보 수를 실제 게임 수로 표현하지 않는다.

## 네 번째 확장: 현재 상태 (2026-12-07)

4차 최종 확인(06:00 UTC): 신규 GitHub 48 ZIP + BabyAI 326 Parquet **총 374파일 모두 다운로드 완료**, 추가 2,426,615,078바이트. BabyAI 전체 footer와 행동 배열 길이 집계 결과 **3,720,000 에피소드 행 / 122,924,780 행동 단계**이며 중복 제거 전 원본 기록 수다. 39종 과제 모두 최대 4에피소드의 지시문·관측·행동·보상 길이 표본 검사 통과. 결과 `data/state/babyai_validation.json`. 원본 SHA256 대조는 다운로더가 수행했다. 게임 코드 인덱스는 1,933후보/1,747고유 소스 해시(게임 개수 아님). 전체 수집기는 오류 없이 기존 대기열을 계속 처리 중이다.

사용자의 "더 수집해 더" 요청으로 BabyAI 39종 과제의 train 326파일(2,391,725,839바이트)과 MIT 라이선스를 검증한 GitHub 저장소 48개를 추가했다. 현재 총 5,055파일 / 463.198 GB, GitHub 73개 + HF 9개. 아래 1~3차 기록의 용량과 저장소 수는 과거 이력이다. 상한 465 GB, 여유 80 GB 유지. 기존 대기열까지 고려한 추가 가능 공간이 약 4 GB뿐이라 작은 게임 환경과 BabyAI를 우선 선정했다.

BabyAI는 이미지가 아니라 지시문, 상징 관측, 이산 행동, 보상이며 `expert_symbolic_instruction_action_trajectories`로 구별한다. JAT config는 patterns로 Atari/BabyAI train만 선택한다. 기존 Atari 152파일이 모두 유지됨을 확인했다. 기존 완료 562파일의 manifest SHA256과 실물 크기 보존 확인(전체 파일 재해시는 아님). `data/state/backups/before_expansion4_20261207_145039`에 SQLite online backup과 이전 설정 보관.

GitHub 신규 48개 ZIP은 모두 다운로드 완료했다. 검증 정보는 `research/expansion4_verified.json`, 각 소스 라이선스와 고정 커밋은 provenance에 저장. 검증된 revision을 config에서 지정할 수 있게 했고 40자리 Git SHA만 허용한다. `purpose_by_prefix`로 혼합 데이터셋의 도메인 용도를 분리한다. 12개 기존 복구/선택 테스트 통과, 실제 pinned JAT tree로 선택 확대가 추가적이며 test를 포함하지 않는지 확인했다.

`python scripts/report_expansion4.py`는 당시 보존·용량 현황을 갱신하고 `.venv/Scripts/python.exe scripts/inspect_babyai.py`는 완료 BabyAI 파일의 footer 및 과제당 최대 4에피소드를 검사한다. 해시는 다운로더에서 원본 SHA256과 대조하며 표본 검사기는 manifest 결과를 확인한다. `python scripts/inventory.py`로 코드 후보 인덱스를 갱신한다. 후보 파일 수는 게임 수가 아니며 게임 실행은 미검증. 다운로드 데이터의 코드를 실행하지 않았다.

수집기는 숨김 백그라운드 실행 중이고 로그인 자동 재개 바로가기 유지. 최신 PID/status는 `data/state/launcher.pid`, `status.json` 확인. 사용자 수동 중단 요청은 존중한다.

## 최신 상태: 3차 추가 수집 (2026-12-07)

사용자가 다시 "더 많은 데이터를 수집해 줘"라고 요청해 총 **4,681파일 / 약 460 GB**, GitHub **25개 저장소** + Hugging Face **9개 데이터셋**으로 확장했다. 상한 **465 GB**, 최소 디스크 여유 **80 GB**, 동시 다운로드 **4개**. 아래 1·2차 기록의 380 GB/17개 저장소 수치는 이력이며 현재 설정은 `config/sources.json`이다.

이번 추가: GameplayCaptions 66.66 GB(화면·모델 생성 설명, 원본 validation split 유지), Gameplay_Images 2.69 GB(10개 게임 이미지 분류), Gameplay-Walkthrough-QA train 0.85 GB(bad_jsons 제외, 영상 자체 미다운로드), competitive-game-dataset 7.54 GB(체스/커넥트포/틱택토의 텍스트 행동·평가), playable-05 약 3.3 MB(게임 코드 예제). 모두 기존 화면-행동 시연과 `purpose`를 구분한다.

GitHub 추가 8개: sausi-7/games, mashukui/web-games, Rysm/html-minigames, lemonade-sdk/playable-data, iamkun/tower_game, dmcinnes/HTML5-Asteroids, lance-ying/aigamestore, kunjgit/GameZone. 라이선스 원문과 리비전 보존. 개별 ZIP 다운로드 제한은 3 GB로 올렸고, 전체 용량 예약에도 같은 값을 적용한다. GameZone은 큰 저장소라 다운로드/ZIP 검사에 시간이 걸린다.

12개 복구·선택 테스트 통과. HF의 한 항목 라이선스 리스트를 처리하되 복수 라이선스는 자동 승인하지 않는다. 새 파일의 validation/test split을 파일명에서도 인식해 보존한다. `data/state/backups/before_expansion3_20261207_143915/`에 확대 전 DB와 설정 백업. 보존 검증은 `data/state/expansion3_report.json`.

새 보조 데이터 표본 검사: `.venv/Scripts/python.exe scripts/inspect_expansion.py`. 결과는 `data/state/expansion3_sample_validation.json`. JSONL 222행 전체 구문 확인, 다른 형식은 첫 완료 샤드의 스키마와 최대 4행 표본 검사다. 코드 데이터는 실행하지 않는다. 이미지 중복 제거/모델 품질 필터링/학습 형식 변환은 미수행.

기존 Procgen miner 3.19 GB 샤드 다운로드 및 원본 SHA256 검증, 실제 8행 내용 검증도 이번 턴에 완료했다(`sample_validation.json`). 최신 진행은 항상 `status.json`에서 확인하고, 완료 용량과 `.part` 포함 용량을 구분한다. 자동 로그인 재개 유지. 사용자 중단 표시 STOP은 존중한다.

3차 인계 직전 GitHub 25개 ZIP **전부 완료**(GameZone 포함). 신규 HF 5종 모두 첫 완료 파일 내용 표본 검사 통과. Q&A 표본 JSON 4/4 파싱 성공, Playable JSONL 222행 전체 파싱. 환경 인덱스 1,797개 후보 파일/1,612개 고유 소스 해시이며 실제 게임 수는 아니다. 확정 대기열 용량과 보존 검증은 `expansion3_report.json`을 따른다. 수집기는 백그라운드에서 계속 작동 중이다.

## 1·2차 수집 이력과 운영 참고

사용자 요청: Kaggle Generalist Gaming Agent를 위해 GitHub 등에서 대량 공개 데이터를 모으고, 컴퓨터가 꺼져도 저장된 상태로 계속할 것.

현재 작업은 `scripts/collect.py`와 `config/sources.json`에 구현돼 있다. 먼저 `python scripts/collect.py status`와 `data/state/status.json`의 시각을 확인한다. 다운로드 프로세스는 `data/state/launcher.pid`를 참고한다. 새 다운로드를 무작정 만들거나 완료 파일을 삭제하지 않는다.

추가 요청 "훨씬 많은 데이터를 추가해 줘"에 따라 대기열을 **4,495파일 / 약 380.4 GB**로 확대했다. JAT Atari train 57게임 152파일(60.17 GB) 전체, EpicPinkPenguin/procgen 16게임 train 34파일(278.91 GB), p-doom/coinrun-dataset train 및 메타데이터 3,858파일(39.99 GB), Small Worlds 434파일(0.98 GB), GitHub ZIP 17개. CoinRun은 무작위 정책 기록으로 전문가 시연과 구별한다. GitHub 중 p-doom/jasmine은 포맷 로더 참고 코드다. 공식 대회 원본 데이터는 별도로 다운로드하지 않았다.

상한 400 GB, 최소 여유 80 GB, 동시 4파일. 소스 설정 fingerprint가 달라지면 고정 리비전 파일 목록에서 추가 선택한다. 완료 파일을 재다운로드하거나 최신 리비전으로 바꾸지 않는다. 확대 전 DB 백업은 `data/state/backups/before_expansion_20261207_133528/`에 보관했다. 기존 완료 기록 480개 해시 유지 검증 완료.

중단 상태는 `data/state/STOP`. 사용자가 중단했다면 임의로 삭제하지 않는다. 재개 지시를 받으면 `scripts/Start-Collector.ps1 -Resume`. Windows 로그인 시 자동 재개 바로가기를 설치했다. Codex가 닫혀도 Python 백그라운드 프로세스는 별도로 실행된다. 전원이 꺼져 있는 동안은 실행되지 않는다.

수집 종료 후 필요한 후속 작업: 완료/실패 수 확인, NPZ/Parquet 내용 검증과 정확한 에피소드·프레임 통계, 게임 환경 실행 검증, 대회 동작 스키마에 맞춘 변환. 게임 ZIP을 전문가 시연으로 잘못 집계하지 말 것. 검증/test 데이터의 학습 혼합 금지. 라이선스/출처/리비전은 `data/provenance/`에서 유지한다.

검증 완료: 로컬 HTTP 복구 테스트 5개 통과. 실제 수집 프로세스를 강제 종료한 후 동일 시작 스크립트로 재실행, Atari Alien 샤드를 HTTP 206으로 33,554,432바이트부터 이어받아 430,902,882바이트 완성 및 원본 SHA256 일치 확인. 증거 `data/state/restart_test.json`.

확대 이후 검증 총 10개 통과. 기존 Python의 GitHub codeload 인증서 체인 오류를 해결하기 위해 GitHub ZIP에 한해 Windows Schannel curl을 사용한다. TLS 검증 유지. 완성된 ZIP `.part`가 있으면 CRC를 검증해 네트워크 요청 없이 완료 처리한다. HF는 기존 urllib + SHA256 경로 유지.

확대 요청 마무리 시점: GitHub 17개 저장소 전부 완료. 새 CoinRun metadata/README/첫 ArrayRecord 샤드 완료 및 SHA 검증. Procgen 대형 샤드 4개 동시 다운로드 중. 최소 샤드도 약 3.19 GB여서 완료 파일 수가 한동안 그대로일 수 있으므로 `downloaded_bytes`와 각 active.bytes도 확인할 것. Procgen miner 두 번째 train shard의 원격 Parquet footer를 범위 요청으로 읽어 1,800,000행과 관측/행동/보상/종료 필드 확인; 이는 전체 샤드 내용·해시 검증 완료를 뜻하지 않는다. `data/state/procgen_footer_validation.json` 참고. 해당 샤드가 완료되면 `.venv/Scripts/python.exe scripts/inspect_samples.py`로 8행 실제 내용 표본 검증 가능.

환경 인덱스는 후보 소스 742개/중복 제거 소스 해시 638개. 프레임워크·미니 작업과 변형도 포함되며 638개 서로 다른 검증 완료 게임을 의미하지 않는다. 자동 로그인 재개 바로가기 유지. 수집은 약 380.395 GB까지 백그라운드로 계속 진행한다.

샘플 내용 검증: Small Worlds 첫 train shard 200에피소드/13,962프레임. Atari Breakout shard 32에피소드/430,710개 행동·보상 step. `data/state/sample_validation.json` 참고. 이는 전체 데이터 통계가 아니다. `.venv`에 numpy 2.0.2, pyarrow 21.0.0 설치됨: `.venv/Scripts/python.exe scripts/inspect_samples.py`로 재검증 가능. 다운로드 수집기는 시스템 Python 표준 라이브러리만 사용한다.

수집 중 상태로 사용자에게 인계했다. 마지막 숫자 대신 반드시 상태 파일의 최신 수치를 조회할 것. 시작 프로그램 바로가기 확인 완료. 전원 복구 후 LG 로그인 시 재개하며, 사용자에게 추가 로그인/승인/토큰을 요청할 필요는 없다.
