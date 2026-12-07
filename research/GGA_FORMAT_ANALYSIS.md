# GGA 데이터 형식과 수집 적합성

2026-12-07. 사용자가 받은 **`data/official/generalist-gaming-agent.zip`을 직접 검사**했다. 371,519,427바이트, ZIP 항목 725개, 전체 CRC 통과. SHA256: `4389ccac9f11cadcd38c4a4cfd1fd742e86c602c0cd0381c607087a9e32301bb`. 공식 `dataset_provenance.json`의 harness commit은 `5069720c6bd5b522081fedc2257be4952b14ae92`, 실제 protocol/server의 **API_VERSION은 1.3**이다. 근거는 원본 코드, `games.json`, [Kaggle 공식 Data 설명](https://www.kaggle.com/competitions/generalist-gaming-agent/data), 각 제공자의 데이터 카드 및 실제 다운로드 파일이다.

## 대회에서 제공하는 것

대량의 정답 행동 학습표가 아니라 `gga/` 실행 환경·인터페이스, `assets/` 공개 연습 게임 4개, `kaggle_evaluation/` 제출 서버, `kit/` 오프라인 의존성을 제공한다. 학습용 CSV 컬럼에 맞추는 대회가 아니다.

| 항목 | 공개 명세 | 데이터 준비에 미치는 영향 |
|---|---|---|
| 화면 | `obs.image`: 뷰포트 크기의 JPEG | 원본 크기를 보존하고 좌표 변환은 그 크기를 기준으로 한다. |
| 시간 문맥 | `obs.frames`, 최대 8장의 `obs.history` | 순서·에피소드 경계를 보존한다. 독립 이미지에 가짜 시간축을 붙이지 않는다. |
| 설명 | `obs.info`에 목표·조작법·남은 시간·화면 크기 | 과제 지시문과 게임별 조작 의미를 함께 저장한다. |
| 반환값 | `Action(tool=..., params={...})` | 외부 정수 행동이나 GUI 도구 이름을 그대로 제출할 수 없다. |
| 도구 | click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait, sequence, skip | 원본 `tools(width,height)`와 `check_action`에서 직접 확인했다. 아래 표 참조. |
| 지연 | 20 FPS, 4프레임마다 결정 지점; 게임은 추론 중에도 진행 | 행동 지속 시간과 추론 지연을 따로 기록한다. 턴제 자료가 실시간 시연으로 바뀌지는 않는다. |
| 유지/교체 | skip 및 거절된 응답은 기존 프로그램 유지, 수락된 다른 응답은 남은 프로그램 교체 | wait는 모든 입력을 무조건 해제하지 않는다. skip은 watchdog을 연장하지 않는다. |
| 세션 | 동일 Agent가 게임들을 연속 수행 | `elapsed_s` 초기화로 게임 전환을 감지하고 과거 게임 상태를 잘못 이어 붙이지 않는다. |

공개 게임은 **Asteroid Capitalist, Blarglike, Cavebots, Off Line**이다. `games.json` 기본 viewport는 1600×1000, Cavebots는 1600×900, Off Line은 640×640이다. 전체 게임이 같은 해상도라고 가정하면 안 된다.

좌표는 정규화된 0–1000 값이 아니라 해당 화면 픽셀이다. 외부 480×630 이미지에서 (500,500)는 (240,315)로 변환한다. 1000은 최댓값 (479,629)로 제한한다. 이 외부 화면을 GGA의 기본 1600×1000 화면으로 간주하지 않는다. 모델 입력 이미지를 리사이즈한다면 좌표도 동일한 변환이 필요하다.

## 원본 API 1.3의 세부 규약

`Observation`에는 `image`, `elapsed_s`, `info`, `frames`, `held`, `program_left_s`, `last_action`, `frame`, `program`, `history`가 있다. `Action`은 `tool`, `params`, `meta`를 갖고 `meta`는 게임 입력이 아닌 부가 기록이다. `frames`는 시간순이며 image는 마지막 화면이다. 화면은 해당 프레임의 입력 적용 전 렌더링이고 `held/program/last_action`은 입력 적용 후 상태라서 단순히 같은 시각의 상태라고 합치면 안 된다. HTML/CSS 반응은 이미 보일 수 있다.

`info`의 목표·조작법·화면 크기와 `fps/grid_frames/watchdog_frames`를 보존한다. `last_action`에는 수락 여부와 오류, 수신/실행 프레임, 실제 지연, 프로그램 교체·입력 해제·재시작 등이 있어 실패 행동을 구별할 수 있다. `history`는 이전에 넘기지 않은 프레임 중 최대 8개다.

| 도구 | 필수 인자 | 선택 인자와 주의점 |
|---|---|---|
| click | x, y | button=left/middle/right, 기본 left |
| move | x, y | 클릭 없이 포인터 이동 |
| drag | x, y, x2, y2 | **hold_ms**, button. 누름 유지에는 시작/끝 좌표를 같게 할 수 있음 |
| scroll | x, y, dy | dx 선택, dx/dy 정수 -3000..3000. 둘 다 0은 정적 검사에서 거절, Control/Meta 유지 중이면 실행 시 거절 |
| press_key | key | **hold_ms**, 기본 100. duration_ms는 잘못된 인자 |
| hold_keys | keys, **duration_ms** | 1..8개 키, 이미 눌린 키를 포함한 전체 제한도 적용 |
| key_down / key_up | key | 누르기 유지 / 해제 |
| wait | duration_ms | release_inputs=true면 모두 해제. 기본값은 기존 프로그램이 스스로 해제할 입력만 해제하고 나머지는 유지 |
| sequence | steps | 1..200단계. 각 단계는 유지할 키·버튼의 **전체 상태**, x/y는 둘 다 또는 둘 다 없음 |
| skip | 없음 | 기존 프로그램 계속, watchdog 연장 없음 |

좌표는 정수 `0..width-1`, `0..height-1`; 일반 hold/duration은 1..10,000ms. sequence 각 단계에는 **duration_ms(0..10,000)와 duration_frames(0..200) 중 정확히 하나**가 필요하다. 키 최대 8개, 버튼 최대 3개. 단계 시작은 앞 단계들의 누적 시간을 프레임으로 변환한 뒤 round(ties-to-even)하며, 충돌하는 입력은 추가 프레임이 필요할 수 있다. 마지막 상태는 프로그램 종료 뒤 최대 200프레임(10초) 유지된다. sequence에서 키를 생략하면 이전에 눌렀던 키도 해제한다.

알 수 없는 인자는 거절되고, 알려진 인자의 null은 생략으로 취급한다. 정수값 float는 정수로 정규화하되 bool은 정수가 아니다. 키 이름은 printable ASCII 또는 지원 이름/별칭이어야 한다. **`check_action`은 스키마 검사만 하며**, sequence 시간 배타성·키 의미 등은 `Inputs.check_static`, 현재 눌림 상태에 따른 제약은 실제 실행에서 추가 검사한다.

20 FPS / 4프레임 간격이므로 기본 판단 지점은 200ms마다다. 추론 중에도 게임이 진행되고 답변 도착 프레임 이후의 격자점에서 적용된다. 외부 모델의 latency를 행동 hold 시간으로 바꾸지 않는다. 게임 전환은 `elapsed_s`가 0 부근으로 돌아오는 경우, 또는 첫 관측에서 끝난 게임 뒤 같은 elapsed_s와 빈 last_action으로 감지한다.

## 기존 자료와 새 수집의 구분

| 자료 | 실제 입력/정답 | 용도와 변환 과제 |
|---|---|---|
| Procgen | 64×64 화면, 0–14 행동, 보상, 종료 신호 | 화면-행동 학습. 키 조합 표는 원본 Procgen 코드로 확인하되, 게임별 의미와 지속 시간은 따로 다뤄야 한다. |
| Atari JAT | 화면·정수 행동·보상 시퀀스 | 게임별 ALE 의미를 검증해야 하며 번호를 브라우저 키로 일괄 치환하지 않는다. |
| Small Worlds | 합성 플랫폼 화면·행동·에피소드 | 합성 분포를 표시하고 원래 split을 유지한다. |
| CoinRun | 무작위 정책의 화면·행동 | 동작 결과/세계 모델 보조용. 전문가 정답으로 분류하지 않는다. |
| BabyAI | 지시문·상징 상태·행동 | 지시 따르기 보조용이며 이미지 시연이 아니다. |
| GameplayCaptions / Images | 화면과 설명/분류 | 시각 보조 데이터. 행동 정답이 없다. |
| GitHub 게임 ZIP | 실행 환경 소스 | 플레이 기록이 아니다. 실제 시연은 별도 실행·기록이 필요하다. |
| **MiniWoB Qwen3-VL rollouts (신규)** | 화면 PNG, 모델의 도구 호출, 성공/실패 및 오류 | 마우스·키보드 시각 제어에 가까운 보조 자료. 0–1000 좌표를 픽셀로 바꾸고 실패 행동을 구별해야 한다. 원본은 시간을 늘린 턴 중심 수집이므로 GGA 실시간 지연과 동일하지 않다. |
| **MiniWoB action-only SFT (신규)** | 텍스트 관측·행동 메시지 | 도구 선택/형식 보조용. 이미지가 있는 것으로 집계하지 않는다. train만 선택했다. |

새 시각 자료는 하나의 snapshot에 속한 manifest/index/labels와 모든 tar를 함께 선택했다. 임의의 바이트 상한 때문에 에피소드 묶음 일부가 빠지지 않게 선정 목록을 검증했다. 원본 snapshot은 `source_defined`로 보존하며, 파일명에 tr이 있다는 이유만으로 공식 train split으로 단정하지 않는다. 자체 분할 시 같은 task/seed 및 동일 에피소드가 학습·검증 양쪽에 들어가지 않도록 묶어야 한다.

## 새 자료의 실물 검사 결과

MiniWoB 36파일 **8,377,630,500바이트를 전부 다운로드**했고 원본 SHA256과 대조했다. 12개 tar 전체 메타데이터를 읽어 **130과제 / 90,066에피소드 / 453,134행동**을 인덱싱했다. 제공자의 성공 표시는 30,146에피소드다. 메타데이터 해시는 모두 다르지만 화면·task/seed 수준 중복 제거를 완료했다는 뜻은 아니다.

품질 분류는 서로 배타적이며 오류가 있으면 오류 표시가 우선한다. **248,886행동은 참조된 사전 스크린샷이 없어 제외**, 26,719행동은 스크린샷/행동 개수 정렬을 검증할 수 없어 제외했다. 원본을 삭제하거나 다음 화면으로 대체하지 않았다. 좌표 오류 18개, 실행 오류 1,566개도 별도 표시한다. 키보드·스크롤 등 미변환 행동 38,417개는 원본으로 보존한다. 화면 크기는 480×630이다. 전체 tar의 이미지 바이트를 디코딩했고 제공자 manifest의 해시·크기·90,066에피소드 수와 대조했다. 사람의 성공 판정 검수나 실제 게임 재생은 수행하지 않았다.

클릭·마우스 이동·명시적 단일 키 **137,528개**를 원본 `protocol.validate`로 검사해 스키마와 `Inputs.check_static`을 전부 통과했다. 우클릭·단일 키 매핑 956개를 추가했으며 원본에 없는 스크롤 위치나 드래그 시작점은 추정하지 않았다. 이 중 제공자 성공 에피소드에 속하는 **49,091개**를 내보낸 뒤 PNG SHA256 + task + goal + 변환 행동이 같은 **11,063개 중복을 제외해 38,028개**를 정제했다. `data/curated/miniwob/records.jsonl.gz`는 원본 추적 정보와 JPEG 3,597개의 상대 경로를 제공한다. PNG→RGB JPEG 품질95 변환은 손실 변환이며 리사이즈는 하지 않았다. **공식 게임 시연·실시간 호환·자체 train split이라는 의미는 아니다.** 시간·held-state가 없는 단일 화면–행동 후보이므로 완전한 공식 Observation/trajectory로 표시하지 않는다.

별도 action-only SFT는 2파일 **14,234,795바이트**, Parquet **6,508행**의 messages/metadata를 확인했다. DOM/접근성 텍스트와 BrowserGym ID 행동이며 이미지가 없다. `click(bid)`를 좌표 클릭으로 임의 변환하지 않았다. train만 선택하고 validation은 제외했다.

Procgen은 기존 34개를 모두 유지하고 bossfight/caveflyer의 train shard를 각각 하나씩 추가했다. 추가 **18,272,884,694바이트**는 별도 수집 중이다. 총 신규 대상은 **40파일 / 26,664,749,989바이트**, 전체 대기열은 **5,284파일 / 489,977,862,940바이트**다. 이 숫자는 완료량이 아니다. 최신 완료량은 `data/state/expansion6_report.json`과 `status.json`에서 확인한다.

## 검증 재실행과 재개

`python scripts/inspect_official.py`는 AST만 읽고 파일 목록·클래스·상수·코드 해시를 기록한다. `py -3.11 scripts/validate_official_actions.py`는 검토하고 SHA256을 고정한 protocol/lockstep/inputs 코드만 로드한다. 게임·브라우저·제출 서버를 실행하지 않으며 CRC, SHA256, 11개 도구, 잘못된 인자 경계 사례 10개와 후보 행동의 스키마·정적 제약을 검사한다. schema 예제는 `data/state/official_tools_schema.json`에 저장했다. 현재 눌림 상태와 실제 입력 성공 여부는 이 정적 검사의 범위 밖이다.

`python scripts/index_miniwob.py`는 완료 tar만 읽고 샤드별 SQLite 트랜잭션으로 저장해 중단 후 다시 실행하면 이어간다. 이후 공식 검증을 다시 실행한다. `.venv/Scripts/python.exe scripts/report_expansion6.py`는 이전 5,244개 ID 보존, 이전 완료 1,258파일의 manifest 해시와 실제 크기 보존, 신규 파일·용량·Parquet 구조를 집계한다. 기존 데이터 전체를 재해시한 검사는 아니다. 복구·선택·좌표 테스트 15개 통과.

현재 수집 설정은 상한 495 GB / 최소 여유 50 GB / 동시 4개다. 대기열 완료 뒤 예상 여유는 약 55 GB이므로 무제한 추가하지 않는다. 다운로드·체크포인트는 모두 지정 프로젝트 아래 저장하며, Windows 로그인 시 기존 이어받기 바로가기가 재개한다. 컴퓨터가 꺼진 동안 실행되지는 않는다. 백업은 `data/state/backups/before_expansion6_20261207_164659/`에 있다.

## 전수 검사·수정 완료 기록

2026-12-07 20:17 KST, 최초 스냅샷 **1,300파일 / 279,478,829,859바이트**의 전체 해시·학습 레코드·학습 이미지 검사가 끝났다. 이미지 검사 항목47,730,549개는 동일 바이트 캐시 재사용을 포함하며 고유 이미지 수가 아니다. 판독 오류·미처리 문제·수정 실패는0개다. `data/audit/completion_summary.initial.json`과 `catalog.initial.jsonl`에 당시 범위를 보존했고, 이후 다운로드된 파일은 별도로 계속 검사한다.

원본은 보존했다. Git LFS407개 파일 참조를 복구하고 Windows에서 사용할 수 없는 파일명1개를 고친 ZIP3개를 만들었다. GameZone PNG9개는 유효한 색상 프로필 내용과 픽셀을 그대로 유지하면서 iCCP CRC만 복구했다. 내용이 없는 PNG2개가 필요한 환경은 제외했다. BabyAI 빈 에피소드5,360개 및 MiniWoB의 화면 누락·정렬 불명·실행 오류는 학습 제외 규칙으로 처리했다. Small Worlds의 종료/경계 문맥42,200프레임은 보존하면서 행동 타깃에서만 제외해 유효 전이2,623,646개를 제공한다.

GUI 정제본38,028쌍/JPEG3,597개, 수정 ZIP·LFS 파일,215개 전이 마스크, 복구 PNG·수정 환경, 공식 ZIP에서 복원한 에셋62개를 다시 검사했다. 데이터 파이프라인 테스트29개도 통과했다. 상세 증거는 `data/audit/verification.initial.json`과 `code_tests.json`에 있다. native 데이터의 구조 검증과 공식 GGA 행동의 schema/static 검증을 구분하며, 실제 게임 실행·held-state·시간 정합성·보상이나 성공 라벨의 의미적 정확성까지 보장하지 않는다.
