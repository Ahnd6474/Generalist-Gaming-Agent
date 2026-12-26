# 게임 다양성과 UI 점검

후속 [UI 교정·독립 게임 통합](ui_expansion_round.md)을 완료했다. 아래 수치는 교정 전 조사이며, 교정 후 같은 텍스트 버튼 검사에서는6/42→40/42로 위치 반환이 늘었다. 새 학습 묶음은38실행 환경·37학습 게임이다.

## 확인 범위

현재 `genre-training-v1`의 **등록36종·SFT35종2,682행**을 집계하고, 로컬 CPU Chromium에서36게임의 초기 화면과4개 대체 화면 크기, 총40개 화면 구성을 점검했다. 모델 추론·신규 학습·Kaggle 채점은 실행하지 않았다. 기존 학습 ZIP과 운영 하네스는 바꾸지 않았다.

결과 파일:

- [실제 화면 갤러리](../.tools/diversity-ui-audit-v2/index.html)
- [집계와 입력 해시](../.tools/diversity-ui-audit-v2/summary.json)
- [버튼 좌표·OCR·화면별 원본](../.tools/diversity-ui-audit-v2/ui-report.json)
- [추가 후보 실행 검사](../.tools/diversity-ui-audit-v2/candidate-play/report.json)
- [후보 고정 버전·남은 작업](../config/diversity_candidates.json)

`.tools`와 후보 원본은 로컬 생성물이며 Git에 포함하지 않는다. 후보 실행 자료는 `external_games/candidate-review-v1`에 따로 보관했다. 현재36개 등록 환경이나 학습 정답에 후보를 합친 것은 아니다.

## 현재 다양성

| 항목 | 확인 결과 | 의미 |
|---|---|---|
| 공통 원본·화면 테마 |36종 중28종(77.8%)이 `100-games` 계열 | 장르가 달라도 버튼·배치·색상·코드 구조가 비슷함 |
| 학습 행의 원본 분포 |2,682행 중2,200행(82.0%)이 같은 계열 | 표본 기준 편중은 게임 개수 기준보다 큼 |
| 장르 | 작업용 분류15개 | 장르 이름의 폭에 비해 상황·조작 경험은 얕음 |
| 새로 보강한16종 | 게임마다 채택된 학습 성공 궤적1개 | 다양한 시드·실패 복구·다른 메뉴 상태가 부족함 |
| 적은 정답 | 주행1행, 스포츠15행, 카드5행, 창작7행, 플랫폼11행 | 모두 행 수이며 독립 플레이 판수가 아님 |
| UI 도구·조작 | `find_ui`55행, `drag`2행 | 메뉴 탐색·드래그를 일반화하기에는 빈약함 |

이미 보유한 원본108개 중72개는 아직 등록·점수 판독·시연 검증을 거치지 않았다. 이 원본도 활용할 수 있지만 대부분 같은 컬렉션이므로 별도 엔진·시각 스타일을 추가하는 효과와 구분해야 한다. 현재 엔진이 전부 같은 것은 아니며 Phaser·GameMaker·Ebitengine 등도 있으나, 학습량은 공통 컬렉션에 집중돼 있다.

## 실제 UI에서 발견한 문제

### 텍스트 인식보다 버튼 선택 거부가 큰 문제

게임당 최대3개의 짧은 텍스트 버튼을 골랐다. 화면에 완전히 보이고, 활성화돼 있으며, 중심이 다른 요소에 가리지 않은 DOM 버튼만 참조 정답으로 사용했다. 배우에게 DOM 좌표를 제공한 실험이 아니다. 화면은 초기화 후 수동 입력 없이12프레임 진행한 시점이다.

**42개 질의 중 현재 `find_ui`가 정답 버튼 안에 클릭 위치를 반환한 것은6개(14.3%)**였다. `ambiguous`35개, `not_found`1개이며 잘못된 단일 위치 반환은0개였다. 화면에 그려진 canvas 버튼과 아이콘은 이 분모에 포함되지 않는다. 따라서 이 수치를 전체 UI 정확도나 모델 성능으로 읽으면 안 된다.

42개 중40개에는 신뢰도0.85 이상의 유일한 정확 일치 OCR 후보가 있었고,40개 후보 중심은 모두 참조 버튼 안이었다. 이 중34개는 테두리 사각형을 검출하지 못해 `ambiguous`로 처리됐다. `kaggle/scene_tools.py`의 `find_ui`는 정확한 텍스트라도 둘러싼 사각형이 없으면 위치 반환을 거부한다. Pong의 PLAY, Breakout의 START 등이 해당한다.

이것은 오프라인 진단이며 해당40개를 클릭해 게임 진행까지 검증한 결과는 아니다. 단순히 모든 OCR 글자를 클릭하도록 풀기보다, 문맥상 버튼 여부·복수 후보·직전 실패·입력 후 전이를 함께 검사하는 방식으로 개선하고 canvas UI를 따로 평가해야 한다.

### 화면 크기와 초기 준비 시점

- **Painter:** 기본800×900에서는512×512 캔버스가 y=677부터 시작해43.6%만 보인다.1280×720에서는 전체가 보인다. 팔레트 버튼이 정상이어도 그릴 영역 대부분이 화면 밖이다. 수정 시 기존 좌표 정답을 그대로 재사용하면 안 된다.
- **Tower:** 초기0프레임에는 HUD와 빈 보드만 보이는 경우가 있었고,32프레임 진행 후에는 실제 START GAME 메뉴와 길이 나타났다. 별도 검사에서 페이지 오류는 없었다. 비어 있지 않은 첫 화면만으로 준비 완료를 판정하면 메뉴 생성 전에 모델을 호출할 수 있다. 초기 시작 실패 전체가 이 원인이라고 확정한 것은 아니다.
- **서로 다른 UI:** Pixel Hop의 픽셀아트·여백, Hextris의 기하학 보드, 공식 게임의 HUD는 공통 테마와 다르다. 이 경험도 더 늘려야 한다.13개 게임에는 감사 대상 DOM 컨트롤이 없어서 canvas UI의 검출 능력은 별도 정답으로 점검해야 한다.

## 추가 게임 후보

고정 commit과 검토 근거는 `config/diversity_candidates.json`에 저장했다. 라이선스 표기는 소스 검토 결과이며 대회 외부 자료 허용 규정의 적합성을 대신하지 않는다.

| 후보 | 보강할 경험 | 이번 확인 | 추가로 필요한 것 |
|---|---|---|---|
| [Diegeist](https://github.com/spskelly/diegeist) | 픽셀 던전 RPG, 클래스·메뉴, 탐색·전투·자원·건설 선택 | GPL3 소스의 무음 검사용 빌드. 오프라인 렌더·Enter·방향키 검사에서 JS오류·외부 요청0 | 점수·종료 판독, 리셋·시드, 메뉴별 성공 시연. 재배포 시 GPL 조건 보존 |
| [Phaser platformer](https://github.com/butadpj/platformer-game-PhaserJS) | 물리 플랫폼 점프, 밝은 배경·스프라이트, 충돌·아이템 | 기존 빌드로 오프라인 렌더·Space·방향키 검사에서 JS오류·외부 요청0 | 판독기·성공 시연·viewport/카메라 확인. MIT본문·그래픽CC-BY3.0 출처 보존; package의ISC표기 불일치 기록 |
| [Redrock](https://github.com/StarKnightt/redrock) | Three.js 셀셰이딩3D 주행·카메라·속도 제어 | 메타데이터·구조 검토만 완료 | Three.js 오프라인 자산 고정·렌더 검사·판독기. README/package는ISC이나 독립 LICENSE본문이 없어 배포 전 확인 |
| [Midnight Grid](https://github.com/mikenevermiss/midnight-grid) | 3D 도시·운전·복잡한 HUD | MIT 메타데이터 검토 | 무음 소스 분리·오프라인 자산·실행 비용·목표 판독 검증. 게임 본문은 받지 않음 |
| [Roguelike boilerplate](https://github.com/chr15m/roguelike-browser-boilerplate) | ROT.js 격자 탐험·다른 UI 구성 | MIT 및 자산별 조건 검토 | 완성 게임이 아닌 기반 프로젝트라 목적·성공 조건 구현 필요. 우선순위 낮음 |
| [ORBIT-07](https://github.com/Tacdelgineer/ORBIT-07) | Three.js 우주 비행 | README가 게임 라이선스 미선택을 명시 | 현재 수집·배포 후보에서 제외. 메타데이터만 보관 |

위 첫 두 후보의 화면 변화는 렌더·입력 가능성의 확인이다. 애니메이션과 시간이 흐르므로 입력이 성공을 일으켰다거나 모델이 잘 플레이한다고 해석하지 않는다. 게임을 끝내거나 점수를 검증하지 않았다.

## 권장 수집 순서

1. **UI 교정 자료:** 시작·재시작·모달 닫기·비활성 버튼·여러 동일 텍스트·아이콘 버튼·조회 후 실행·실행 후 확인을 묶어 수집한다. 같은 게임에서도 메뉴·플레이·실패·재시작 상태를 모두 포함한다.
2. **다른 스타일의 RPG·플랫폼:** 실행을 확인한 Diegeist와 Phaser 후보부터 판독기·리셋을 붙인다. 특히 인벤토리/선택 메뉴, 카메라 이동, 점프 타이밍을 별도 성공 기준으로 나눈다.
3. **3D 주행·관리·드래그 UI:** 부족한 조작 경험을 우선한다. Redrock은 조건 확인 후 통합하고, 같은 공통 테마 게임만 늘리는 확장은 보조로 둔다.
4. **각 게임 여러 궤적:** 다른 초기 배치·실패 복구·목표·화면 크기를 수집하고, 동일 궤적의 유사 프레임을 행 수로 부풀리지 않는다. 원본 게임/엔진/시각 스타일 중 일부는 학습에서 통째로 제외해 새 게임 전이를 평가한다.

## 다시 실행

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/audit_diversity_ui.py --out .tools/diversity-ui-audit-v3
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/check_game_candidates.py
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/summarize_diversity_ui.py
```

감사에는 로컬 Playwright/Chromium, 별도 오프라인 OCR환경, `genre-training-v1`이 필요하다. 후보 검사는 보관된 후보 원본과 Diegeist 무음 검사 빌드가 필요하며, 자동 다운로드하지 않는다. 감사기나 입력 해시가 달라지면 새 출력 폴더를 사용한다. 위 첫 명령은 새v3를 만들므로 이어지는 요약에 그 결과를 쓰려면 `--audit .tools/diversity-ui-audit-v3/ui-report.json`을 지정한다.
