# 시연 공백10개 보강과 장르·화면 스타일 확장

이번 수집은 완료했다. 기존에 시연이 없던10개 모두에서 실제 게임의 native 성과 기준을 통과한 학습 자료를 확보했다. 추가6개 환경도 등록·브라우저 검사·양성 시연 수집을 완료했다. **신경망 모델의 학습이나 공식 점수 평가를 실행한 결과는 아니다.**

| 항목 | 이전 묶음 | 이번 정제 묶음 |
|---|---:|---:|
| 실행 환경 | 30 | 36 |
| SFT 자료가 있는 게임 | 19 | 35 |
| SFT 행 | 1,854 | 2,682 |
| 별도 validation 행 | 32 | 577 |
| validation에 자료가 남은 게임 | 3 | 13 |
| 학습 대상 중 SFT 없는 게임 | 10 | 0 |

36개 중 Cavebots1개는 평가 전용이다. 기존 SFT를 보존하고 새 양성 자료828행을 추가했다. 이번 본 수집38판 중29판을 채택하고9판은 실패·기준 미달로 제외했다. 개발 중 preview 판은 이 수치와 학습 묶음에 포함하지 않았다. 원본 판별 기록은 모두 보존한다.

학습용 ZIP: `.tools/genre-training-v1.zip` (**126,402,029바이트, 약126.4MB**). SHA256은 `c1d8ed6d5995ff2aaf4da3e197493cf5708c173aab3875eee224a6dd7b21113c`다. 파일 목록·개별 해시는 ZIP 안의 `bundle-manifest.json`에 있다.

## 시연이 없던10개

| 게임 | 실제 확인 결과 | 최종 새 학습 행 | 최종 validation 행 |
|---|---|---:|---:|
| Flappy Bird | 실제 파이프5개 통과 | 68 | 47 |
| Snake | 실제 사과4개 획득 | 44 | 64 |
| Tetris(100-games) | 실제 줄2개 제거; 낙하 점수와 구분 | 60 | 59 |
| Tetris(Jake Gordon) | 별도 구현에서 실제 줄2개 제거 | 128 | 128 |
| Whack-a-Mole | 실제 타격8회, misses0 | 10 | 8 |
| Lunar Lander | native `landed`, 안전 착륙1회 | 128 | 0 |
| Piano Tiles | 올바른 타일10개, combo10 | 12 | 10 |
| Connect Four | Casual 상대 실제 승리 | 10 | 8 |
| Sliding Puzzle | reset/hint 없이4×4 퍼즐 완주 | 74 | 82 |
| Catch Falling | 80점·생명3개 유지 | 128 | 0 |

Lunar Lander와 Catch Falling의 validation 판은 각각 추락·생명 기준 미달이어서 정답으로 만들지 않았다. 무한 게임의 제한된 양성 구간과 유한 퍼즐·대전의 완주를 구분한다. 표는 해당 기준의 성공 시연이며 임의 시드에서 통용되는 범용 전문가 성능을 의미하지 않는다.

## 추가한 장르·독립 구현

| 게임 | 확장한 범위 | 실제 채택 결과 | 학습 행 |
|---|---|---|---:|
| Blackjack | 카드·확률적 판단 | 완결된 winning hand21 | 5 |
| Mini Golf | 스포츠·힘/각도·장애물 우회 | 첫 홀을2스트로크로 홀인 | 2 |
| Strike Alley Bowling | 스포츠·전체 라운드 | 10프레임 종료·최종300점 | 13 |
| Pixel Painter | 창작 도구·팔레트/캔버스 UI | 서로 다른3색 실제 페인팅 | 7 |
| Pixel Hop Twins | 독립 픽셀아트 플랫폼·타일맵 | 생명3개 유지·실제100점 수집 구간 | 11 |
| Hextris | 독립 육각형 색상 블록 화면 | 실제 블록 제거·9점 | 128 |

Pixel Hop은 레벨 완주 시연이 아닌 양성 수집 구간이고, 페인팅은 예술적 품질 평가가 아닌3색 조작 과제다. Blackjack validation 판은 패배하여 제외했다. 골프·페인팅·플랫폼의 validation은 같은 공개 문맥으로 판단되는 정답을 학습 쪽에 남기고 중복에서 제외해 최종 validation에는 없다. 별도 시드만으로 새로운 수준·새 스타일에 일반화했다고 주장하지 않는다.

새 스포츠·카드·페인팅4개는 이미 보유한100-games의 고정 원본을 재사용했다. 스타일을 다르게 확보한2개는 다음 독립 프로젝트다.

- [Pixel Hop Twins / retro-platformer](https://github.com/stm1978/retro-platformer/tree/9835295888c7cb8afa795ca2a31707a65167c2ea): 독립 ES module·Canvas 구현과 픽셀아트 타일맵. 원본 README의 code MIT / original assets CC0 선언과 LICENSE를 보존했다. 음악 모듈은 받지 않고 수집 복사본에 silent stub을 넣었다.
- [Hextris](https://github.com/Hextris/hextris/tree/3f4847dc8fd7dab3d1c87e6324b9159d92fbd396): GPL-3.0-or-later 원본과 LICENSE·소스 보존. 폰트 파일은 제외하고 시스템 폰트를 사용하며 외부 광고·분석·폰트 링크를 제거하고 동일 출처 CSP를 적용했다.

새 독립 원본은73파일·515,013바이트다. 파일별 해시와 커밋은 `config/expansion_sources.lock.json`에 고정했다. 별도3D 골프 후보는 검사한 저장소에 라이선스가 없어 자산·소스를 수집/배포하지 않았고, 해당 후보는 메타데이터 검토만 남겼다.

이번에도 독립 JS 구현이 늘어난 것이며 새 범용 엔진 프레임워크6종을 추가했다는 뜻은 아니다. 등록36개 중28개(77.8%)가 여전히100-games 계열이다. 독립 엔진·시각 스타일 확대, 실제3D 탐색, 다양한 플랫폼 레벨, 주행 장르의 추가 수집은 계속 필요하다. Off Line·Blarglike는 기존 각1행으로 남아 있다.

## 수집기·하네스 교정과 검증

- Tetris 조작 설명의 `Up rotates`, `Down soft-drops`를 문서화된 방향 키로 인식하도록 키 판독을 보강했다. 실제 화면에서 회전이 거부되면 상상한 폭을 기준으로 벽에 계속 입력하지 않고, 보이는 회전 상태로 배치를 다시 계산한다.
- DOM click은 button-up에서 처리될 수 있어 클릭 뒤 버튼 해제까지 collector가 기다린다. 팔레트 선택 전에 캔버스를 클릭하거나, drag를 끝내기 전에 다음 입력으로 대체하는 오류를 줄였다.
- Flappy Bird에서는 배경·다음 파이프가 아니라 현재 통과할 파이프의 두 고체 구간으로 gap을 확인한다. 골프에서는 작고 둥근 공의 반사광과 길고 가는 깃대의 흰색 영역을 구분했다.
- 행동 선택은 렌더된 픽셀·실제로 표시된 텍스트·박스·색·조작 설명을 사용한다. 일부 교사는 **교사 전용 DOM 렌더 정보**를 사용한다. hidden native 변수·보상·DOM model state를 선택기에 제공하지 않는다. 모델 입력에는 실제 스크린샷과 기존 하네스 문맥만 들어가며 교사용 DOM을 새 actor tool로 추가한 것은 아니다.
- 수집 교사는 고정된 게임별 제어기다. 기본 평가의 UI proposal pass와 좌표 자동 보정은 수집에 한해 생략했고, 프롬프트에는 `not_computed_for_rendered_expert`로 표시했다. 신경망의 UI 검출·범용 도구 활용 능력이 개선되었다는 주장은 아니다.
- 시작·시간 경과·입력 승인만으로 성공을 만들지 않는다. native 최종 결과가 실제 trace의 마지막 판독과 일치하는지, 도중 unavailable/판독 누락·거부 입력·fallback이 없는지 검사한다.
- 각 정답을 실제 완료된 trace step, 실제 실행 도구와 인자, 원본 관측 이미지 SHA에 대조했다. 실행되지 않은 정답·무효 도구·불일치 좌표를 거부한다. controller 대기 skip은 새 SFT 정답에 넣지 않는다.
- 새 게임은 최대128행으로 표집하되 드문 행동·궤적 시작/끝을 보존한다. 동일 방향 반복 입력이 많은 Tetris·추적 게임이 전체 학습을 지배하지 않게 했다. 원래 전체 성공 궤적은 `sources/*/episodes`에 보존한다.
- train/validation 시드를 분리하고, 같은 게임·공개 문맥ID의 split 중복32행을 제거했다. 검증은13종577행이며 전체35종의 검증을 대체하지 않는다.
- 데이터·이미지 해시, 정답 JSON schema, 하네스 버전, native trace, 등록 자산 SHA, runtime preflight, ZIP CRC를 검사했다. 관련20개 단위 검사가 통과했다. 추가6종의 실제 브라우저 시작·유효 판독 검사는 `.tools/genre-expansion-check-v1/report.json`에서6/6이다.

## 사용·재현

ZIP 안의 주요 경로:

| 경로 | 내용 |
|---|---|
| `data/train.jsonl`, `data/images/`, `data/manifest.json` |35종2,682행 SFT·이미지·해시 |
| `data/validation.jsonl` |별도13종577행 |
| `game-runtime/` |36개 게임·실행기·판독기, 모델·브라우저 제외 |
| `config/sft-genre.template.json` |확장 게임 목록과 SFT 설정 템플릿 |
| `coverage.json` |게임별 행 수·한계·검증 범위 |
| `audit/episodes.json`, `audit/thinning.json` |채택/제외 근거·표집 전후 수 |
| `sources/*/episodes/` |38판 원본 정답·실행·native 판독 trace |
| `sources/*/provenance/` |수집 당시 코드 사본·소스 해시 |
| `bundle-manifest.json` |ZIP 내 모든 payload 파일의 해시 |

기존 Kaggle 노트북에 `data/`를 연결하고 `game-runtime/`을 선택한 뒤, **노트북에 내장된15종 설정 대신 `sft-genre.template.json`의35종 설정을 적용**해야 한다. 템플릿의 `model`과 `initial_checkpoint`는 자리표시자이므로 실제 정책1110과 일치하는 Qwen3-VL-4B-Thinking 모델·체크포인트로 지정한다. 가중치 없이 base로 자동 대체하지 않는다. SFT 후 평가 경로이며 PPO는 실행하지 않는다.

저장소 루트의 검증된 Python/Playwright/Chromium 및 별도 로컬 OCR 환경을 사용한다. 수집 완료 디렉터리는 코드 해시가 다르면 재개를 거부하므로 새 실행은 새 출력 이름을 지정한다.

```powershell
python scripts/fetch_expansion_sources.py
python scripts/prepare_expansion_games.py
python scripts/check_expansion_games.py --out .tools/genre-expansion-check-v2
python scripts/collect_missing_demonstrations.py --out .tools/missing-next-round --train-seeds 2 --validation-seeds 1 --seed-base 2400000
python scripts/collect_expansion_demonstrations.py --out .tools/expansion-next-round --train-seeds 2 --validation-seeds 1 --seed-base 2500000
python scripts/curate_collection_round.py --out .tools/genre-training-v2
```

마지막 명령은 기본적으로 **이번 완료 수집 경로4개**를 읽어 재패키징한다. 새 수집을 패키징하려면 `--collections`에 해당 완료 폴더들을 명시한다. 요구 게임의 성공 자료가 없거나, 수집이 미완료거나, 출처·이미지·정답·trace가 다르면 준비 완료 ZIP을 만들지 않는다. 기존 결과를 덮어쓰지 않는다.

최신 분류는 `.tools/game-inventory-v2/summary.md`, 36개 목록은 같은 폴더의 `registered-games.csv`다. 이전 분류·ZIP·정책·원격 학습은 보존했고, 대규모 수집기나 GPU 학습은 시작하지 않았다.
