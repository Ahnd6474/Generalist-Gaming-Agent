# 정책258 · 하네스 v3 · 전체 게임 평가

2026-12-22, [GGA V1 버전3](https://www.kaggle.com/code/dannyahn/gga-v1)에서16게임×2시드의 실제 평가를 완료했다. Kaggle 상태는 `COMPLETE`다. Qwen3-VL-4B-Thinking·정책258을 유지하고 비공개·Internet OFF·RTX Pro 6000에서 실행했다. 추가 학습은 수행하지 않았다. 공식 Kaggle 점수가 아니다.

## 좌표·응답 교정 결과

현재 공개 이미지에서 검출한 사각형 중심과 직전 입력의 화면 변화를 모델에 제공한다. 모델이 선택한 클릭이 유일한 사각형 테두리 가까이에 있을 때만 최신 일반 관측의 중심으로 보정한다. 게임별 고정 좌표나 DOM을 사용하지 않는다. JSON은 현재 역할·허용 도구·인자 schema로 생성 token을 제한하고, 실제 Qwen3-VL 템플릿의 열린 thinking 접두부를 입력에서 닫는다. 원문을 사후 수정하지 않는다.

**Tower는 시작0/2→2/2로 개선됐다.** 실제 모델이 두 판 모두 `(401,533)`을 요청했고 각각2초에 playing 상태를 관측했다. 이 두 판에서는 모델이 중심을 직접 선택했으므로 실행기의 근접 좌표 보정이 추가 적용된 것은 아니다. 이후 타워0개·wave0·gold180 상태에서 끝나 점수는0·0이었다. 첫 판은 시작 후 `(768,693)`을16회 반복 클릭했고 crop31회·하위 에이전트 호출27회에 많은 호출을 사용했다. 시작 교정이 설치·전투 능력의 개선을 뜻하지 않는다.

**모델 원문1150개 모두 완결된 JSON operation으로 파싱됐다.** JSON 잘림·잘못된 operation 오류는 관찰되지 않았다. fallback94회는 모두 `internal call budget exhausted`였다. 이 중 실제 실행된 fallback은86회이며8회는 게임 종료/예산 경계에서 실행되지 않았다. JSON이 올바르더라도 효과 없는 조회·호출·입력을 선택하는 문제가 남았다.

## 버전1과 같은 게임·시드의 비교

각 배열은 seed1775001·1775002 순서다. 전체 평가의 원래 sampling seed 배정과 실시간 시간창을 유지했다. 응답 예산은128→192토큰으로 늘렸으므로 개별 변경의 인과 효과를 분리한 실험은 아니다. None은 신뢰할 수 있는 플레이 점수가 없는 상태이며0으로 바꾸지 않았다.

| 게임 | 이전 원점수 | v3 원점수 | 시작 이전→v3 |
|---|---|---|---|
| Pong | None, None | 1, 1 | 0/2→2/2 |
| Breakout | None, None | 90, 80 | 0/2→2/2 |
| Invaders | None, None | 30, 90 | 0/2→2/2 |
| Gravity | None, None | 29, 74 | 0/2→2/2 |
| Maze | 1, 1 | 1, 1 | 2/2→2/2 |
| Laser | None, None | None, None | 0/2→0/2 |
| Memory | 0, 0 | 3, 2 | 2/2→2/2 |
| Target | None, None | None, None | 0/2→0/2 |
| Dive | None, None | 0, 0 | 0/2→2/2 |
| Tower | None, None | 0, 0 | 0/2→2/2 |
| 2048 | 0, 0 | 0, 0 | 2/2→2/2 |
| Mines | 0, 0 | 0, 0 | 2/2→2/2 |
| off_line | None, None | None, None | 0/2→0/2 |
| Asteroid | None, None | 50, None | 0/2→1/2 |
| Blarglike | None, None | None, None | 0/2→0/2 |
| Cavebots(평가 전용) | None, None | None, None | 0/2→0/2 |

전체 playing 관측은8/32→21/32다. Maze·Memory·Mines·2048은 시작부터 playing이므로 이8건은 시작 버튼 처리 성과로 세지 않는다. 게임마다 원점수 척도가 달라 서로 더하지 않는다.

## 실제 플레이의 한계와 퇴행

- **Mines가 직전 v2보다 퇴행했다.** v2의0.647887·0.774648에서 v3는0·0이다. v3 첫 판은 난이도 Easy 버튼 부근 `(288,312)`을22회 반복 클릭했고 열린 칸은0개였다. JSON·도구 응답이 유효해도 목표 선택이 잘못됐다. UI 안내·thinking 접두부·제약 생성·응답 예산을 함께 바꿨으므로 어느 변경이 퇴행을 일으켰는지는 이 비교만으로 확정하지 않는다.
- Maze는 두 판 모두 실제 `won=true`로 기존 탈출 성능을 유지했다. 다른 게임의 양수 점수는 승리를 뜻하지 않는다. Memory는3쌍·2쌍을 찾았지만 완성하지 못했다.
- Breakout과 Invaders는 득점했지만 두 판 모두 목숨을 소진했다. Pong의 최종 상대 점수는1·3이었다. Dive는 첫 판에 bag10을 모았으나 산소가0이 되어 반환하지 못했고 두 판 모두 최종 점수0이었다.
- Laser·Target·off_line·Blarglike·Cavebots는 두 시드 모두 시작 실패가 남았다. Asteroid는 한 시드만 시작했다. 2048은 입력이 실행됐지만 점수0·0이었다.
- 실행된 비-skip 입력은20→886회, 반복 vision skip은1244→0회다. 입력 횟수에는 모델이 선택한 추적 프로그램의 반복 물리 입력도 포함되며, 유용한 독립 판단886회를 뜻하지 않는다.

## 재현·보존

원본 전체 체크포인트는 `.tools/kaggle-gga-v1/preserved/gga-sft-results/checkpoints/sft-final/`에 유지한다. v3의 LoRA 텐서 SHA256은 `710001804422dd79cb882b5605ec22372d2797b45def24f2cfba933bb2e873f9`이며 원본 정책258과 같다. 모델 설정·원본 base weight 파일들의 SHA도 버전1 기록과 완전히 일치했다.

결과 원본은 `.tools/kaggle-gga-v1/v3-output/gga-harness-v3-eval/`이다.32판의 transitions·episode, 평가·비교·원인 분석과 대표 원본 화면을 보존했다. `harness-v3-comparison.json`·`.md`는 로컬 전체 비교다. 원본 평가 시드는 학습 자료로 전환하지 않았다.

로컬 회귀90개와 새 좌표·JSON 테스트5개가 통과했다. 실제 Qwen tokenizer, 실제 Transformers 소형 모델 생성, 실제 Tower 브라우저 입력 검증에 더해 이번 실제4B GPU32판으로 실행 호환성을 확인했다. 평가 전용 schema 마스크를 적용한 확률은 일반 PPO 확률과 다르므로 해당 옵션을 학습 모드에서 켜는 것은 거부한다. [하네스 구현과 제한](agent_harness.md), [배포 기록](kaggle_gga_v1.md).
