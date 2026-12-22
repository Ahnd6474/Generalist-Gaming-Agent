# Kaggle GGA V1 배포·검증 기록

2026-12-22, [GGA V1](https://www.kaggle.com/code/dannyahn/gga-v1)의 기존 버전1을 보존하고 하네스 교정 버전2를 업로드했다. 비공개, Internet OFF, RTX Pro 6000이며 기존 Input·의존성·Docker 이미지를 유지한다. 인증 정보는 노트북·저장소·Dataset에 포함하지 않는다.

## 실제 모델과 보존 자료

- 연결된 모델은 `qwen-lm/qwen-3-vl/Transformers/4b-thinking/1`이다. 최초 계획의 Qwen3.5-4B와 달라 실제 모델 설정·가중치 SHA를 검증하고 기존 모델을 유지했다.
- 버전1의 SFT 최종 정책258을 사용한다. 완전한 원본 checkpoint와32판의 `episode.json`·`transitions.jsonl`을 `.tools/kaggle-gga-v1/preserved/gga-sft-results/`에 보존했다.
- 비공개 평가용 Dataset `dannyahn/gga-policy258-harness-eval`에는 adapter·processor·정책 정보·기존 평가 trace가 들어 있다. optimizer/RNG를 포함한 학습 재개용 묶음은 아니다.
- 입력 ZIP SHA256: `51eab5c6b7802295fbfe23d796b98c98495d890608434041e7d7ee42fd62b6dd`.

## 기존32판에서 확인한 skip 원인

실제 실행된 결정 기준 반복 조회1244회, runtime fallback123회, 도구 인계17회, 도구 대기62회, 포인터 갱신3회, 비-skip 입력20회였다. 원본 응답에서 직접 선택한 모델 skip은0회였다. 실행되지 않은22개 결정은 별도로 분류했다. 기존 요약 표의 fallback136회에는 실행되지 않은13회도 포함되어 있다.

반복 `vision` 호출을 host가 skip으로 변환하고 결정을 끝내던 흐름이 주요 원인이었다. 장면이 바뀔 때 자동 갱신되는 vision lease도 같은 문제를 일으켰다. 하네스 v2는 이미 제공한 관측을 재사용하면서 실제 입력까지 실행을 이어가고, 현재 가능한 입력·도구와 남은 호출 예산을 프롬프트로 전달한다. 빈 객체 목록이 실제 이미지에서 행동할 수 없다는 의미로 해석되지 않도록 교정했다.

## 버전2의 검증 범위

`TRAINING_STAGE='evaluate'`로 정책258의 업데이트 없이 Pong·Tower·Mines 각2판을 실행한다. 게임 seed1775001·1775002, 전체 평가에서의 원래 sampling seed, 게임별 시간창(Pong/Tower120초, Mines60초)을 유지했다. 출력은 `/kaggle/working/gga-harness-v2-eval`이다.

이 평가는 하네스 교정 효과를 확인한다. 가중치를 추가 학습한 결과나 공식 Kaggle 점수가 아니다. 2시드 결과로 전체 게임의 성능 개선을 확정하지 않는다. 모델이 선택한 추적·시간창 프로그램이 여러 물리 입력을 실행하므로 비-skip 횟수는 독립적인 모델 결정 횟수와 다르다.

로컬 검증은90개 테스트가 통과했다. 실제 RTX Pro 6000에서 모델·정책258 로드, 오프라인 브라우저와 원본 입력 검증을 통과하고6판을 모두 완료했다. Kaggle 버전2의 상태도 `COMPLETE`이며 `status.json`은 `training_executed=false`다.

## 같은 정책·시드의 실제 비교

| 게임 | 이전 원점수 | 교정 후 원점수 | 이전→교정 후 시작 | 실행된 비-skip 입력 |
|---|---|---|---|---|
| Pong | None, None | 1, 0 | 0/2→2/2 | 0→249 |
| Tower | None, None | None, None | 0/2→0/2 | 0→82 |
| Mines | 0, 0 | 0.647887, 0.774648 | 2/2→2/2 | 0→69 |

Mines는 시작부터 플레이 화면이므로 시작 성공률을 모델의 시작 버튼 처리 성과로 해석하지 않는다. 실제 열린 칸은46개·55개이며 두 판 모두 승리는 아니다. Pong 첫 판은 추적 도구를13회 선택하고 도구가160회의 이동을 실행했다. 이 판의 최종 상대 점수는1이었다. 두 번째 판은 추적 도구 없이 키 입력49회를 실행했고 최종 상대 점수10이었다. 도구 사용의 인과적 우위는2판만으로 확정할 수 없다.

같은6판의 실행된 결정만 비교하면 반복 조회386→0회, 비-skip 입력0→400회, fallback33→34회다. 조회 루프는 제거했지만 응답 형식 오류까지 해결한 것은 아니다. Tower의 실행된 fallback은10→25회로 늘었다. 원래 표와 같은 기준으로 실행되지 않은 결정까지 세면 교정 후 fallback은 Pong8회·Tower26회·Mines2회다.

Tower 화면에서 Start Game 버튼 중심은 대략(400,532)인데 첫 판은(447,556)을13회, (532,526)을18회 클릭했다. 버튼 아래나 옆을 누르며 메뉴에 남았고 두 판 모두 wave0·towers0이었다. Tower의 모델 응답24개가 문장형 설명 등으로 길어져 잘렸으며 별도로 잘못된 내부 operation2회도 있었다. 다음 교정 대상은 시작 버튼의 정확한 좌표 지도, 실패한 클릭 뒤의 효과 확인·확대 관측, JSON 응답 계약이다. 현재 결과만으로 Tower가 개선됐다고 주장하지 않는다.

평가 전후 정책 텐서 SHA256은 `710001804422dd79cb882b5605ec22372d2797b45def24f2cfba933bb2e873f9`로 원본 정책258과 일치한다. 결과 원본은 `.tools/kaggle-gga-v1/v2-output/gga-harness-v2-eval/`, 비교 JSON은 `.tools/kaggle-gga-v1/harness-v2-comparison.json`에 보존했다. 폴더에는6판의 transitions·episode, evaluation·status, 원인 분석과 대표 원본 화면이 들어 있다.

## 버전3: 좌표·JSON 교정 후 전체 평가

2026-12-22 버전3을 업로드했다. 정책258·실제 Qwen3-VL-4B-Thinking·기존 Input·비공개·Internet OFF·RTX Pro 6000을 유지하고16게임×2시드를 평가한다. 새 출력은 `/kaggle/working/gga-harness-v3-eval`이다. 게임별 sampling seed와 실시간 예산은 이전 전체32판과 동일하며 응답 예산은128→192토큰으로 늘렸다. 추가 SFT/PPO는 실행하지 않는다.

좌표 보정은 현재 공개 이미지에서 검출한 유일한 사각형 경계 가까이 요청된 클릭만 중심으로 이동시킨다. 모델에 도형의 중심과 이전 입력의 화면 변화도 제공한다. 시작 버튼 위치를 게임별 상수로 등록하지 않는다. JSON은 현재 역할·사용 가능한 도구·인자에 대한 schema로 생성 token을 제한한다. 열린 thinking 접두부를 입력에서 닫고 원문·제약된 생성 확률을 기록한다. [구현과 제한](agent_harness.md).

로컬 검증: 기존90개 회귀 테스트와 새5개 테스트가 통과했다. 실제 Qwen tokenizer의23개 클릭 응답 token이 schema 제약을 통과했다. 실제 Tower 브라우저에서 fixture가 같은(447,556)을 요청했을 때 기존 입력은 menu, 보정 입력은 playing이었다. 이는 입력 처리 검증이며 실제 Qwen 평가 점수를 대신하지 않는다. 배포 소스는 `.tools/kaggle-gga-v1/deploy-v3/gga-v1.ipynb`, SHA·의존성·controller 기록은 `v3-deployment-preparation.json`에 보존했다.

버전3의 전체32판을 완료했다. Tower 시작2/2, 원문 JSON1150/1150 완결, 전체playing 관측21/32를 확인했다. Tower 점수는0·0으로 설치·전투가 남았고 Mines는 v2보다 퇴행했다. [전체 점수와 실패·퇴행 분석](kaggle_harness_v3_results.md).
