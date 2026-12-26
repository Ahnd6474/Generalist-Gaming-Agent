# 공통 공개 게임을 이용한 점수 추정

후속: [시작·재시작·좌표 대기·Cavebots 판독 교정 비교](repaired_comparison.md). version4는 가중치를 유지하고 하네스·판독기·trace를 보완한1분 진단이다. 아래 version3의10분 기록과 구분한다.

2026-12-24에 두 version3 실행이 모두 완료됐으며, **부분 판독 손실 때문에 공식 점수 추정은 보류한다.** 기준은 공식 public score0.093인 [Gemma4-31B starter version4](https://www.kaggle.com/code/martynaplomecka/gga-starter-gemma-4-31b-on-transformers?scriptVersionId=371132987)다. 비교 대상은 원래 제출한 Qwen3-VL-4B-Thinking + SFT1110이다. 실패한 공식 제출60389549에 점수가 생긴 것으로 표시하지 않는다.

## 실제 측정 결과

같은 시드·게임별10분·별도 RTX Pro6000에서 얻은 정규화 점수다. 양쪽4판 모두 입력 오류·RPC 오류·입력 시간 초과는0회다. 이 사실은 점수 판독의 완전성을 보장하지 않는다.

| 게임 | Gemma starter | 정책1110 |
|---|---:|---:|
| Asteroid Capitalist | 0.175347 | 0.027778 |
| Blarglike | 0.001110 | 0 |
| Cavebots | 0.156667 **부분 판독** | 0.238333 |
| off_line | 0.104994 | 0.042254 |
| 저장된 최고점의 평균 | 0.109529 **부분 판독 포함** | 0.077091 |

Gemma Cavebots는159.2초에 `unsupported world layout`으로 판독을 잃었고, 약440.6초가 `unavailable`이었다. gateway는 판독 중단 전의 최고 생존94초를 보존했다. 이후 새 최고점이 없었다고 입증할 수 없으므로, 정책1110의143초와 비교해 Cavebots에서 확실히 우세했다고 말할 수 없다. 이 오류는 모델/RPC 오류와 별개다. 독립 판독기의 검사 조건은 width1920·허용 evolution rate·유한한 level인데, 어떤 값이 달라졌는지는 기존 출력에 없다.

저장된 평균만 비교하면 정책1110은 Gemma의약70.4%다. Gemma의 추가 성과를 놓쳤을 수 있으므로, 이것을 판독이 완전한 전체 성능 비율로 쓰지 않는다. 정상 판독된 나머지3게임은 모두 정책1110이 낮다.

**판독 중단 이후 Gemma의 추가 최고점이 없었다는 미검증 가정**까지 넣어 단순 환산하면, 나머지12게임 동일 가정0.084890·차이 전달0.060562·비율 전달0.065457이다. 앞서 잠정 범위0.061~0.085로 보고했지만 추가 검증에서 판독 손실을 발견했으므로 **허용된 예측치로는 철회했다.** 이 숫자들은 `.tools/score-calibration-v2/estimate.json`의 `provisional_retained_score_scenarios`에만 보존한다. `estimate_usable=false`, `scenarios={}`, `scenario_range=null`이다. 원본 결과를 수정하거나 실패한 판을 제외하지 않았다.

## 시작·재시작 점검

- 정책1110 메뉴 체류는 Asteroid180.5초, Blarglike2.0초, Cavebots3.0초, off_line1.0초다. 모든 게임이 시작 불능인 것은 아니다.
- 종료 화면 체류는 Asteroid283.4초·off_line534.8초로, 첫 시작 외에 재시작 연결도 약하다. 종료 화면에서 보낸 시간이지 그 시간 내내 특정 키를 눌렀다는 뜻은 아니다.
- 원래 배포 패키지의 `start_hint()`는 `Click Start`·`Space starts`·`tap Space to start` 같은 제한된 패턴만 지원한다. 실제 `Click Play to start`·`Click PLAY`·`Press Space to start`·`Press any key to begin`에는 모두 null을 반환했다. 설명 원문은 여전히 모델에 전달된다. 힌트 누락은 확인된 결함이지만, 빠르게 시작한 게임들도 있어 유일한 원인으로 단정할 수 없다.
- 원래 실행기는 좌표 행동을 `planning_yield` skip 후 다음 관측에서 실행한다. Asteroid의 skip273회 중 이 source가105회다. 약52%의 전체 skip을 모두 자발적인 모델 선택으로 분류하면 잘못이다. 이 대기 한 단계만으로180.5초의 메뉴 지연이 설명되는 것도 아니다.
- 이번 wrapper는 행동 종류·source·지연의 집계만 보존했다. 메뉴 구간별 원본 응답·좌표·화면의 대응이 없어, 잘못된 키/좌표·도구 호출 중 어느 것이 직접 원인이었는지는 확정할 수 없다. 판독 손실 발견 이후 추가 GPU 실행이나 하네스 변경은 하지 않았다.

원본 점수·판독기·환경·패키지 manifest SHA 검증과 판독기 사전 검사4/4를 확인했다. 사전 메뉴 검사 통과가 재시작 후 판독까지 보장하지 못한 것이 이번 검증의 한계다. 누적 판독 손실이 있어도 retained score만 보고 예측을 승인하던 추정기를 고쳐 차단했으며, 관련 회귀 검사를 포함한7개 검사가 통과했다.

두 모델로 배포된 공식 공개 게임 Asteroid Capitalist·Blarglike·Cavebots·off_line을 각각10분씩 실행한다. 게임별 동일한 공개 시드를 사용하며, 한 환경씩 직렬로 플레이하고 두 모델은 별도 RTX Pro6000 세션에 둔다. 기본 플레이 시간은 모델별40분, 합계80 GPU분이다. 공식 gateway의 게임 루프·90초 요청 제한·게임당840초 wall cap·게임 충돌 재시도 규칙을 재사용한다. 현재 version3은 모델별 최대 세션3600초로 제한하며, 시작 전 주간 잔여7268초 안에 두 상한7200초가 들어오는 것을 확인했다.

Gemma의 원래 setup·Agent·프롬프트·model variation2·64token 생성·최소1.25초 응답 간격을 그대로 유지했다. Qwen도 원래 제출한 패키지 SHA·model variation1·temperature .6·NF4·최대192token·내부 호출4회를 유지한다. 로컬45초 보호 장치는 넣지 않았다. 각 원본 Docker 환경을 보존했으므로, 이는 **배포된 모델+하네스+환경의 비교**이며 backbone만 분리한 실험은 아니다. 추가 학습·후보 선택·실패 게임 제외·공식 제출은 하지 않는다.

`Game.get_score()`는 공개 `games.json`의 reference/floor와 주최자의 정규화 함수를 사용한다. gateway의 clamp만 사용하며 별도 reference로 다시 나누지 않는다. **공개 kit은 `gga.readers.READERS={}`이고 공식 판독기는 배포하지 않는다.** 따라서 별도로 등록하지 않은 `get_score()=None`은 측정된0점이 아니다. 기존 독립 판독기 `training/readers.py`·`training/wasm.py`를 평가 전용 namespace로 두 모델에 동일 등록했다. 모든 hook의 asset SHA를 검증하고, 실제 native menu 상태·유한한 값·0점 반환을4게임 모두 로컬에서 확인했다. GPU에서도 같은 검사를 통과해야 본 평가를 시작한다. 기존 내부 평가 평균0.5730이나 서로 다른 외부 게임의 raw score를 공식 점수로 환산하지 않는다.

이것은 비공개 host 판독기와 동일함을 보장하지 않는다. 공개 kit에서 함께 빠진 pause 모듈은 원래 공개 게임 동작을 보존하는 로컬 passthrough로 연결했으며, host의 pause suppression을 재현하지 않았다. 기존 게임 값·점수·입력을 고치지 않고 현재 카운터만 읽는다. 이 차이를 추정 한계로 기록한다. 판독기의 raw/native 값은 모델 입력에 제공하지 않는다. 게임 점수와 함께 실행 시간·seed·입력 거부·입력 종류·skip source·RPC 평균/p95·메모리·라이브러리/장치 정보를 저장한다.

## 실행과 검증

- 기준선: [GGA Score Calibration Gemma4](https://www.kaggle.com/code/dannyahn/gga-score-calibration-gemma4?scriptVersionId=387444108), version3.
- 우리 모델: [GGA Score Calibration Policy1110](https://www.kaggle.com/code/dannyahn/gga-score-calibration-policy1110?scriptVersionId=387444188), version3.
- 현재 실행 계획·판독기 검증·게시 소스 대조: `.tools/score-calibration-v2/`. 원본 예제와 이전 실패 기록은 `.tools/score-calibration-v1/`.
- 실행: `kaggle/public_score_comparison.py`, 생성기: `scripts/prepare_score_comparison.py`.
- 감시·원본 결과 회수: `scripts/check_score_comparison.py`.
- 추정: `kaggle/score_estimation.py`, 추정 로직 검사7개 통과. `score=None`은 거부하고 판독 손실은 예측 승인을 차단한다.

첫 version1은 notebook에서 선언한 gateway subclass의 module에 `__file__`이 없는 측정 코드 오류로 게임 시작 전에 종료됐다. 공개 Dataset 경로를 명시하도록 고쳤고, 파일 경로가 없는 notebook module을 흉내 낸 CPU 통합 검사에서4게임의 점수 보존·직렬화·집계가 통과했다. 이 검사의 게임/모델은 synthetic이므로 성능 결과로 쓰지 않는다. 오류는 기존 공식 제출과 무관하다. version1 소스와 오류는 보존했고 version2에서 모델 코드·가중치를 바꾸지 않았다. 게시된 두 version2 소스와 비공개/Internet OFF/RTX Pro6000 설정도 대조했다.

version2 첫 경기에서 native `score=None`·state 없음·best_by_minute 빈 목록을 발견했다. 공개 kit의 판독기가 비어 있다는 점을 뒤늦게 확인했으며, gateway가 None을 clamp한0점은 성능 결과에서 제외했다. 사용자에게 받은 정확한 실행 ID387434536·387435416으로 두 실행을 취소했고 CANCEL_ACKNOWLEDGED를 확인했다. version3은 독립 판독기·사전 검사·None 거부를 추가했다. 두 실행은 모두 완료했지만, 이후 Gemma Cavebots의 판독 손실이 확인되어 예측 승인을 차단했다.

## 추정 방법과 한계

공식 public leaderboard는16게임 평균이며 배포된4게임을 포함한다. 한 모델의 알려진 전체 평균 하나만으로 나머지12게임 성능을 알아낼 수 없으므로 다음은 **가정별 민감도 범위**다. 통계적 신뢰구간이나 검증된 예측기는 아니다. 각4게임의 Gemma 점수를 b, 우리 점수를 o, 알려진 기준 점수를 A=0.093으로 둔다.

1. 기준선의 나머지12게임 평균을 `m=(16*A-sum(b))/12`로 가정한다. 이 값이 [0,1]을 벗어나 공개 소수3자리 반올림으로도 설명되지 않으면 calibration 불일치로 추정을 거부한다.
2. 나머지12게임 성능이 기준선과 같다는 경우: `sum(o)/16 + 0.75*m`.
3. 공개4게임의 평균 차이가 나머지12게임에도 적용된다는 경우: `sum(o)/16 + 0.75*clip(m+mean(o-b),0,1)`.
4. 비율이 전달된다는 경우: `sum(o)/16 + 0.75*clip(m*sum(o)/sum(b),0,1)`. 기준선4게임 합계가0이면 비율 추정은 하지 않는다.

위 시나리오의 최소·최대만 민감도 범위로 제시한다. 실제 값은 그 범위를 벗어날 수 있다. 공개4게임은 무작위 표본이 아니고 게임당1시드이며, 원래 공식 점수의 시드와 이번 로컬 시드는 다르다. 나머지12게임 성능·장기 문맥·공식 채점의 런타임 문제도 알 수 없다. 우리 모델의 공식 실행이 완주한다는 전제도 필요하다. 같은 seed·게임·10분 예산·gateway SHA·모델/패키지 확인과 양쪽4게임 완료뿐 아니라 판독 손실이 없는지도 만족해야 예측을 승인한다.

```powershell
.tools/kaggle-cli/venv/Scripts/python.exe -m scripts.check_score_comparison --version 3 --root .tools/score-calibration-v2
```

모델별 원본 `output/calibration/comparison.json`·`environment.json`·`reader-proof.json`·`reader-health.json`, 우리 모델 `readiness.json`을 회수하고 SHA를 보존했다. 최종 산출물은 `.tools/score-calibration-v2/estimate.json`이다. 추가 검증 전 잠정 계산은 `estimate-before-coverage-audit.json`에 별도 보존하며 유효한 예측으로 쓰지 않는다.
