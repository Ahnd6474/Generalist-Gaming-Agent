# 시작·재시작·좌표 대기·Cavebots 판독 교정 비교

2026-12-24: 수정·검증과 실제 GPU 재평가를 실행했다. **정책1110은3/4게임, Gemma는4/4게임을 완료했고, 완료된3게임에서 첫1분 점수 개선은 없었다.** off_line은 시간 상한으로 미완료이며0점으로 채우지 않는다. 정책1110의 Qwen3-VL-4B-Thinking·LoRA와 Gemma4-31B starter의 가중치는 바꾸지 않았다. 추가 SFT/PPO나 공식 제출은 하지 않았다.

[후속 원인 조사](failure_cause_audit.md)는 UI 후보/보정 오검출·compact 반복 경고 손실·정체 guard 누락·key_down 의미 차이를 원본과 CPU 재생으로 검증했다. 현재 가중치의 최신 학습 분포와 좌표 head 부재도 구분해 기록했다.

## 실제 비교와 남은 문제

게임별 동일 시드·RTX Pro6000·1분 결과다. 수정 전은 이전10분 실행의 첫1분 native best만 사용했다. 이전10분 총점과 비교한 것이 아니다.

| 게임 | 수정 전 첫1분 | 수정 후 첫1분 | Gemma 첫1분 |
|---|---:|---:|---:|
| Asteroid Capitalist | 0 | 0 | 0.116319 |
| Blarglike | 0 | 0 | 0.001110 |
| Cavebots | 0.093333 | 0.093333 | 0.096667 |
| off_line | 0.024328 | **미완료** | 0.104994 |

완료된 모델7판은 입력 오류·입력 시간 초과·native 판독 손실0회다. 정책1110의 완료된113결정에는 skip과 `planning_yield`가0회로, 정적 클릭에 추가하던 대기는 제거됐다. 이는 실행 방식 교정이며 점수 개선과 구분한다. 게임별1시드라 통계적 개선/퇴행을 확정하지 않는다. 정책1110의 전체4게임 평균과 공식 예상 점수는 산출하지 않는다.

trace에서 다음 실패가 확인됐다.

- Asteroid:38번 모두 click이었지만, 화면의 PLAY 영역 `[674,582,926,668]` 안에 들어온 좌표는0회였다. 제목 글자 부근의 `(866,90)`을20회, `(516,90)`을8회 눌렀다. 요청에는 Play 시작 힌트·`find_ui` 도구·실제 PLAY 글자 영역 중심 `(798,630)`도 있었지만, 모델은 해당 도구를 호출하지 않고 잘못된 박스 중심을 반복 선택했다. 입력은 수락됐으나 메뉴 체류59초로 끝났다. 모델이 버튼/대상을 고르는 문제가 남았으며 “대기가 길어서 시작하지 못했다”는 설명으로 충분하지 않다.
- Blarglike: 첫 ArrowUp tap으로 시작한 뒤 `key_down(ArrowUp)`을40회 반복했다. 실제 held에도 ArrowUp이 유지됐다. 공개 설명은 한 번 누를 때마다 한 칸 이동이므로, 지속 누르기를 계속 요청하는 행동은 올바른 이동 반복과 다르다. skip이 적어도 유효한 진행을 뜻하지 않는다.
- Cavebots: 추가 대기는 없어졌으나 첫1분 점수는0.093333으로 동일했다. 짧은 생존 점수만으로 도구 사용이나 전술이 개선됐다고 해석하지 않는다. 패배·메뉴·재시작의187초 판독 검증은 별도 CPU fixture이며 실제 모델 점수와 섞지 않았다.

원본 screenshot70개·결정113개·모델 응답114개를 회수했다. 각 프레임·응답·요청 좌표·다음 입력 ack를 보는 로컬 뷰어는 `.tools/score-calibration-v4/policy1110/output/calibration/trace/index.html`, 집계는 같은 폴더의 `analysis.json`이다. Gemma도172결정·이미지160개의 `trace.zip`과 SHA를 보존했다.

## 수정한 동작

- `kaggle/agent_runtime.py`: 공개 조작법의 Click Play/Start, Press Space/Enter, Press any key 문구를 조건부 시작 힌트로 제공한다. 별도 재시작 키와 `OK → PLAY` 순서를 구분한다. 현재 화면과 일치할 때만 적용하며, 입력 수락과 실제 화면 전환을 구분한다. 메뉴에서 계속 이동/발사를 하는 대신 필요한 입력 해제·재시작·다음 공개 화면 확인을 안내한다. 자동으로 시작 버튼을 클릭하지 않는다.
- `training/motor_agent.py`, `training/tool_agent.py`: 정적인 버튼·카드·맵 좌표 입력은 현재 관측으로 즉시 finalize한다. 불필요한 `planning_yield`를 제거한다. 현재 공개 픽셀에서 실제 움직이는 표적이 검출되거나 패들 이동을 제어하는 경우의 새 관측 갱신은 유지한다. 기존 제어기·좌표 보정 규칙을 유지한다.
- `submission/public_tools.py`: 공개 설명의 “Press any key to begin/start”를 Enter 후보의 유효한 근거로 인정한다. 시작 안내에만 존재하고 실제 도구에서는 막히는 불일치를 피한다.
- `training/wasm.py`, `training/readers.py`: 고정된 Cavebots 빌드의 Battle/MainMenu/Results/Settings/Credits Update를 구분하는 읽기 전용 scene telemetry를 추가했다. 전투가 아닌 장면에서는 이전 전투 receiver를 비우므로, 메뉴에서 오래된 Go world 포인터를 역참조하지 않는다. 전투 중 주소·layout 검증은 계속 실패 시 차단하며, 검사를 느슨하게 만들거나 시간을 점수로 대체하지 않는다. 원래 게임 데이터는 수정하지 않는다.

기존 판독기는 메뉴로 돌아가도 오래된 전투의 terminal 상태와 주소를 계속 읽는 것을 로컬에서 확인했다. 이전 Kaggle 실행의 `unsupported world layout` 당시 실제 width/rate 값은 기록되지 않았으므로, 그때의 메모리 재사용 과정을 완전히 재현했다고 주장하지 않는다. 이번 수정은 확인된 장면 수명 문제를 제거한다.

## trace

`kaggle/comparison_trace.py`는 원래 Agent를 감싼다. 모델 입력/반환·샘플링 결과를 바꾸지 않는다. 원래 Agent가 요청 기록을 비우기 전에 독립 기록을 보존한다.

- 원래 공개 관측 이미지와 SHA, 게임/프레임/시간, 공개 조작법·held 입력.
- 실제 모델 요청·응답. 요청의 이미지 URL은 동일한 이미지 파일 참조로 치환한다. Gemma는 좌표 변환 전 원본 응답도 보존한다.
- 반환된 물리 행동·좌표·하네스 이벤트·좌표 보정 metadata.
- 다음 정상 관측의 `last_action`과 `previous_decision_id`를 연결한 실행 수락/거부 기록. 요청한 좌표를 실제로 성공한 좌표라고 표시하지 않는다.

평가 점수·native world 값은 에이전트 입력에 넣지 않는다. 양쪽에 같은 trace wrapper를 붙인다. trace 저장은 응답 지연에 포함될 수 있으므로 실제 RPC 지연도 함께 측정한다. 결과는 `calibration/trace.zip`, `trace-manifest.json`에 묶고 회수 시 SHA를 검증한다.

## 검증

관련46개 unit/regression 검사 통과. 정적인 버튼의 즉시 입력, 움직이는 표적의 갱신 유지, 실제 공개 조작법의 시작/재시작 힌트, 원본 응답 보존·다음 실행 ack 연결을 검사했다.

원래 제출 Agent에 수정 runtime만 덮어쓴 CPU 통합 검사에서도 실제 시작 클릭을 추가 skip 없이 반환하고, 원래 내부 기록 삭제 이후에도 독립 trace를 보존했다. 이는 scripted backend 검사이며 실제 모델 성능은 아니다.

실제 로컬 Chromium의 Cavebots에서 패배 → 결과 → OK → 메뉴75초 대기 → PLAY → 새 전투10초를 진행했다. 약187초 동안 판독 손실 없이 메뉴·결과·전투 구분, 새 receiver 갱신, 최고점94초의 보존을 확인했다. 모델이 아닌 입력 fixture 검사다. 증거: `.tools/score-calibration-v4/cave-restart-fixed/result.json`.

## GPU 비교 조건

- [Gemma version4](https://www.kaggle.com/code/dannyahn/gga-score-calibration-gemma4): 원래 starter Agent·가중치·생성 설정 유지. 같은 variation2 입력을 직접 지정해 초기 파일 검색을 줄였다.
- [정책1110 version4](https://www.kaggle.com/code/dannyahn/gga-score-calibration-policy1110): 원래 제출 package와 adapter SHA를 검사하고, checkpoint를 복사/수정하지 않은 별도 runtime overlay에 위4개 하네스 파일만 반영했다. 원래45초 guard 없는 Agent를 유지한다.
- 양쪽 RTX Pro6000, Internet OFF, 같은 공개4게임·동일 seed salt·Asteroid/Blarglike/Cavebots/off_line 순서, 게임당1분·1시드.
- 시작 전 GPU 잔여1477.724296초. 실행 상한 Gemma960초·Qwen480초, 합계1440초로 제한했다. 재다운로드·추가 학습·실패할 때까지 반복 실행은 하지 않는다.

정책1110의480초 상한에는 모델 로딩·브라우저4종 사전 검사·각 게임 로딩도 포함되는데, 최초 시간 배분을 짧게 잡아 off_line 도중 중단됐다. 완료된3판과 원본 trace73파일(약16.3MB)을 별도로 회수했다. 미완료판을 성공한 판과 섞지 않았다.

남은 GPU527.305296초에서480초 상한의 정책 version5를 추가 실행해 **off_line만** 보충하려 했다. 같은 하네스 overlay와 가중치를 보존하고, 원래4번째 게임의 sampler episode index3·frame/decision/sample ID를 복원했다. 그러나 이번에는 모델 초기화가 지연돼 `OFFICIAL_MODEL_READY` 이전에 세션 상한으로 중단됐다. 이 실행에는 유효한 새 게임 점수가 없다. 같은 설정을 성공할 때까지 반복하거나 기준 모델을 다시 실행하지 않았다.

최종 GPU 잔여35.855296초·예약0초이며 quota 갱신은2026-12-26 00:00 UTC다. v4·v5 모두 종료했고 추가 GPU 실행은 없다. 두 실패 상태와 API failure message는 `.tools/score-calibration-v4/state.json`, `.tools/score-calibration-v5/state.json`에 보존했다.

**이번1분 결과는 이전10분 총점이나 공식0.093과 바로 환산할 수 없다.** 이전 기록과 비교할 때는 유효한 첫1분 `best_by_minute[0]`와 시작/행동 지표만 별도로 비교한다. 장기 생존·재시작 성능은 제한적으로만 관측된다. 기존 Cavebots의159초 이후 판독 손실은 첫1분 비교에는 포함되지 않는다.

게시된 코드의 모든 cell source, 비공개/Internet OFF/RTX Pro6000·모델 소스를 재대조했다. Kaggle이 바꾼 cell ID/metadata는 코드 비교에서 제외한다. `.tools/score-calibration-v4/source-proof.json`.

원본 결과와 소스/환경/판독기/readiness/하네스 patch 검증은 `.tools/score-calibration-v4/`에 보존했다. 모든 비교가 완료된 `paired-short-results.json`은 만들지 않았다. 대신 `completed=false`·정책 완료3판·누락 점수null인 `partial-repaired-results.json`을 생성했다. 독립 trace SHA와 viewer의 screenshot SHA도 검증했다. 다음 명령으로 누락을 보간하지 않는 보고서를 다시 만들 수 있다.

```powershell
.tools/kaggle-cli/venv/Scripts/python.exe -m scripts.summarize_repaired_comparison --allow-partial
.tools/kaggle-cli/venv/Scripts/python.exe -m scripts.analyze_comparison_trace .tools/score-calibration-v4/policy1110/output/calibration/trace
```

10분 재평가 노트북도 `.tools/score-calibration-full-repaired-v1/{gemma-deploy,qwen-deploy}/public-score-comparison.ipynb`에 준비했다. 잔여 quota로 실행할 수 없어 게시·실행하지 않았다. 생성 명령:

```powershell
.tools/kaggle-cli/venv/Scripts/python.exe -m scripts.prepare_repaired_comparison --out .tools/score-calibration-full-repaired-v1 --minutes 10 --gemma-timeout 3600 --qwen-timeout 3600
```
