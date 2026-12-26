# 정책1110의 공식 Kaggle 제출

후속 [요청 제한 보호를 적용한 제출 실험](guarded_submission_experiment.md): 팀원 계정 `flowkite`의 제출60455702가 **COMPLETE·public0.026·오류 설명 없음**으로 완료됐다. 사전 검사142.14초를 통과한 정책1110이며 새 분기 SFT 모델은 아니다. 개별 게임의 모든 요청이 무오류였다고 일반화하지 않는다. 아래는 이전 제출60389549 조사 기록이다.

2026-12-24 10:17 UTC에 공식 제출 **60389549**를 접수했고, **10:39 UTC 확인에서 점수 없이 종료됐다.** 노트북은 [GGA Policy1110 Official 버전2](https://www.kaggle.com/code/dannyahn/gga-policy1110-official?scriptVersionId=387400050), [제출 내역](https://www.kaggle.com/competitions/generalist-gaming-agent/submissions)에서 확인한다. API의 상태는 COMPLETE이지만 `error_description`에 다음 오류가 있고 public/private score는 모두 비어 있다. 이는 점수0이나 성공한 제출을 의미하지 않는다. 이전 로컬32판 평균과 placeholder를 공식 점수로 사용하지 않는다.

> Your submission notebook's inference server was disconnected unexpectedly, or a request timed out.

공식 SDK의 단일 제출 조회와 제출 목록 조회에서 같은 오류를 확인했다. 이 제출의 episode 목록은0개여서 SDK에서 별도의 에이전트 traceback을 얻지 못했다. 서버 초기화·실제 요청·런타임 종료 중 어느 지점인지는 아직 확정할 수 없다. 정상 Save & Run의170초 로딩과 두 모델 응답 검사는 공식 게임 요청이나 채점 실행의 성공을 입증하지 않는다. 당일 제출1개를 사용했고 남은 허용 제출은0이라 재제출하지 않았다.

추가 로그 조사에서도 **채점 실행의 traceback은 아직 확보하지 못했다.** API 원본 JSON까지 확인했지만 오류 문구 외에 rerun session ID·로그 URL이 없었다. `kernels_logs(.../2)`로 다시 받은20,328바이트는 정상 Save & Run의 로그로, 실행 시작 기준166.999초에 `OFFICIAL_MODEL_READY`,175.948초에 공개 응답 검증 통과,176.050초에 `Not a rerun`을 출력했다. 채점 실행의 모델 로딩 완료를 뜻하지 않는다. episode 목록0개도 이 코드 대회에서 게임을 하나도 실행하지 않았다는 증거로 사용하지 않는다.

브라우저와 Windows 컴퓨터 도구는 초기화 전 `failed to write kernel assets ... os error3`로 실패했다. 공개 웹 클라이언트에서 확인한 읽기 RPC는 설정된 API 인증으로401, 같은 서비스의 API 호스트 경로는404를 반환했으며 추가 우회하지 않았다. 정상 로그·API 원본·접근 결과·시점은 `.tools/official-submission-v3/log-audit/audit.json`에 분리해서 보존한다. 새 GPU 실행이나 추가 제출은 하지 않았다.

사용자가 Downloads에 저장한 `gga-policy1110-official.log`(13,886바이트, SHA256 `1398abab691983f6b4e383df550ead1595b9767b05ea8cea35511e79fc0a4049`)도 확인했다.133줄의 UI 형식 로그로,125행의176.1초에 `Not a rerun; wrote placeholder`가 있고 모델 준비·두 응답 검증 시점도 위 정상 실행과 일치한다. traceback과 `OFFICIAL_GAME_BEGIN`이 없고 notebook 변환으로 끝난다. 따라서 사용자 다운로드본도 채점 실행의 실패 로그로 사용하지 않는다. 원본은 변경하지 않고 프로젝트 안 `.tools/official-submission-v3/log-audit/downloaded-scoring.log`에 복사해 보존했다. 복사본 파일명과 달리 내용의 분류는 정상 실행이다.

현재 공식 Dataset의 `kaggle_evaluation/gga_gateway.py`를 다시 내려받아 로컬과 동일한 SHA256 `f55362d4164c4445eecc6cf94ae3224353985ec8c52b9bdd5722fb53e8d28134`를 확인했다. 이 코드에서는 최초 `_wait_for_agent()` 오류가 게임 루프 밖으로 전파되는 반면, 게임 중 relay 오류는 보통 `_run_single_game()`에서 `agent_error`로 기록하고 다음 게임으로 넘어간다. 따라서 초기 서버 연결·readiness가 우선 조사 대상이지만, 이는 현재 공개 gateway의 제어 흐름에 따른 추론이다. 해당 채점의 실제 실패 위치·예외·GPU·초기화 시간은 아직 확인하지 못했다. 정확한 원인은 제출60389549의 오류 상세에 제공되는 채점 로그 또는 gateway의 `result.json`/traceback이 필요하다.45초 보호 장치를 이 제출의 원인 해결로 표시하지 않는다.

사용자는 다운로드본이 노트북 Logs 탭의 파일임을 확인했고, 제출 상세에는 다운로드할 채점 로그가 없다고 답했다. 공식 kit의 `kaggle_evaluation/README.md`도 실제 채점은 상세 오류를 공개하지 않으며 공개 입력으로 로컬 재현하라고 설명한다. 따라서 같은 정상 실행 로그를 다시 요청하거나 채점 traceback이 있다고 가정하지 않는다.

## Kaggle starter와 실행 경로 비교

[Gemma4 starter](https://www.kaggle.com/code/martynaplomecka/gga-starter-gemma-4-31b-on-transformers)와 [Drex Max starter](https://www.kaggle.com/code/martynaplomecka/gga-starter-drex-max-decision-model)의 실제 notebook 소스와 metadata를 API로 받아 확인했다. 원본·추출 코드는 `.tools/official-submission-v3/log-audit/examples/`에 보존한다. 이 예제들은 검토만 했고 모델을 교체하거나 예제 코드를 실행하지 않았다.

| 항목 | Kaggle starter | 제출1110 |
|---|---|---|
| 엔트리포인트 | `/kaggle/working/agent.py`가 `Agent`를 노출 | 동일, 별도 module에서 import |
| 서버 실행 | 마지막 셀 `GGAInferenceServer().run()` | 같은 공식 서버의 `server.run()`, 조건 없이 호출 |
| 실제 게임 실행 | 채점에서는 별도 gateway가 담당 | 동일 |
| 정상 실행 산출물 | 공식 서버의 placeholder | 동일, 점수 아님 |
| 장치 | RTX Pro6000, Internet OFF | 동일 |
| Agent 상태 | 하나의 인스턴스, 새 게임에 상태 초기화 | 동일 |
| 정상 실행 검증 | Gemma 예제는 공개 게임30초 실행, 채점에서는 생략 | 최초 제출은 main/skill 두 정적 요청 검사만 수행 |
| 모델 호출 | Gemma 예제는 최대64token 한 번 | 최대192token, 내부 호출 최대4회 |

서버 실행 호출 누락이나 `Agent.step` 인터페이스가 예제와 다른 문제는 발견하지 못했다. 검증 범위와 응답 지연은 차이가 있지만, 그 차이가 실제 제출 오류 원인이라고 확정하지 않는다.

제출 당시 원본 패키지(manifest는 위 표와 동일)로 Windows CPU에서 공식 gRPC 서버·클라이언트 왕복을 실행했다. 모델 답변만 scripted backend로 대체했고, 실제 `Agent.step`·하네스·관측/도구 직렬화·공식 reply 처리는 유지했다.20회 행동,22회 모델 응답(main→skill 호출·반환 포함), 두 게임 문맥의 초기화, 잘못된 관측의 skip 변환과 그 뒤 readiness가 통과했다. GPU·실제 Qwen·채점 실행을 재현한 결과는 아니다. 근거는 `.tools/official-relay-check/result-official-submission-v3.json`이다.

실제 Qwen을 포함한 공개 화면 RPC 검증도 비공개 [별도 진단 노트북](https://www.kaggle.com/code/dannyahn/gga-policy1110-relay-diagnostic) version1에서 완료했다. 원래 제출한1110 패키지·모델·Docker·RTX Pro6000·Internet OFF를 유지하며, 로컬45초 보호 장치 없이 기록된 공개 학습 스크린샷3개에 대한 요청을 보냈다. 모델 준비와 정적 검사는128.7초, ready ping은0.026초, 실제 `Agent.step` 왕복은1.242·0.067·1.195초였다. 요청3개와 이후 ping 모두 오류가 없었고 GPU 메모리는 allocated 약2.79GiB, reserved 약4.33GiB였다. 이 제한된 검사에서는 연결 실패·요청 시간 초과·OOM을 재현하지 못했다. 긴 게임 문맥과 실제 채점 컨테이너의 환경까지 정상이라고 일반화하지 않는다.

실제 반환은 모두 skip이었고 source는 `planning_yield`·`late_grounded_skill`·`planning_yield`다. 기록된 시각0→18.2→0초의 화면을 독립적인 진단 입력으로 보냈으며 반환된 입력을 게임에 실행하지 않았다. 따라서 행동 성공·게임 성능·점수 개선의 근거가 아니다. CPU scripted 검사와도 구분한다. 공식 채점 실패의 정확한 원인은 여전히 미확정이며, 서버 실행 누락·기본 RPC 형식 오류·이 공개 입력에서의 실제 Qwen 응답 실패는 확인되지 않았다.

진단 세션 상한은15분이었으며 시작 전 주간 GPU 잔여량은 약2시간37분이었다. 새 학습이나 추가 공식 제출은 하지 않았다. 준비 코드는 `scripts/prepare_official_relay_diagnostic.py`, 측정은 `kaggle/official_relay_diagnostic.py`, 소스·배포 근거와 직접 내려받은 결과는 `.tools/official-relay-gpu-v1/`에 있다. `output/relay-diagnostic.json`의 SHA256은 `1436dabfd62b201e22dcf8d583d984ff5fef3fcdb390c83e022e8270119d0f23`이다.

모델은 Qwen3-VL-4B-Thinking 원본 variation1 + SFT 정책1110 LoRA다. 추가 PPO 정책1111이나 아직 학습하지 않은 재사용284개 자료를 모델에 반영한 것으로 표시하지 않는다. NF4·BF16·temperature .6·max_pixels65536·문맥8192·main/skill 공용 adapter와 기존 공개 화면 도구/자동 제어기를 유지했다. 추론에 optimizer/reference model을 로드하지 않는다.

제출은 비공개·Internet OFF·단일 RTX Pro6000이다. 공식 프로토콜1.3과 수정하지 않은 `GGAInferenceServer`를 사용한다. 정상 Save & Run은 공식 서버가 만드는 `submission.parquet` placeholder를 출력하고, 공식 점수는 제출 후 별도 채점 실행이 계산한다. 앞선 자체32판 검사를 공식 점수로 올리는 방식이 아니다. 공식 평가는32개 게임을 플레이하므로 여러 시간이 걸릴 수 있다.

실제 GPU 사전 검사는 **169.99초**에 끝났다. main·skill 두 공개 학습 문맥에 대한 JSON 응답을 schema로 검증했고 둘 다 click27token을 반환했다. 패키지 파일별 SHA·게시된 노트북 소스·비공개/인터넷/GPU 설정·parquet 파일을 확인한 뒤 하루1회 제출을 사용했다. 참가 등록은 이미 완료돼 있었다. 최초 v1은 전체 Input 검색으로 초기화1086.7초가 걸려 자체850초 검사에서 ERROR로 끝났고 공식 제출하지 않았다. v2는 Dataset·공식 서버 경로를 직접 지정했다. 두 버전의 모델/하네스 패키지는 동일하다.

| 식별자 | 값 |
|---|---|
| 공식 제출 | 60389549 |
| 노트북 | dannyahn/gga-policy1110-official, version2 |
| 노트북 scriptVersionId | 387400050 |
| 패키지 manifest SHA256 | `760ece77fe9b57b1747785bacfcf3dbfe8afaee4b244dccbb53768bd7575d45f` |
| adapter 파일 SHA256 | `4f0041882e34310f409223937e3da9fd2beb288f54e4500a32d4b113a79276f5` |
| 비공개 Input | dannyahn/gga-policy1110-submission-v1 |
| 모델 원본 | qwen-lm/qwen-3-vl/Transformers/4b-thinking/1 |

실행 코드는 [`official_agent.py`](../kaggle/official_agent.py), 생성기는 [`prepare_official_submission.py`](../scripts/prepare_official_submission.py), 제출·감시는 [`submit_and_watch_official.py`](../scripts/submit_and_watch_official.py)다. 실제 제출한 소스·접수·오류 근거는 `.tools/official-submission-v3/`에 보존한다. 해당 폴더명의v3은 로컬 패키징 시도 번호이며 Kaggle notebook version2와 다르다.

오류 확인 뒤 로컬 소스에 요청 대기45초 제한을 추가했다. 기존 내부30초 제한은 모델 호출 전후에만 검사하기 때문에 호출이 멈추면 공식90초 요청 제한을 넘길 수 있는 구조였다. 새 보호 장치는45초에 skip을 반환하고, 기존 작업이 끝날 때까지 추가 모델 작업을 겹치거나 쌓지 않으며, 늦게 완료된 행동을 버린다. 초기화 실패·프로세스 종료는 이 장치로 복구할 수 없다. 이전 공식 오류의 원인이 실제로 이 문제였다는 증거도 아직 없다. 첫4회와20회 간격의 요청 시작/종료 시간도 출력한다. 요청 원문·이미지·비공개 게임 상태는 출력하지 않는다.

현재 [`official_policy1110.ipynb`](../kaggle/official_policy1110.ipynb)와 `.tools/official-submission-v4/`는 이 보호 장치를 반영한 **로컬 준비본**이다. 모델 가중치는1110 그대로이고, Kaggle에 새 Dataset 버전·노트북·공식 제출로 올리거나 GPU 검증하지 않았다. 단위 검사5개에서 지연된 행동 폐기·작업 중첩 방지·예외 후 슬롯 복구·기존 프로토콜/encoder를 확인했다. 감시기는 오류가 있는 COMPLETE를 성공으로 표시하지 않고 종료 코드2를 반환한다.

학습 당시 게시된 controller 소스와 검증된 runtime의 추론 계층을 고정했다. 게임 자산·registry·점수 판독기·학습기·optimizer는 포함하지 않았다. `training` namespace에는 기존 에이전트의 입력 실행/피드백 모듈만 있으며, `point_head`는 원래 `pointer_slots` 함수만 포함한다. 입력 이미지와 chat template 변환이 학습 encoder와 같고,24회 행동 이후에도 전체 요청/샘플 기록을 쌓아두지 않는 것을 테스트했다. 격리된 패키지에서도 공식 Action 형식 검사를 통과했다. 생성되는 Agent 인스턴스 하나가 게임 전환을 처리한다.

`submission-receipt.json`은 실제 접수 ID, `submission-gate.json`과 `output/readiness.json`은 사전 검사 근거, `score-state.json`은 최신 공식 상태·점수·오류를 저장한다. 감시기는 receipt의 제출 ID를 우선 사용한다. 모호한 API 응답을 받으면 자동 재제출하지 않으며, 사전 검사 실패나 한도 소진도 새 제출로 우회하지 않는다.

```powershell
# 현재 제출의 상태를 읽는다.
.tools/kaggle-cli/venv/Scripts/python.exe -m kaggle competitions submissions generalist-gaming-agent --csv

# receipt가 있으므로 현재 제출을 이어서 감시한다. 새 GPU 학습을 시작하지 않는다.
.tools/kaggle-cli/venv/Scripts/python.exe -u -m scripts.submit_and_watch_official --out .tools/official-submission-v3 --version 2
```
