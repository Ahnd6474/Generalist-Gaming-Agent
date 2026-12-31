# 정책1247 공식 제출

공식 제출 **60570203은 오류 없이 COMPLETE, public score0.030**으로 종료됐다. API 확인은2026-12-28 00:45 UTC에 다시 수행했다. 이전 정책1110 제출의0.026보다0.004 높다. 당시 하네스·응답 예산도 달라 이 차이를 가중치만의 효과로 단정하지 않는다. 새 SFT/MSE 실행의 결과가 반영된 점수는 아니다.

2026-12-27 17:15 UTC에 **공식 제출60570203**을 dannyahn 계정으로 접수했다. 일반 GPU 사전 검사는135.67초에 모델 로딩과 main·skill의 JSON 응답 검증을 통과했다. 이는 공식 채점 성공 또는 점수를 뜻하지 않는다. 최신 채점 상태는 별도 `score-state.json`으로 확인한다.

사용자 요청에 따라 최신 완료 정책1247을 **dannyahn** 계정으로 제출한다. 새 실시간/MSE 학습 결과가 아직 반영되지 않은 Qwen3-VL-4B-Thinking + SFT LoRA이며, 정책1110을 대체 배포한 것으로 표시하지 않는다. 자체 전후 평가에서 개선과 퇴행이 함께 있었으므로 공식 점수 상승을 가정하지 않는다.

비공개 노트북은 [GGA Policy1247 Official Guarded](https://www.kaggle.com/code/dannyahn/gga-policy1247-official-guarded), 입력은 `dannyahn/gga-policy1247-inference-v1`이다. RTX Pro6000·Internet OFF·공식 프로토콜1.3과 수정하지 않은 공식 서버를 사용한다. 정책1247을 실제 평가했던 노트북의 공개 하네스 소스를 고정하고, 최대512token·기존 자동 제어기·요청45초 제한을 유지한다. 늦은 응답을 버리고 겹치는 모델 작업을 쌓지 않는다.

정책 digest는 `5ba3b633d378aebe461219947954d8991ecd6bf04fcee12ba917807e88309ba4`이다. optimizer·훈련 자료·게임 자산·native 정답 수집기·아직 학습되지 않은 새 좌표 head는 제출 묶음에 넣지 않는다. 파일별 SHA와 공개 추론 코드만으로 inference 패키지를 검증한다.

정확한 제출 패키지의 로컬 공식 gRPC 검사에서 scripted 모델22회 응답·20회 행동·main/sub-agent 호출과 복귀·게임 전환·잘못된 관측 뒤 ping 복구를 통과했다. 이 검사는 실제 모델 또는 GPU의 검증이 아니다. 별도 Kaggle GPU 실행에서 모델 로딩과 main/skill 응답을 확인하고, 게시된 소스·준비 시간·parquet·manifest가 일치해야 공식 제출을 한 번 접수한다.

로컬 기록은 `.tools/official-policy1247-dannyahn-v1/`에 있다. `run-upload.json`은 **일반 GPU 사전 검사** 접수다. **공식 제출**은 별도의 `submission-receipt.json`으로 확인하고, 채점 상태와 점수는 `score-state.json`으로 확인한다. 정상 notebook의 placeholder는 게임 점수가 아니다. 응답이 모호한 제출은 자동 재시도하지 않는다.

생성은 `scripts/prepare_policy1247_official.py`, 업로드·사전 검사·한 번의 공식 제출·감시는 `scripts/run_policy1247_official.py`가 담당한다. 기존 정책1110 제출 파일과 기록은 변경하지 않는다.
