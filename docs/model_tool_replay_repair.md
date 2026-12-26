# 분기 재생 시간 조건 교정과 자료 보존

2026-12-26. 이전 [모델 후보·도구 행동열 실행](model_tool_branch_sft.md)의 모델 로딩과 실제 수집은 시작됐지만, 기존6게임의 사실 궤적 재생이 실패해 수집을 중단하고 수정했다. SFT 업데이트는 관찰되지 않았다.

## 확인한 원인

기존 사실 궤적의 공개 환경 정보에는 `remaining_s=85`가 있었다. 새 수집 설정에서 `branch.train_seconds`를105로 늘려 초기 공개 정보가 `remaining_s=105`로 바뀌었고, 정확한 재생 검사에서 `reset environment; differing fields: info`가 발생했다. 이전에 정보 호환성을 확인하지 않고 예산을 늘린 것이 원인이다.

새로 수집한 Memory105초 궤적에서는12개 대응 비교가 모두 재생을 통과했다. 따라서 모델 전체 실패나 GPU 미배정 문제와 구분된다. 기존 실패 구간은 무효 처리됐고 학습 정답에 들어가지 않았다.

`factual_replay_config`는 각 사실 궤적의 초기 frame·remaining_s·20Hz 시계에서 원래 에피소드 예산을 복원한다. 신규 수집의105초 설정은 유지하되, 저장된85초 기록은85초로 재생한다. 공개 remaining_s, 화면 픽셀, 입력, 메모리, 요청 비교를 제거하거나 느슨하게 하지 않았다. baseline 재생이 무효인 경우에는 다른 후보를 모두 실행하며 시간을 낭비하지 않도록 중단 조건도 추가했다.

## 보존과 정제

이전 실행은 `flowkite/gga-model-tool-branch-sft/2`, 실행 ID388217720이다. API로 정확한 ID를 재확인하고 취소했다. 삭제 API는 사용하지 않았다.

- 필수 보고서·모든 사실 궤적·노드/정답 JSON **51개**를 로컬에 보존했다. 그 외 출력은 Kaggle에 남아 있다.
- ZIP: `.tools/model-tool-branch-v1/replay-repair/source-records-session388217720.zip`
- 크기52,051,984바이트, SHA256 `a4f267c61d675ca5915a491f681eca8fc39fcb928ad4d966ed7d95ab6d36e340`, CRC 검사 통과.
- 원본 모델 자료131행을 모두 보존했다. `run_skill`2회, `verify_transition`4회, `remember_skill`2회가 포함돼 있다.
- 유일한 분기 정답은 빈 skill 목록 조회였다. 후속 점수 개선만으로 빈 조회를 유용한 정답으로 학습하지 않도록 제외했다. **재사용 가능한 후속 행동130행, 현재 채택한 강한 분기 정답0개**다.
- 빈 목록 조회는 새 후보와 새 SFT 후속 정답에서도 제외한다. 메모 후보는 실제 값을 쓰게 한다. 원본에서 제외한 행도 감사 자료로 남긴다.
- 기존 기록과 합쳐32개 사실 궤적을 새 입력으로 만들었다. 과거 규칙 교사 정답은 문맥 소유권 감사용으로 보존하고 새 모델 정답 수에는 포함하지 않는다.

새 입력 ZIP은182,140,854바이트, SHA256 `996435b55e9f799d571e52f4b591addabae49b788f9d92e26f75a34779039e75`다.

## 재개

[새 실행](https://www.kaggle.com/code/flowkite/gga-model-tool-replay-sft), 버전1을 2026-12-26 **05:11:34 UTC**에 제출했다. RTX Pro6000, Internet OFF, 최대11시간이며 최초 상태는 QUEUED였다.

- 최신 상태: `.tools/model-tool-replay-v1/round-state.json`
- 제출 영수증: `.tools/model-tool-replay-v1/run-upload.json`
- [보존 자료 Dataset](https://www.kaggle.com/datasets/flowkite/gga-model-tool-replay-records-v1)은 비공개이며 업로드·처리 완료를 확인한 뒤 실행을 제출했다.
- 노트북: `kaggle/model_tool_branch_sft.ipynb`. 이전 배포 노트북과 출력은 기존 경로에 그대로 보존했다.

관련 검사57개 통과. 실제 로컬 Chromium에서도 저장된30초 궤적을 새50초 설정에서 원래30초 조건으로 정확히 재생하고 전체 도구 행동열을 확인했다. 이는 디코더를 대체한 연결 검사이며 Qwen의 학습·성능 개선 결과가 아니다. 새 Kaggle 실행에서 기존6게임이 재생을 통과하는지 추가 확인해야 한다.

8종 집중 교정,37종 성공 시연 복습,38종×2시드 실제 평가와 기존 데이터 품질 조건을 유지한다. SFT는 필요한 분기 정답·게임 다양성·검증 데이터가 갖춰진 뒤 시작하며 PPO는 계속 보류한다. 아직 새 SFT 결과나 학습 후 게임 성능은 없다.

2026-12-26 06:43 UTC 확인: 수정 실행에 RTX PRO6000이 배정됐고 모델 로딩이 완료됐다. 기존 Laser 궤적의 첫 완료 비교에서6후보×2시드의12개 재생이 모두 유효했고 기존 info 불일치는 없었다. 이 지점에서는 기존 선택보다 일관되게 나은 후보가 없어 새 정답을 채택하지 않았다. 현재130행은 재사용 자료이며 신규 채택0행, SFT 미시작이다. 모든 게임의 재생을 확인한 것은 아니다. 근거는 `.tools/model-tool-replay-v1/replay-repair-confirmation.json`에 보존했다.

준비·검증·업로드 도구는 `scripts/prepare_repaired_model_tool.py`, `scripts/resume_model_tool_replay.py`다. 영수증을 보존하고 같은 제출을 자동 반복하지 않는다.
