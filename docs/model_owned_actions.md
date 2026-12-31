# 모델이 게임 행동을 선택하는 하네스

사용자는 일반적인 보조 도구를 허용하되, 모델 대신 게임을 해결하는 수동 작성 제어기를 제거하도록 요청했다. 도구는 관찰·기억 저장·좌표 표현 변환을 제공하거나 모델이 명시적으로 작성한 제한된 프로그램을 실행한다. 목표·대상·방향·시간과 다음 행동은 모델이 선택한다.

| 이전 기능 | 실행 경로에서 제거한 내용 | 유지한 일반 도구 |
|---|---|---|
| Memory 짝맞추기 | 문양 기억·짝 선택·다음 카드 탐색·후속 클릭 | 화면·카드 위치 검출·모델이 직접 쓰고 읽는 notes |
| 자동 카드 기억 노출 | 뒤집힌 카드에도 과거 face_group·seen_before 제공 | 현재 화면과 근거리 기하학적 객체 추적 |
| Target 자동 조준 | 최근접/최대 표적 선택·좌표 교체·자동 후속 사격 | 객체 위치·속도·OCR·모델이 선택한 객체 ID |
| Pong/Breakout 패들 제어 | 공을 따라 패들을 움직이는 제어기 | 화면과 일반 객체 추적 |
| navigate_maze | 경로 계산과 여러 칸 자동 이동 | 화면·확대·모델이 선택한 키/행동열 |
| UI 좌표 보정 | 실행 전 클릭을 사각형 중심으로 교체 | 사각형·OCR 위치를 결과로 제공 |
| 사격 연장 | 짧은 모델 입력을 임의로 3초까지 연장 | 명시한 시간의 제한된 hold와 해제 |
| 좌표 head 자동 적용 | 모델 요청 뒤에 좌표를 다시 변경 | 가중치 파일 보존; 현재 실행에는 암묵적으로 적용하지 않음 |

입력은 프로토콜의 타입·범위·키 별칭 검증을 거친다. 합법적인 절대 좌표와 입력 시간을 게임 전략에 따라 바꾸지 않는다. object_action은 모델이 고른 ID만 현재 좌표로 변환한다. 객체가 사라지면 다른 목표로 바꾸지 않고 결과를 돌려준다.

run_skill·remember_skill·skill_library는 유지한다. 프로그램은 모델이 작성하고, 라이브러리는 이번 episode에서 모델이 수행한 실험만 저장한다. 사전 게임 해법은 넣지 않는다. 제한된 대기·자동 해제·문맥 복구·오류 fallback은 프로토콜 유지이며 모델이 샘플링한 행동으로 가장하지 않는다.

## 코드와 검증

주 구현은 [policy_owned_harness.py](../kaggle/policy_owned_harness.py)다. 공개 agent_runtime.make_agent/install_classes와 skill_runtime.install_classes는 이 경로를 반환한다. 이전 preserve_controllers=True 요청은 명시적으로 거부한다. 과거 구현은 재현용 pinned 소스와 의존성에 남지만 현재 공개 진입점에서 활성화하지 않는다. 이미 제출한 Kaggle 소스는 변경하지 않는다.

새 Toolbox는 자동 카드 기억이 들어 있는 GroundedToolbox.observe를 건너뛴다. 새 Agent는 VisualMotor·클릭 보정·기본 제어 lease를 호출하지 않는다. OCR, vision/crop, 객체 추적, 결과 검증과 모델 메모를 유지한다. 문맥 복구는 목표·메모리·미완료 하위 작업을 보존한다.

매 episode의 action-ownership.json에서 실행 행동을 감사한다. 직접 입력은 원래 모델 요청을 프로토콜로 검증한 결과와 같아야 한다. 도구 프로그램에는 모델 호출 또는 origin sample이 있어야 한다. 과거 자동 제어 source·좌표 교체·자동 visual_skill이 나타나면 실행을 계속하지 않는다.

50개 검사는 게임별 직접 입력 불변성, 자동 후속 클릭 부재, 숨긴 카드 기억 미노출, 제거한 도구 호출 거부, 선택한 객체 ID만 좌표로 변환, 모델 메모·프로그램, OCR 오류 처리, 문맥 복구 및 PPO gradient/rollback을 포함한다. 실제 정책1212의 adapter·optimizer·critic 파일과 head 호환성을 검증했다. CPU 검증만으로 GPU 학습 성공을 주장하지 않는다.

## 실행 구분

기존 hyeonsoo15 버전3은 중단했고 정책1212의 checkpoints/cycle-10-ppo를 SHA 검증해 보존했다. API 상태는 CANCEL_ACKNOWLEDGED다. 이 가중치는 과거 보조 제어기와 함께 학습됐으며, 기존 Memory8점 등은 전체 보조 시스템 점수다.

새 실험은 .tools/policy-owned-ppo-v1/에 있다. 같은1212로 새 하네스의 개발4게임 기준 평가를 먼저 하고 MC PPO를 이어간다. 과거 보조 포함 점수로 새 checkpoint를 선택하지 않는다. 이전 복습 SFT와 강제 분기 교정은 새 인터페이스에 맞게 감사하지 않았으므로 끄고, 새 PPO는 새 궤적만 사용한다. 학습 풀은37게임이며 실제 새 조건의 커버리지는 로그에 기록한다.

새 세션은 최대2시간, 마지막75분은 저장·38게임 사후 평가에 남긴다. 이전 보조 포함 점수와 새 점수의 차이를 PPO 효과라고 해석하지 않는다. 개발4게임은 같은 새 하네스 안에서 전후 비교하되 checkpoint 선택에 쓰인 개발 평가임을 표시한다. Internet OFF·대회 입력·RTX Pro6000·clip0.1·KL 벌점 및 target-KL 중단 OFF를 유지한다.

새 버전4를2026-12-28 11:14:26 UTC에 접수했다. 최초 상태는 RUNNING·모델 로딩 미확인이며 실제 GPU 행동 감사 통과는 아직 주장하지 않는다. 1분 간격으로 로그를 확인하고 종료 시 체크포인트를 SHA 검증해 회수하는 모니터를 실행했다. 노트북 소스 크기 거부 후 버전4가 존재하지 않음을 API로 확인한 뒤, 소스 내용을 보존한 압축 패키지로 접수했다.

노트북은 Kaggle 소스1MB 제한을 지키기 위해 Python 소스를 압축 내장한다. 원래 주석·라이선스와 내용을 그대로 복원하고 모든 파일 SHA를 비교하며, 소스 내용이나 동작을 축약하지 않는다.

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.preflight_critic_ppo --root .tools/policy-owned-ppo-v1
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.watch_critic_ppo --root .tools/policy-owned-ppo-v1 --once
```
