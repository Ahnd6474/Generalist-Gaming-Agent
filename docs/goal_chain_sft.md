# Tower 처치 성공·Target UI 좌표 연결 교정 SFT

정책1247의137단계 SFT와 전후96판을 완료했다. [완료 요약](goal_chain_sft_results.md)과 [원본 trace·화면·모델 응답 점검](goal_chain_sft_audit.md)을 확인한다. Tower 처치1/6·Target START 좌표 일치6/6을 확인했으나 전체 점수와 Target 사격 성능은 퇴행해 기본 정책은 교체하지 않았다. 아래는 완료 실험의 구성·배포 이력이다.

이 실험은 정책1110에서 짧게 다시 학습한다. 이전 정책1992의 반복 행동 증가와 Tower 처치 실패를 교정하며 PPO는 실행하지 않는다. 기존 원본·체크포인트·완료 실험은 보존한다.

시연62판은 전부 성공 기준을 통과했다. 새 학습822행(Tower622·Target200), 별도 검증278행(Tower228·Target50)이며 잘못 주입한 행동의 양성 정답은0개다. Target 시작 클릭 학습32개·검증8개 모두 실제 반환 좌표·관측 frame·실행 좌표 일치를 확인했다. `.tools/goal-chain-sft-v1/collection-verification.json`에 검증 근거를 보존한다. 이것은 교사 수집 결과이며 SFT 모델 성능을 뜻하지 않는다.

## 실제 실행으로 검증하는 교정 자료

`python -m scripts.collect_goal_chains`는 별도의 로컬 headless 게임에서 Tower 학습16판·검증6판, Target 학습32판·검증8판을 실행한다. 모든 예정 에피소드가 성공해야 패키지를 만든다. 수집은 모델 성능 평가가 아니라 교사 시연이며, 기존 자동 제어기는 유지한다.

Tower는 배치→웨이브→실제 처치로 연결한다. 종료 조건은 타워2개 이상, 실제 처치 점수120 이상, 생명18 이상, 웨이브2 이상 완료 후 준비 단계다. 원점수의 웨이브 보너스만으로 성공 처리하지 않는다. 기존 native planner가 학습용 비공개 상태를 이용해 교사 행동을 정하지만 그 상태나 미래 결과를 학생 프롬프트에 넣지 않는다. 실제 게임 비교에는 이 교사를 연결하지 않는다.

Target은 공개 화면의 `find_ui` 응답을 받아 그 중심 좌표를 실제 클릭하고 화면 전환을 확인한다. 표적 위치는 공개 화면에서 찾는다. 성공 조건은 실제 명중8회 이상·점수500 이상이다. 학습 중에는 화면에 보이는 START 버튼 위치를 옮기고3개 해상도를 사용한다. 검증은 별도 에피소드와 학습에서 쓰지 않은2개 해상도다. 정확한 UI 응답·관측 frame·정답 좌표·실행 좌표가 일치해야 한다.

반복 클릭, 진행 중 재시작, 판매, UI 결과를 무시한 클릭, 버튼을 누른 상태를 실제로 주입한다. 잘못 주입한 행동은 학습 정답에 포함하지 않고 원본 감사 기록에 보존한다. 그 다음 화면과 입력 상태에서 실제로 실행해 성공한 복구 행동을 정답으로 쓴다. 키 누름과 해제를 함께 보존하며, 대기 정답은 그 구간에 실제 처치가 발생한 경우만 낮은 가중치로 사용한다. 교정의 최종 성공 근거는 학습 메시지 밖에 둔다.

## 학습과 비교

새 교정 자료와 기존37게임의 역할별 복습 자료를 게임당 최대8개씩 섞는다. 이전의 약한 사람 actor 정답은 새 교정 학습에 넣지 않는다. UI 결과 좌표를 사용하는 클릭은 가중치2, 일반 정답1, 실제 처치가 발생한 대기는0.25다. 학습률3e-6,1epoch이며 정책1110 체크포인트 전체 파일 SHA를 확인하고 optimizer는 새로 만든다.

실제 사전 검사 구성은 새 교정822행+37게임 복습273행=1,095행,137 optimizer단계다. 고정 loss396행은 새 독립 검증278행·기존 에피소드 검증88행·화면 중복 진단16행·학습 표본 진단14행으로 나뉜다. 정답 문법·파일 SHA·정확한 별도 worker 초기화를 통과했다. 문맥 표본114개의 CPU still-image/tokenizer 추정 최대 prompt5,401tokens·정답59tokens로8,192 제한 안에 있다. 전체 GPU processor 실행 검사는 실제 Kaggle worker에서 수행한다.

Kaggle 새 private 노트북은 `flowkite/gga-goal-chain-correction-sft`, 데이터는 `flowkite/gga-goal-chain-input-v1`이다. Internet OFF·RTX Pro6000·최대4시간으로 구성한다. 배포 여부는 `.tools/goal-chain-sft-v1/run-upload.json`, 실제 실행 상태는 `round-state.json`을 확인한다. 이 문서 자체가 제출·GPU 할당·SFT 시작을 뜻하지 않는다.

2026-12-27 13:13:24 UTC에 [노트북 버전1](https://www.kaggle.com/code/flowkite/gga-goal-chain-correction-sft)을 실제 제출했다. 제출 직후 상태는 `QUEUED`, optimizer0단계다. private 데이터 업로드·준비 확인을 완료했고 체크포인트 다운로드·완료 비교 보고를 위한 API 전용 감시 프로세스를 실행했다. GPU 할당·실제 학습·개선 여부는 후속 상태와 완료 결과로 확인해야 한다. 업로드 직후 Dataset 상태 조회의 일시적403은 읽기 재확인으로 해소했으며 데이터나 GPU 작업을 중복 생성하지 않았다.

전체38게임 각1시드로 퇴행을 점검하고 Tower·Target은 각5개 추가 시드로 비교한다. 전후 총96판이며 Tower·Target은 각각6개 대응 시드다. 동일 모델·하네스·시간 제한을 유지하고 교사 제어를 평가에 넣지 않는다. 점수 외에 다음 근거를 저장한다.

- Tower: 첫 배치 시점, 웨이브 전 배치, 실제 처치 점수, 생명, 진행 소실 재시작, 판매 정황, 반복 행동.
- Target: unique START UI 반환 횟수, 반환 중심/영역을 실제 클릭한 횟수, 이후 시작 확인. 조회하지 않은 경우는 추종 성공으로 계산하지 않는다.
- Loss: 새 교정 독립 에피소드·해상도 검증과 기존 자료를 출처·게임별로 분리한다. 화면 중복 진단과 학습 표본 진단은 독립 검증과 구분한다.

공식 Kaggle 점수는 아니다. 기본 정책은 자동 교체하지 않는다. 완료 시 전체 체크포인트 SHA와 전후 평가의 가중치 일치를 검증한 뒤 `docs/goal_chain_sft_results.md`에 결과를 쓴다.

## 실행 파일

수집은 `scripts/collect_goal_chains.py`, 검증·패키지는 `scripts/prepare_goal_chain_sft.py`, 사전 점검은 `scripts/preflight_goal_chain_sft.py`다. 제출·API 감시는 `scripts/run_goal_chain_sft.py`, 완료 검증·보고는 `scripts/report_goal_chain_sft.py`가 담당한다. 생성 파일과 감사 기록은 `.tools/goal-chain-sft-v1/` 아래 보존한다. 중복 제출이나 자동 GPU 재실행은 하지 않는다.

`scripts/continue_goal_chain_sft.py`는 진행 중인 수집의 전체 성공을 기다린 뒤 위 검증·패키지·제출을 한 번만 이어간다. 제출 후 API 전용 감시와 완료 보고 프로세스를 남기며 `continuation-state.json`에 단계·실행 버전·보조 프로세스 PID를 기록한다. 수집 거절, 사전 검사 실패, 업로드·제출 불확실성이 생기면 자동 재시도 없이 차단한다.
