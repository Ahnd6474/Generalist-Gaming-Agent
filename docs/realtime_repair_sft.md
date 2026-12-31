# 실시간 입력 교정과 native 좌표 MSE

## 75단계 체크포인트 재개

재개 실행을 완료했다. **75+9=84단계·정책1194**와 두 MSE head를 저장하고, 재사용한 사전48판과 새 사후48판을 비교했다. [최종 결과](realtime_repair_sft_results.md): 전체 유효 평균0.16344→0.15173, Target 평균1626→1105.8이다. Tower 시작은3/6→6/6이지만 실제 처치는0/6으로 그대로이고150점은 웨이브 보너스였다. 조회 증가와 문맥 초과18회를 확인해 모델 자동 승격은 보류한다. 새 GPU 작업이나 PPO를 추가 실행하지 않았다.

사용자 요청에 따라 [GGA Realtime Native MSE Resume](https://www.kaggle.com/code/flowkite/gga-realtime-native-mse-resume)를 별도로 준비했다. `.tools/realtime-repair-resume-v2/`에 입력·소스·사전 검사·접수·최종 비교를 보존한다. 버전1의 소스와 실패 결과는 변경하지 않는다.

정책1185의75단계 체크포인트에서 Adam optimizer와 Torch CPU/CUDA 난수 상태를 복원하고, 같은671행·같은 표집 순서의 남은9개 batch만 SFT한다. 최종 누적 목표는84단계·정책1194다. 작은 실제 optimizer 실험에서 연속84단계와75단계 저장·복원 후9단계의 가중치 일치를 확인했다. GPU 비결정성까지 동일하다고 보장하는 검사는 아니다.

기존 정책1110의 전체38판·Tower/Target 추가10판과236문항 고정 loss를 재사용한다. 12개 집중 평가 trace와 공개 화면330개를 회수했고, 모델·하네스·평가 설정·고정 문항·이미지 SHA를 검증한다. 새 모델을 정책1185의 별도 사전 평가와 비교하는 것이 아니라, 기존 정책1110 기준과 비교한다. 추론 하네스의 소스·AST가 달라지면 재사용을 거부한다.

SFT 직후 `sft-language-final`, Tower 좌표 head 학습 직후 `sft-point-head`를 추가 저장한다. 따라서 후속 Target MSE 오류가 완료된 언어 SFT를 함께 잃게 하지 않는다. SFT는 도구 선택·행동을 포함한 Qwen CE이며, 그 뒤 좌표 MSE는 고정된 Qwen 특징의 Tower head와 공개 두 프레임 기반 Target 보조 head를 각각 학습한다. Target MSE는 Qwen trunk에 역전파하지 않는다. 실제 평가에서는 한 에이전트의 Qwen·도구·자동 추적·보조 head를 함께 실행한다.

재개 묶음의 사전 검사는14개 단위 검사,69개 문맥 사례, 독립 worker 초기화, 이미지 참조6,782개 존재 확인을 통과했다. 기존48판은 GPU에서 다시 실행하지 않는다. 신규 실행은 최대3시간·RTX Pro6000·Internet OFF이고 PPO는 보류한다. 실제 GPU 접수와 학습 단계는 `run-upload.json`·`round-state.json`으로 확인하며, 준비 완료를 학습 완료로 표시하지 않는다.

## 중단된 버전1

버전1은2026-12-27 18:25 UTC에 오류로 중단됐다. 학습 전 전체38판·추가10판과 SFT84/84step은 완료했지만, Target motion MSE 입력을 읽을 때 Windows의 `images\...` 경로가 Linux에서 그대로 해석돼 `FileNotFoundError`가 났다. Target native MSE와 학습 후 실제 평가는 수행하지 못했다. 현재 학습 중이 아니다.

SFT 마지막 batch CE는0.51359다. Tower 좌표 head 검증 MSE는0.05899→0.01431로 줄었지만 중앙 픽셀 오차83.17px로 활성화 기준48px를 넘어서 비활성화됐다. 최신 디스크 체크포인트는75step의 정책1185이며 learner·adapter·manifest 파일 SHA를 모두 검증해 `.tools/realtime-repair-sft-v1/failed-output/`에 보존했다. 메모리에서 실행된84step의 정책1194를 저장 완료 모델이라고 표시하지 않는다.

로컬 생성기는 새 이미지 참조를 POSIX 형식으로 저장하고, reader는 기존 Windows 참조도 안전하게 읽도록 수정했다. 경로 이탈 차단을 포함한7개 단위 검사와 전체3,391행·이미지 참조6,782개 존재 확인을 통과했다. 이 수정은 기존 Kaggle 버전1을 변경하거나 새 GPU 실행을 시작한 것이 아니다.

정책1110에서 Tower·Target 교정 SFT와 별도의 연속 좌표 MSE 학습을 진행한다. PPO는 보류한다. 학습 전후 모두 같은 수정 하네스와 같은 평가 시드를 사용하며, 기존 정책1247의 공식 제출과는 별도 실행이다.

## 준비한 자료

로컬에서 실제 평가와 같은 unpaused20Hz 브라우저로28판을 수집했다. Tower는 학습8판·검증4판 모두 실제 배치 후2웨이브·처치150점·목숨20을 확인했다. Target은 학습12판·검증4판을 각각 실시간30초가 끝날 때까지 실행했다. 이 결과는 교사의 자료 품질 검사이며, Qwen의 성능 개선 결과가 아니다.

새 언어 SFT는271행이다. Tower의 Escape 누름→해제→종류 선택→해제와 실제 배치, 웨이브 시작을 교정하고, Target의 공개 UI 좌표 사용·추적 불확실성 감지·재조회 후 실제 명중을 다룬다. 주입한 잘못된 행동 자체는 정답에서 제외한다. 기존37게임 성공 시연400행을 복습으로 섞어 총671행·1epoch·예정84optimizer step을 사용한다. 고정 loss 패널은236행이며, 공유 화면 진단과 학습 자료 진단은 독립 검증과 구분한다.

수집 원본의 검증126행 중8행은 학습 자료와 동일한 이미지 SHA를 포함했다. 원본 수집은 보존하고, 해당8행은 새 SFT·검증 모두에서 제외했다. 새 교정 검증118행은 학습 이미지와 중복되지 않는다. 제외 사유와 원본 manifest는 입력 묶음의 `holdout-curation/`에 남긴다.

## 좌표 목표

Tower에는 실제 배치가 증가한 클릭 좌표155행·검증62행을 준비했다. 과거 좌표 head의 학습 가중치는 찾지 못했으므로 호환 구조를 새로 초기화한다. SFT 이후 Qwen의 고정된 시각 특징으로 연속 정규화 좌표 MSE를 학습한다. UI 도구가 반환한 정확한 좌표는 유지하며, 검증 오차와 최대 이동 거리 조건을 통과한 보정만 적용한다.

Target에는 사람 클릭 대신 게임의 실제 객체 위치를 학습 정답으로 사용한다. 공개 화면의 한 객체와 고유하게 대응하는 실제 객체 ID를 찾고, 같은 객체의 미래 위치와 실제 클릭 효과 프레임의 위치를 저장한다. 학습2,234행·검증1,157행이다. 여러 객체를 평균하지 않으며, 중간 클릭으로 객체가 사라진 경우는 미래 정답을 추정하지 않고 제외한다. 늦은 스크린샷과 애매한 객체 대응도 제외한다.

Target의 작은 motion head는 연속된 공개 이미지 패치2개와 공개 추적·입력 지연 특징을 입력받는다. 좌표 MSE와 조준 가능 여부를 학습한다. native 상태는 수집·정답 파일에만 있고 모델 메시지나 실제 추론 도구에는 없다. 이 단계의 MSE는 작은 head를 학습하며 Qwen trunk로 역전파하지 않는다. 기존 추적이 확실할 때는 기존 제어기를 유지하고, 불확실한 경우의 보정은 별도 검증 기준을 통과해야 활성화한다.

## 실행·검증

비공개 [GGA Realtime Native MSE SFT](https://www.kaggle.com/code/flowkite/gga-realtime-native-mse-sft)에서 정책1110·fresh optimizer·학습률3e-6·최대4시간·RTX Pro6000·Internet OFF로 실행한다. GPU 시작 여부와 실제 학습 단계는 `.tools/realtime-repair-sft-v1/`의 접수 및 상태 파일로 확인한다. 노트북을 준비한 것과 optimizer가 실행된 것을 구분한다.

평가는38게임 전후 각1판에 Tower·Target의 추가5시드씩을 더해 총96판이다. 게임별 loss뿐 아니라 Tower의 배치 시각·처치·반복 클릭·키 해제, Target의 명중·오발·실제 head 사용 여부를 trace로 비교한다. 공식 Kaggle 점수와는 다른 자체 평가다. 새 모델은 결과가 나오기 전 기본 정책으로 승격하지 않는다.

로컬 사전 검사는 정확한 ZIP·파일 SHA·학습 정답 JSON·분할·독립 worker 초기화와69개 문맥 크기 사례를 통과했다. CPU 이미지 토큰 추정이므로 실제 Linux GPU processor와 MSE 특징 추출의 실행 성공까지 입증하지 않는다. CPU 단위 검사에서는 연속 MSE gradient·사라진 객체 마스킹·비공개 특징 차단·실제 클릭 효과 프레임 정답을 확인했다.

준비·실행은 `scripts/prepare_realtime_repair_sft.py`, `scripts/preflight_realtime_repair_sft.py`, `scripts/run_realtime_repair_sft.py`이며, 후속 다운로드·비교는 `scripts/report_realtime_repair_sft.py`가 담당한다. 수집 원본과 체크포인트는 자동 삭제하지 않는다.
