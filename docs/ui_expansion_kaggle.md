# 정책1110 전체 게임 SFT 배포

새 자료와 노트북을 Kaggle에 비공개로 업로드했다.

- [학습 노트북](https://www.kaggle.com/code/dannyahn/gga-ui-expansion-policy1110-sft): **버전3 COMPLETE, SFT2epoch·556step·전후76판 평가 완료.** 유효 점수31게임에서9개 개선·6개 퇴행·16개 동일, 시작 성공68→64/76판이다. 정책1666과 모든 checkpoint 파일의 SHA를 회수·검증했다. 결과 위치는 `.tools/branch-sft-round-v1/sources/dannyahn/`이며 [후속 분기 SFT](branch_sft_round.md)는 정책1110을 선택했다.
- [학습 자료](https://www.kaggle.com/datasets/dannyahn/gga-ui-expansion-training-v1): 처리 상태 `ready` 확인. 원래 검증한133,367,798바이트 ZIP 그대로이며 SHA256은 `a817cf4e10e179ad14e344bc121fc3c26be690c7a5a42650d88b11aca22bba5e`다.
- [CPU 환경 검사](https://www.kaggle.com/code/dannyahn/gga-ui-expansion-cpu-preflight): **버전2 COMPLETE,38게임 전체 passed.** 원본 checkpoint 전체 해시·의존성·Linux 게임 실행 검사를 통과했다. 모델 플레이 평가는 아니다.
- 로컬 배포·상태: `.tools/ui-expansion-kaggle-v1/`

2026-12-25 확인 당시 GPU 주간 할당량은108,000초 중107,964.144704초 사용, 잔여 **35.855296초**였다. 초기 로컬 사전 판단에서는 실행을 막았지만, 이를 서버의 실제 거절과 혼동하면 안 된다. CPU 검사 후 **12:56:22 UTC에 정상 실행 API로 버전3을 요청했고 서버가 수락했다.** 이후 GPU 사용량이108,000초를 넘어선 시점에도 RUNNING을 확인했다. 계정·할당량 설정·결제·GPU 종류는 바꾸지 않았다. 이 관측만으로 세션이 반드시11시간 유지된다고 보장하지는 않는다.

할당량 갱신 시각은 **2026-12-26 00:00 UTC / 한국시간 오전9시**다. 버전1·2는 Quick Save만 했으므로 그 버전의 `COMPLETE`를 학습 완료로 읽지 않는다. 버전3부터 실제 실행이다. `gpu-launch.json`, `gpu-status.json`, API의 최신 상태와 실제 로그를 함께 확인한다.

실시간 로그의 언어 LoRA 로딩과 GPU명을 확인했고, 주간 사용량이 상한을 넘은 뒤에도 현재 세션이 RUNNING임을 확인했다. 현재 결과를 추적하는 로컬 프로세스는 `scripts/monitor_ui_expansion_kaggle.py --version 3`이며, 실행을 추가하거나 중단하지 않고 이 버전만 관찰한다. `.tools/ui-expansion-kaggle-v1/monitor-progress.json`에 단계·평가 판수·실제 SFT loss/step을 기록하고 종료 시 비교 보고서와 최종 checkpoint를 회수한다. 로컬 감시는 이 컴퓨터에서 동작하며 Kaggle 실행 자체와 별개다.

## 실행 구성

1. 원래 **정책1110**에서 실제 가중치를 로드한다. 대체 fresh 모델을 허용하지 않는다.
2. 전체38게임×2개 평가 시드로 학습 전76판을 실제 플레이한다.
3. 전체37학습 게임의 자료를 섞어 SFT2epoch 학습한다. PPO는 실행하지 않는다.
4. 같은38게임×같은2시드로 학습 후76판을 플레이하고, 게임별 원점수·정규화 점수·시작·행동·도구·반복·fallback·지연·화면을 비교한다.

GPU는 기존 선호대로 **RTX Pro6000 1장**, Internet OFF, 모델은 원래 `qwen-lm/qwen-3-vl/Transformers/4b-thinking/1`이다. 최대11시간이며, 마지막 평가를 위해2시간10분을 남긴다. 학습이 예산 안에 끝나지 않으면 체크포인트와 정확한 진행 위치를 저장하며 미완료 학습을 완료로 표시하지 않는다.

평가 시드는 `[2675001,2675002]`, 평가 sampling seed는2679000이다. 두 단계에서 게임 순서·시간·하네스·추론 설정을 동일하게 유지하며, 학습 데이터와 평가 시드가 겹치면 중단한다. 기본 게임당60초, Maze/Pong/Tower/Mini Golf120초, Bowling240초로 단계당 명목90분이다. 실제 소요는 시작·모델 호출·정리 비용이 추가된다.

`evaluate_before_sft=True`와 `evaluation_inference_only=True`를 사용한다. 평가에서 학습에만 필요한 확률 계산과 rollout tensor 저장을 생략한다. 전체 평가를 끝내야 비교 보고서를 만들고, native 점수가 없거나 유효하지 않은 판은0점으로 바꾸지 않는다. 결과는 `pre-sft.json`, `sft-eval.json`, `comparison.json`, `analysis.md`, `analysis.html`, 각 판의 화면·trace에 저장된다. 공식 Kaggle 점수는 아니다.

업로드한 train은2,940행이다. 현재 노트북의 기본 준비 과정은 기존 정답을 유지하면서 도구 조회·기억·조회 후 행동의 인터페이스 복습을 추가해 **4,448행**으로 만들었다. 로그에서 native-event 표시2,363행·public tool replay2,085행,37게임 누락0개를 확인했다. tool replay는 게임 성공 시연으로 표시하지 않는다. 준비 원본과 실제 SFT 입력 행 수를 구분한다.

## 원래 정책 확인

Input은 `dannyahn/gga-grounded-resume-387257053`의 `checkpoints/sft-final`이다. 첫 CPU 검사에서, 로컬 예산 후속 실행이 재저장한 checkpoint의 optimizer·progress·어댑터 설정 직렬화와 원래 Input이 다르다는 것을 발견했다. 실제 adapter 가중치와 policy 메타데이터는 같고, 어댑터 설정의 차이는 `target_modules` 목록 순서뿐이었다.

검사를 우회하지 않고 Kaggle 원본의 checkpoint 명세를 직접 받아 고정했다. 원본 명세 SHA256은 `a3cd31a3a2a04b2dc0a2de58572142749fe4ec4a5cf92bfaf584ddf830814206`다. 원본의 모든 파일을 명세와 대조하며, 추가로 정책1110과 아래 모델 가중치를 확인한다.

- adapter 가중치: `4f0041882e34310f409223937e3da9fd2beb288f54e4500a32d4b113a79276f5`
- policy.json: `d8a849251a443d7e1efd1643104176c0747f62e26fefcd840308806b07c8c1d0`
- 학습 가능 파라미터 digest: `a629b2d4ae0835661ee4a9dbe731a7afb93dbadff3b4c654f6b284e8fedc5a4d`

새 자료 SFT이므로 정책1110의 adapter를 초기 가중치로 쓰고 optimizer는 새로 만든다. 이전 자료·이전 학습 위치의 정확한 resume와 구분한다. 이후 같은 실행을 중간 재개할 때만 새 출력의 `RESUME_CHECKPOINT`를 사용한다.

## 실행 상태 확인·중단 후 재개

배포본은 이미 다음 Input을 연결했다: 새 전체 게임 자료, bitsandbytes, 기존 GGA data의 브라우저·시스템 라이브러리, 원래 정책1110, 고정 Transformers/PEFT wheel, 별도 OCR환경, Playwright, 원래 Qwen 모델. OCR은 학습 환경의 패키지를 교체하지 않고 별도 target에 설치한다.

```powershell
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 scripts/push_ui_expansion_kaggle.py run
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 scripts/push_ui_expansion_kaggle.py status
```

실행기는 할당량을 기록하고 서버에 일반적인 실행 요청을 보낸다. 이미 RUNNING/QUEUED이면 새 실행을 중복 요청하지 않는다. 별도 자동 예약은 만들지 않았다. GPU 학습 loss와 학습 전후 모델 성능 결과는 아직 확인되지 않았다. 로컬 소형 fixture의 SFT 테스트 수치는 정책1110 학습 결과가 아니다.

자료 ZIP 안의 노트북은 이전 준비 시점의 사본이다. 이번에는 업로드된 학습 노트북 또는 현재 `kaggle/ui_expansion_learning.ipynb`을 사용한다. 새 배포본은 원본 체크포인트 고정·오프라인 의존성·OCR 연결·학습 전후 비교를 추가한 현재 controller를 직접 포함한다.
