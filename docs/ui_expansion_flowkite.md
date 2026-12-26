# flowkite 전체 게임 SFT 실행

새 계정용 [노트북](https://www.kaggle.com/code/flowkite/gga-ui-expansion-policy1110-sft)과 [로컬 사본](../kaggle/ui_expansion_flowkite.ipynb)을 준비했다. 인증 정보는 로컬 DPAPI 암호화 저장소로 분리했고, Git·노트북·Dataset에는 포함하지 않는다. 기존 계정의 인증 정보와 실행은 변경하지 않는다.

## 입력과 학습 순서

- 비공개 학습 자료: `flowkite/gga-ui-expansion-training-v1`
- 비공개 오프라인 의존성·원래 정책1110: `flowkite/gga-ui-expansion-dependencies-v1`
- 원래 베이스 모델: `qwen-lm/qwen-3-vl/Transformers/4b-thinking/1`
- GPU 실행에는 `generalist-gaming-agent` 대회 입력도 연결한다.
- Internet OFF, 요청 GPU RTX Pro6000 1장. 실제 장치가 다르면 모델 로드 전에 중단한다.

정책1110의 모든 checkpoint 파일을 원본 명세로 검증한다. 전체38게임×2시드 학습 전76판 →37게임 SFT2epoch →동일76판 학습 후 평가 순서다. PPO는 사용하지 않는다. 최대11시간이며 학습 후 평가 예산2시간10분을 예약한다. 비교 조건과 점수 누락 처리 방식은 [공통 실행 설명](ui_expansion_kaggle.md)을 따른다. 공식 Kaggle 점수와 구분한다.

원본 train2,940행을 준비 과정에서4,448행으로 확장한다. native-event 표시2,363행과 public-tool-replay2,085행으로 구분하며, 인터페이스 복습을 모두 실제 게임 성공 시연으로 표시하지 않는다.

## 확인된 실행 이력

**GPU 버전3 COMPLETE를 확인했고 SFT2epoch·556step·전후76판 평가를 완료했다.** 유효 점수31게임에서6개 개선·8개 퇴행·17개 동일, 시작 성공67→65/76판이다. 전체 checkpoint SHA를 검증해 `.tools/branch-sft-round-v1/sources/flowkite/`에 회수했다. 두 실행의 원래 정책1110을 묶어 비교하면 시작 성공88.8%, 공통 판독 점수 평균0.17166, 반복 행동 비율15.1%로 두 SFT 후보보다 좋았다. [후속 분기 SFT](branch_sft_round.md)는 원래 정책1110을 선택했다. 아래는 실행 준비·진행 당시 기록이다.

- GPU 버전2: 메타데이터의 `NvidiaRtxPro6000` 요청과 달리 실제 Tesla T4가 배정됐다. 장치 검사에서 중단됐으며 모델 학습은 시작하지 않았다.
- CPU 버전1: 독립 입력 구성에서 `gga` 모듈 검색 경로가 빠진 것을 확인했다. controller에 실제 harness 경로를 명시하도록 수정했다.
- CPU 버전2와 GPU 버전3을 다시 제출했다. GPU 버전3은 준비 작업 전에 장치부터 검사하고, 대회 입력을 연결한다. 실제 로그에서 NVIDIA RTX PRO6000 Blackwell Server Edition 배정·오프라인353파일 검증·브라우저 실행·4,448행 준비·전체38게임 환경 검사 통과를 확인했다. 정책1110의 LoRA252모듈/504텐서/16,515,072학습 가능 파라미터 로딩 후 첫 Pong의 실제 플레이가 시작됐다. 현재는 학습 전 평가 단계이며 SFT optimizer step은 아직 확인 전이다. 실제 진행은 아래 감시 기록을 기준으로 확인한다.
- 기존 `dannyahn` GPU 버전3은 별도 실행으로 유지한다. 두 계정의 결과와 진행 상황을 혼합하지 않는다.

## 상태와 결과 확인

```powershell
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 scripts/push_flowkite_ui.py status
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 scripts/monitor_ui_expansion_kaggle.py --owner flowkite --profile flowkite --version 3 --root .tools/ui-expansion-flowkite-v1 --once
```

로컬 감시 기록은 `.tools/ui-expansion-flowkite-v1/monitor-progress.json`이다. `RUNNING`만으로 실제 모델 로딩이나 optimizer step을 주장하지 않는다. 실제 GPU·LoRA 로딩·학습 전 완료 판 수·`SFT_PROGRESS`를 각각 확인한다. 실행 완료 시 필터링한 비교 보고서와 최종 checkpoint를 `gpu-output-v3`에 회수한다. 로컬 감시는 원격 실행과 별개이며 이 컴퓨터의 프로세스가 유지돼야 한다.

노트북은 출력에 `pre-sft.json`, `sft-eval.json`, `comparison.json`, `analysis.md/html`, 게임별 화면·trace와 SFT checkpoint를 저장한다. 실패·중단·학습 미완료는 결과에 구분한다.
