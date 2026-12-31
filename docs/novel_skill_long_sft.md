# 동일 방식의 SFT 장기 재개

**중단·보존:** 사용자 지시로2026-12-30 12:10 UTC에 중단했고 `CANCEL_ACKNOWLEDGED`를 확인했다. 정책201500(추가1,200단계)과200900의22파일 SHA, 학습/평가 기록178개를 회수했다. 전체 이미지 원본은 Kaggle에 남기고4,742개 파일 목록을 보존했다. `.tools/novel-skill-long-v1/preserved/backup.json`이 보존 증명이며 후속 실행은 [balanced_chain_sft.md](balanced_chain_sft.md)를 따른다. 아래2,400단계 계획은 완료된 것으로 읽지 않는다.

2026-12-30 09:50:46 UTC에 [dannyahn 장기 SFT 노트북 버전1](https://www.kaggle.com/code/dannyahn/gga-novel-region-skill-long-sft)을 접수했다. 승인된 RTX Pro6000·Internet OFF·최대19,800초를 유지한다. 접수만으로 GPU 배정이나 실제 optimizer 시작을 주장하지 않으며 `.tools/novel-skill-long-v1/latest-status.json`과 원본 로그에서 구분한다.

사용자 요청으로 정책200300에서 현재 SFT를 **추가2,400단계** 이어간다. 이전120단계 대비20배의 추가 업데이트다. 새 과제200행·기존37게임 자료320행·고정 검증105행을 유지한다. 데이터 추가 수집이나 PPO가 아니라 같은 방식에서 학습량을 늘리는 실험이다.

**실제 데이터 구성 점검:** 동결된 실행 소스4개와 로컬 로더의 SHA가 일치함을 확인하고 `.tools/novel-skill-long-v1/data-audit.json`에 기록했다. 한 행은 모델 호출 하나의 SFT 정답이며 완전한 게임 에피소드가 아니다. 원본37게임2,940행 중 필터·상한으로320행을 선택했다. 이320행을 전부 완주 성공 시연이라고 표현한 것은 부정확하다. Blarglike·Off Line은 각각 `fresh_verified_startup_only` 1행, 즉 시작 입력만 있다. Memory23행은 모두 child 반환(critic6·perceive7·skill5·coach5)이며 main actor 행동/조회 선택 행은0이다. Tower24행은 main22·skill2로 시작2·선택6·배치6·웨이브7·main 호출1·반환2다. Asteroid는8행이다.

새 과제200행은 전부 Target이며 영역 선택96·실제 predictor 반환 좌표 클릭96·직접 클릭8이다. 같은96사례의 조회/후속 행동을 별도 정답으로 표현한다. 원본은11개 학습 에피소드의 native 미래 좌표를 label로 쓴 스냅샷이며 사람 시연이나 새 실제 명중 궤적이 아니다. 지금 학습 배치에 사람 플레이 행은 없다. 사람 Tower12·Memory10행은 고정 검증에서만 쓴다. 전체105행 검증은 native32·신규Target51·사람22행이다. 새 Target 과제를 배치5/8로 반복하고 남은3/8에서37게임을 순환하므로, 전체 게임의 새로운 능력을 고르게 가르치는 구성으로 해석하지 않는다. 실행 중인 Input·비율·소스는 이 점검으로 변경하지 않았다.

배치8개 중5개는 새 영역 선택/predictor 결과 사용 과제,3개는37게임 복습이며 학습률1e-6을 유지한다. 자동 게임 제어기를 복원하지 않는다. 기존 coordinate/motion head도 동결하며 명시적인 모델 도구 선택만 허용한다.

정책200300의 체크포인트11개 파일을 검증했다. AdamW504개 상태의 step이 모두120이며, 가중치·optimizer moments·CPU/CUDA RNG를 복원한다. 데이터 표집도 이전120단계 다음부터 이어간다. 각 평가 뒤에는 평가 직전 저장된 optimizer/RNG를 복원해 진단 실행이 이후 SFT의 난수 경계를 바꾸지 않게 한다.

200단계마다 체크포인트를 저장하고600·1200·1800·2400단계마다 고정 검증과 Target·Tower·Memory·Asteroid 각3시드를 실행한다. 계획된 정책은200900·201500·202100·202700이다. 새 플레이 평가는 총48판이며, 기준 정책200300의 완료된12판은 재사용한다. 기준선 재사용 전 전체 동결 소스의 SHA, 평가 설정, 정책 가중치, 검증 row ID, 완료 상태와 모델 소유 행동을 대조한다. 실시간 타이밍 변동과 이미 비교에 사용한 진단 시드라는 한계는 유지한다.

최대 세션은5시간30분(19,800초)이다. 준비 시 계정의 GPU 가용 예산은 약6시간21분이었다. 앞선 실측은 SFT120단계 약650초,4게임12판 약950초였으므로 추가 학습·중간 평가에 약5시간을 예상한다. 플랫폼 배정 대기는 별도다. 실행이 느려지면 남은 세션30분을 남긴 경계에서 현재 상태를 `paused`로 저장한다. 완료하지 않은2,400단계를 완료했다고 보고하지 않는다.

지표는 새 영역 선택·반환 좌표 사용·직접 클릭의 별도 CE, 고정 게임별/필드별 loss, 실제 도구 사용·명중·시작·Tower 배치와 실제 처치다. 웨이브 보너스를 처치 성과로 취급하지 않는다. 중간 모델들을 보존하고 loss만으로 기본 모델을 자동 교체하지 않는다. PPO는 계속 보류한다.

42개 테스트와625행 CPU image-grid/실제 tokenizer-template 검사, 독립 worker 사전 검사를 통과했다. GPU의 전체 processor 검사는 optimizer 업데이트 전에 모든 행에 대해 추가 수행한다. Tiny AdamW 검사는 RNG/moments를 복원한 재개와 중단 없는 업데이트의 최종 가중치가 동일함을 확인한다. 기준 하네스·평가 설정·검증 행이 바뀌면 재사용을 거부한다.

- 노트북: [novel_skill_long_sft.ipynb](../kaggle/novel_skill_long_sft.ipynb)
- 실행기: [novel_long_cycle.py](../kaggle/novel_long_cycle.py)
- 준비/검사/API 실행: [run_novel_long.py](../scripts/run_novel_long.py)
- 원본 준비·배포 영수증·현재 상태: `.tools/novel-skill-long-v1/`

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_long prepare
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_long check
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_long submit
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_long snapshot
```

노트북 접수, GPU 배정, 모델 로딩, `resume-audit.json`의 optimizer 재개, 실제 SFT step은 서로 구분한다. 제출된 Input과 소스는 고정하며 기존 완료된 실험도 보존한다.
