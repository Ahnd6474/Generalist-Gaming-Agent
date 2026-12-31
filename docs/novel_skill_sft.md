# 새 능력 중심 SFT

**완료:** 버전1은 정책200180→200300, SFT120단계와 전후24판을 모두 마쳤다. API도 `COMPLETE`이며 traceback은 없고 최종 체크포인트11개 파일의 SHA와 감사 ZIP CRC를 검증했다. PPO는 실행하지 않았다.

고정105행 평균 CE는0.353741→0.269905였다. 새 영역 선택 CE는0.897930→0.527338, tool 결과 좌표 사용 CE는0.009417→0.001869였지만 직접 클릭3행은0.508082→0.684602로 올랐다. 전체 loss 감소만으로 새 행동 습득을 판단하지 않는다.

동일3시드의 이번 실행 내 실제 비교:

| 게임/지표 | 학습 전200180 | 학습 후200300 |
|---|---|---|
| Target 원점수 |78 / 0 / 0|78 / 0 / 0|
| Target 명중 |1 / 0 / 0|1 / 0 / 0|
| Tower 실제 처치점수 |0 / 234 / 0|134 / 82 / 0|
| Tower 관측 최대 배치 수 |1 / 3 / 3|5 / 3 / 0|
| Memory 최고 짝 수 |1 / 0 / 0|0 / 0 / 1|
| Asteroid 원점수 |시작 실패 / 0 / 시작 실패|760 / 0 / 110|

Tower raw score50/534/0→434/232/0에는 웨이브 보너스가 포함되므로 위 처치점수와 구분했다. 원본 transitions의 모든 `reading_before/after.details`에서 실제 배치와 kill_points를 확인했다. 시작률은 전체10/12→12/12, Asteroid1/3→3/3이다. 자동 게임 행동은 모든 판0회였다. 실시간 실행이므로 이전 실험의 같은 정책 점수와 달라질 수 있으며, 이번 실행 내 전후 비교를 사용한다.

핵심 목표였던 **Target의 `predict_point` 선택은 전후0회**다. 도구는 실제 수집 호출의 response schema에서 학습 전63/63·후62/62회 모두 제공됐으므로 도구 누락은 아니다. 주어진 정답의 CE는 낮아졌지만 자유 플레이에서 조회 선택으로 이어지지 않았다. Memory의 `recall_observation`도0회다. Asteroid의 시작/점수 개선은 관찰됐지만3시드의 작은 진단 패널이며, Target 도구 학습의 성공이나 전체 게임의 일반 개선으로 확대하지 않는다. 모델 자동 승격과 추가 PPO는 보류한다.

원본 결과는 `.tools/novel-skill-sft-v1/output/`, 무결성 검증은 `result-audit/verification.json`, 최종 정책은 `output/checkpoints/novel-final/`에 있다. 아래는 제출 전 설계 기록이다.

이번 실험은 정책200180에서 **화면의 표적 영역 선택 → 명시적 `predict_point` 조회 → 실제 반환 좌표로 클릭**을 학습한다. 이전 사람 혼합 SFT의 단순 재실행은 아니다. 정책200180은 직전 대조 평가에서 실제 타워3/7/3개와 처치점수126/234/0을 기록한 시작 모델이다. 이전의 사람 혼합 정책200680으로 자동 교체하지 않는다.

2026-12-30 05:10:41 UTC에 [dannyahn 노트북 버전1](https://www.kaggle.com/code/dannyahn/gga-novel-region-skill-sft)을 접수했다. RTX Pro6000·Internet OFF·최대4시간이다.40개 테스트와625행의 grammar/문맥 검사, 독립 worker 시작 검사를 통과했다. 이 사전 검사는 CPU의 PIL image-grid와 실제 tokenizer/template 검사이며, GPU의 전체 processor로 모든 행을 인코딩하는 검사를 optimizer 업데이트 전에 추가로 수행한다. 접수만으로 실제 학습 시작이나 개선을 주장하지 않는다.

새 학습 자료200행은 영역 선택96개, predictor 반환값 사용96개, 직접 클릭8개다. 별도4개 에피소드의 검증51행은24/24/3개이며, 학습은11개 에피소드다. 초기 요청에는 선택된 box나 미래 좌표를 주지 않는다. 모델이 내야 하는 영역 선택 정답은 응답 label에만 있다. 조회 후 클릭 label은 실제 동결 predictor의 CPU 반환 좌표와 일치해야 한다.

조회 사슬은 현재 box 중심을 클릭하면 미래 표적 반경 밖이지만, predictor 반환점은 반경의55% 이내이고 confidence가0.75 이상인 경우만 선별한다. 직접 클릭은 현재 중심이 미래 반경의40% 이내인 경우다. 미래 native 좌표·반경·객체 식별자는 선별과 정답 근거로만 사용한다. **이는 미래 프레임의 기하학적 정답이며 실제 입력이 실행되어 명중한 시연이라고 주장하지 않는다.** 실제 환경의 추론 지연·관측 간격 차이는 플레이 평가로 확인한다. 신규 사람/모델 플레이 수집은 수행하지 않았다.

배치8개 중5개는 새 과제,3개는 기존37게임의 검증된 성공 복습이다. 복습 게임을 순환해 모든 게임을 포함한다. 120회 업데이트·학습률1e-6의 SFT만 수행하며, 좌표 head는 동결하고 PPO는 보류한다. `args.box`의 네 좌표도 별도 coordinate loss에 포함한다.

고정 검증은 새 과제51행, native 보존 진단32행, 사람 Tower12행·Memory10행으로 총105행이다. Native 검증 export는16게임만 포함하므로 Tower·Memory actor 진단을 명시적으로 보완했다. 새 과제/게임별 CE와 행동 선택·좌표·메모리 등의 field loss를 나눈다. Memory 진단은 선택된 과거 화면을 제공받은 상태의 actor 정답이며, 자발적인 조회 도구 선택 검증과는 구분한다. 원본 사람 OCR box도 이미지와 같은 letterbox 좌표로 변환한다. 새 Memory 학습 정답은 이번 실행에 추가하지 않는다.

학습 전후 Target·Tower·Memory·Asteroid를 같은3개 시드로 각각12판, 총24판 실행한다. 시작률·도구 사용·Target 명중과 Tower 실제 배치·처치를 trace에서 비교한다. 기존 자동 제어기를 복원하거나 도구가 자동으로 타깃을 선택·입력하게 하지 않는다. 이 패널은 기존 비교에도 사용한 진단 시드이며 봉인된 최종 테스트나 Kaggle 공식 점수가 아니다. 모델 승격은 자동으로 하지 않는다.

새 언어 과제의 학습/검증 에피소드는 분리돼 있지만 원래 motion head 학습·선택에 사용된 데이터 출처다. **기존 motion head 자체에 대한 독립 검증은 아니다.** 실제 게임 평가와 함께 해석해야 한다.

- 빌더: [build_novel_skill_data.py](../scripts/build_novel_skill_data.py)
- 준비·검사·실행: [run_novel_skill.py](../scripts/run_novel_skill.py)
- 학습기: [novel_skill_cycle.py](../kaggle/novel_skill_cycle.py)
- 노트북: [novel_skill_sft.ipynb](../kaggle/novel_skill_sft.ipynb)
- 생성물·사전 검사·배포 영수증·최신 실행 상태: `.tools/novel-skill-sft-v1/`

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_skill prepare
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_skill check
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_skill submit
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -m scripts.run_novel_skill snapshot
```

제출 후에는 고정된 Input·소스·노트북을 변경하지 않는다. 접수와 실제 GPU 배정·모델 로딩·SFT optimizer 시작을 구분해 `.tools/novel-skill-sft-v1/latest-status.json`과 원본 로그에서 확인한다.
