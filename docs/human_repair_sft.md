# 기존 사람 시연에서 찾은 교정 자료와 SFT 대조 실험

**완료:** 두 arm180단계씩·총36판 평가를 완료했고 모델22개 파일을 검증했다. Native 대조는 Tower 실제 처치126/234/0을 기록했지만 사람 혼합은 시작0/3이었다. Memory는 혼합 최고 짝 수2/0/1이나 재시작과 조회0회가 남았다. [완료 결과](human_repair_sft_results.md)를 우선하며 아래 접수/준비 상태는 이력이다.

이번 실험은 정책1227에서 기존 복습만 하는 SFT와 사람 자료를 섞는 SFT를 비교한다. 현재 모델 소유 행동 하네스에서 평가하며, 과거 자동 제어기 점수는 사람 SFT 효과 판단에 사용하지 않는다. PPO는 실행하지 않는다. 실제 접수·GPU·학습 상태는 `.tools/human-repair-sft-v2/run-upload.json`, `latest-status.json`을 우선한다. 로컬 준비v1은 데이터만 업로드한 뒤 Tower 원본 추가 정제를 위해 보존했으며 노트북/GPU는 접수하지 않았다.

## 찾은 자료

기존 `human_play/sft/game-outcomes-v4/actor`의 공개 화면 결과·누름/해제·이전 상태·학습/검증 분리를 재사용하고 Tower는 원본 녹화까지 다시 조사했다. 원본과 기존 자료는 변경하지 않았다. 최종 자료는 `human_play/sft/repair-curriculum-v5/`다. 이전 로컬 정제 시도들은 보존했다.

| 게임 | 채택한 실제 사람 학습 행동 | 선택 근거 |
|---|---:|---|
| Tower | 20 | 시작1·선택2·지속된 배치15·웨이브 전환2. 대기4개 제외. 20개 중18개는 이후 처치 점수가 포함된 공개 점수 증가 근거와 연결. |
| Target | 64 | 256개 명중 확인 자료 중 제한 표집. 그중48개는 직전 입력의 miss 증가 후3초 안에 명중한 실제 복구 입력. 나머지16개는 일반 명중. |
| Memory | 42 | 실제 짝이 후속 두 화면에서 유지된 입력. 이전에 관측된 공개 화면을 참조하는 도구 정답42개를 별도 출처로 추가. |
| 나머지7게임 | 154 | Mines/Pong/Hextris/Phaser/Pixel Hop/Off Line 각24개, Diegeist의 국소 이동10개. Diegeist를 전투 성공으로 부르지 않음. |

학습은 **실제 사람 입력280개 + 파생 공개 화면 조회42개 = 322행**이다. 전체 검증 묶음은 사람 입력148개와 조회10개로158행이며, GPU 고정 loss panel에서는 게임별 source unit과 행동 유형을 함께 표집한다. Tower 시작·선택·배치·웨이브 유형도 검증에 남긴다. 원본의 조회용 사본·다른 사람 자료 버전을 중복 합치지 않는다.

Tower 두 원본에서 공개 처치 점수 근거18/34구간을 찾았다. 고정된 원본 코드의 점수 증가는 `enemy.score`와 `50*wave`뿐이다. 따라서 단조 증가·동일 시도·재시작 배제·후속 OCR 확인을 만족하는 점수 delta 중50의 배수가 아닌 증가는 처치 점수를 포함한다. 이는 공개 점수에 대한 버전 한정 추론이며 native hook 인증이나 특정 타워의 인과 기여도는 아니다. 학습 시점 뒤의 점수·결과 화면은 감사 근거에만 남기고 actor prompt에 넣지 않는다. 시작 입력은 원본 frame17/26에서 버튼 클릭과 overlay 소멸을 직접 검토했고 [공개 UI 검토 기록](../human_play/annotations/tower_start_review.json)을 남겼다.

변환은 원본 이미지를800×900 안에 비율 유지·letterbox하고 같은 affine 변환을 실제 입력 좌표·held 포인터·이전 조작에 함께 적용했다. 사람 좌표만 현재 simulator로 비율 환산한 것이 아니다. 모든 움직임·누름/해제·유지 시간은 보존한다. 이 이미지 변환이 실제 simulator의 UI 재배치를 재현하는 것은 아니므로 실제 플레이에서 일반화 여부를 확인한다. 변환 후 실제 사용 이미지의 학습/검증 SHA 중복은0개다.

## Memory의 도구는 화면 기록만 반환

`recall_observation(frame_ids)`는 모델이 이전에 관측한 화면 중 최대4장을 명시적으로 골라 다시 보는 범용 도구다. 최대128개 관측의 frame/time 목록을 제공하며, 다른 episode·미래·저장되지 않은 frame은 거부한다. 카드 ID를 추출하거나 짝을 고르거나 입력을 실행하지 않는다. 현재 이미지와 조회한 과거 이미지 최대4장, 합계 최대5장으로 제한한다.

사람이 이 도구를 사용했다고 기록하지 않았다. 조회 정답은 기존 사람 입력에 포함돼 있던 **과거 공개 화면 참조**를 별도 교정으로 옮긴 것이다. 숨은 카드 배치·감사용 face ID·미래 결과는 actor 입력에 넣지 않는다. 같은 도구·목록 형식·이미지 순서가 학습과 실제 하네스에 적용된다. 기존 Memory42행은 조회→현재 화면을 기준으로 실제 사람 입력을 선택하는 두 종류의 SFT 정답이 된다. 이로써 기억 도구 선택을 가르치지만, 모델이 이를 유용하게 사용하는지는 실제 게임으로 검증해야 한다.

## 대조 조건

- 시작 모델: 선택된 정책1227의 검증된 동일 가중치. 각 arm 시작 시 모델·optimizer 상태를 독립 초기화한다.
- Control: native 시연만 사용. Treatment: 배치8개 중4개를 같은 게임의 사람/공개 조회 정답으로 교체한다.
- 각 arm180 update, learning rate2e-6. **게임 선택을 먼저 고정하고 source row를 나중에 골라 같은 step·slot의 게임 종류가 두 arm에서 동일**하도록 했다. 종료 시 전체 game exposure 일치를 검사한다.
- 기존37게임 복습을 유지한다. Tower는 main의 시작·선택·배치·웨이브 단계를 먼저 표집하고 Escape 취소 편향을 제외한다. Memory의 출처가 불명확한 legacy 메모리 문자열은 제외한다.
- 사람 자료의 출처 가중치1/0.5를 실제 행별 응답 CE에 반영한다. 각 행을 token 수의 역수로 가중해 긴 sequence가 토큰 수만으로 지배하지 않도록 한다. 사람 자료를 PPO 경험으로 취급하지 않는다.
- action selection·coordinates·memory(조회 frame 선택)·arguments·communication·syntax/EOS loss를 분리 기록한다. syntax만 잘 맞혀 얻는 감소와 실제 입력 필드 개선을 구분한다.
- 기준 정책과 두 SFT arm을 Tower·Target·Memory·Asteroid의 같은3시드9515001/2/3로 평가한다. 총36판이며 같은 recall 하네스를 사용하므로 이전 평가 결과는 재사용하지 않는다. 자동 제어기0개 조건을 감사한다.
- 검증은 Tower·Target·Memory를 반드시 포함한다. Tower 배치/처치, Target 명중/시작, Memory 짝/관측 재사용과 공통 반복·지연·도구 후 실제 입력을 확인한다. validation 자료와 source sibling을 train에 넣지 않는다.
- RTX Pro6000, Internet OFF, 최대4시간. 동등 update 수와 게임 노출 수를 맞추지만 응답 길이·이미지 수에 따른 계산량까지 동일한 실험은 아니다. 게임당3시드이며 공식 Kaggle 점수·sealed test도 아니다.

## 구현과 검사

- [사람 자료 추출](../human_play/repair_curriculum.py), [전용 로더](../kaggle/human_repair_data.py)
- [범용 공개 화면 조회](../kaggle/observation_recall.py), [대조 학습/평가 실행기](../kaggle/human_repair_cycle.py)
- [Kaggle 노트북](../kaggle/human_repair_sft.ipynb), [배포 준비](../scripts/prepare_human_repair.py), [검사](../scripts/check_human_repair.py), [API 접수](../scripts/run_human_repair.py), [5분 간격 모니터](../scripts/watch_human_repair.py)
- [관련 단위 검사](../tests/test_human_repair.py)와 기존 SFT 필드·모델 소유 하네스·문맥 예산·분산 SFT 검사37개 통과.
- 로컬 검사는 저장된 PIL image-grid와 정확한 tokenizer/chat template을 사용한다. 전체 GPU processor를 로컬에서 실행한 것으로 주장하지 않으며 실제 GPU worker가 모든 정답을 encode해 **첫 update 전에** 다시 검사한다.

실행 후에도 더 나은 arm을 기본 모델로 자동 승격하지 않는다. Tower는 공개 점수 기반의 처치 포함 근거이며 개별 타워 기여도 인증은 아니라는 점, Memory는 한 녹화의 자료라는 한계를 결과와 함께 보고한다.

## 접수 기록

2026-12-30 02:37 UTC에 dannyahn의 [GGA Human Repair Controlled SFT](https://www.kaggle.com/code/dannyahn/gga-human-repair-controlled-sft) 버전1을 API로 접수했다. 비공개 Input v2·Internet OFF·RTX Pro6000·최대4시간이며, 접수 시점에는 GPU 배정·optimizer 실행은 확인되지 않았다. 실제 상태는 `.tools/human-repair-sft-v2/latest-status.json`으로 확인한다. 최종 로컬 검사는 native320+human322+held88, 총730행을 검사했고 최대 prefix5900·응답317토큰·이미지5장이었다. 독립 worker startup과37개 검사가 통과했으며 전체 GPU processor는 update 전에 다시 검사한다.

첫 상태 조회(02:38 UTC)는 RUNNING·GPU 배정·traceback 없음이었다. 이 시점에는 HUMAN_REPAIR 단계/optimizer 로그가 아직 없어 모델 로딩·SFT 시작은 미확인이다. PID25160의 로컬5분 모니터가 정확한 버전1을 조회하며 두 arm의 체크포인트를 별도로 회수한다.
