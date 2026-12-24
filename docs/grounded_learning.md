# 공개 객체 기반 교정 수집 → SFT → 새 정책 PPO

[새 실험](https://www.kaggle.com/code/dannyahn/gga-grounded-correction-sft-ppo)의 버전1을 Internet OFF·RTX Pro6000·11시간 제한으로 제출했다. 실제 학습·비교 결과는 아직 미확정이다. 이전 [분기 파일럿](branch_learning_results.md)과 원본 정책944는 보존한다. [노트북](../kaggle/grounded_learning_pipeline.ipynb), [실행기](../kaggle/grounded_experiment.py), [재생성 도구](../scripts/prepare_grounded_experiment.py)를 사용한다.

실제 모델은 정책944의 Qwen3-VL-4B-Thinking, 고정 reference는 실제 남아 있는258이다. PPO clip .2, reference KL beta .02, old-policy target KL .02를 유지한다. SFT에는 보통의 token CE만 적용한다.

## 후보와 실패 지점

`grounded_candidates.py`는 현재 공개 화면, 현재 프레임의 도구 객체, 실제 OCR 문구, 문서화된 조작 키만 사용한다. 객체 중심 클릭, 실제 시작 문구의 중심/시작 키, 문서에 있는 키의 짧은 누름, 도구 계약에 맞는 기존 제어기, 현재 객체를 포함한 확대 후보를 만든다. 새로 검출한 임의 ID를 actor의 객체 ID로 가장하지 않는다. 낡은 객체·crop 이미지를 전체 화면으로 쓰지 않는다. 무작위 좌표·1픽셀 crop·0 scroll·가짜 UI 검색어로 후보 수를 채우지 않는다. 의미 있는 선택지가4개 미만이면 보류한다. 정책 자체가 뽑은 무의미한 행동은 실패 분석을 위해 보존한다.

`failure_sampling.py`는 실제 정책 궤적에서 반복 조회, 복귀 후 정지, 실행 실패, 시작 실패, 진행 정체를 우선 표집한다. 역할/실패 종류를 분산하고 중복 공개 문맥을 제거한다. 분기 후속 궤적 안에서는 새 분기를 만들지 않는다. 비공개 점수는 실패 표집과 결과 검증에만 쓰고 후보나 교사 입력에는 넣지 않는다.

## 교정 자료와 SFT

동일 시드·동일 응답/입력 prefix에서 decoded pixel, 가상 시계, 눌린 입력, 실행 프로그램, native 판독값, 요청 문맥을 엄격히 대조한다. 불일치는 거부한다. 재시도도 점수에 따라 고르지 않는다.

교정용 분기의 후속 실행은 동일한 **공개 화면 교사**다. 강제 후보가 원래 선택보다 두 대응 반복 모두에서 native return을 개선할 때만 root 교정 정답을 만든다. 승리 궤적의 실제 입력·호출·복귀도 SFT 시연으로 저장한다. 별도의 공개 교사 궤적은 native 진행 .05 이상일 때 긍정 시연으로 보완한다. 시연 각 호출의 개별 인과 효과를 검증했다는 뜻은 아니며 `supervision_kind`로 root 교정과 구분한다. skip·crop·scroll 등은 후속 시연 정답에서 제외한다.

학습 문턱은 **중복 제거 후64개 이상·root 교정8개 이상·게임별16개/2시드 이상·sub-agent8개 이상**이다. 검증은 별도 시드 전체로 나누며16개 이상·root1개 이상·게임별4개 이상·sub-agent2개 이상이다. 학습/검증 간 동일 공개 문맥도 제거한다. 복제/epoch 증가는 고유 자료 수에 포함하지 않는다. 문턱 미달이면 학습하지 않고 근거를 남긴다.

SFT는 교정·시연을 두 번 표집하고 세 학습 게임의 유효 실행 정답 최대96개를 복습한다. 2epoch, learning rate2e-6, batch8이며 고정 검증 CE를 전후 측정한다. 과거 조회/skip 정답은 복습에서 제외한다.2048은 복습에도 넣지 않는 미학습 평가 게임이다.

## PPO와 실제 비교

SFT 뒤 **새 정책으로** 궤적·행동 확률을 다시 수집한다. 교사 결과는 PPO Q/V에 쓰지 않는다. PPO 분기의 후속 실행은 현재 고정 정책이다. 사실 궤적의 행동과 독립적으로 정책에서 표집하고 해당 사실 상태에서 실제 실행한 root 행동에 MC 결과와 leave-one-out baseline을 적용한다. 중복 표집 횟수는 유지하고 강제 후보·교사·분기 후속 token은 PPO에서 제외한다. 이는 Vine 스타일 추정의 sampled-root 확장이며 원 논문의 보장을 그대로 재현한 것은 아니다. native 성과가 같으면 비용만으로 신호를 만들지 않는다. 최소 PPO 응답16개와 세 학습 게임의 신호를 요구한다.

학습 호출당 고정1게임초를 소비한다. 실제 추론 지연의 정확한 재현은 아니다. 기존 도구/자동 제어기를 보존하며 물리 입력은4프레임 간격이다. 교정은75게임초·후속40초·노드2개/게임·후보6개·대응 후속2회, PPO는 후속25초·노드4개/게임이다.

Target의 오디오 잡음은 실제 시간의 AudioContext와 게임 Math.random을 함께 써서 같은 프레임/시드에서도 미래 표적을 바꿨다. **분기 학습 sandbox만** 로드 전 AudioContext 생성을 막는다. 기존 가상 시간 애니메이션은 유지하고 새 RAF 애니메이션도 첫 프레임에 멈춰 저장한다. 실제 게임 평가는 변경하지 않은 runtime이다. 학습/평가의 오디오에 의한 난수 진행 차이는 한계다.

고정944 / 같은 시간 환경의 기존 전체 궤적 그룹 PPO / 교정 SFT / SFT+새 PPO를 비교한다. Memory·Target·Maze로 학습하고 이 세 게임과 미학습2048을 새 시드1975001/1975002에서60초씩 독립·순차·실시간 평가한다. 총32판이며 공식 점수가 아니다. 계산량은 일치시키지 않으므로 학습 신호량과 수집 비용도 함께 보고한다.

## 실행과 출력

```powershell
python -m scripts.prepare_grounded_experiment --out .tools/grounded-learning-새버전
python -m scripts.check_grounded_experiment
python -m scripts.check_grounded_experiment --retrieve
```

결과 폴더는 `/kaggle/working/gga-grounded-results`다. `correction-train.json`, `correction-validation.json`, `data-quality.json`, `correction-collection.json`에 정답과 근거를 남긴다. `validation-before-sft.json` / `validation-after-sft.json`, `sft-training.json`, `ppo-experience.json`, `ppo-training.json`, `ppo-coverage.json`으로 실제 학습량을 확인한다. `*-evaluation.json`, 게임별 `transitions.jsonl`, `versus-group/`, `versus-frozen/`, `ppo-effect/`로 성능을 비교한다. `checkpoints/`에는 adapter·optimizer·RNG·SHA 증명이 있다. 수집 도중 자동 재개는 아직 없다.

로컬74개 테스트를 통과했다. 실제 Chromium 공개 교사 검사에서 Memory5쌍, Target16명중/18게임초, Maze150이동 후 탈출과 엄격한 prefix 재생을 확인했다. 이 수치는 **scripted 공개 교사 검사이며 Qwen 성능이 아니다**. 실제 개선 여부는32판 평가 후 판정한다.

수집기 전체의 별도 Chromium 검사에서는 계속 skip하는 시험 정책의 시작 실패에 대해 Enter를 선택했다. 두 대응 반복의 native return이 각각 .21273→.28564로 개선됐고 root 교정1개를 포함한 고유 SFT 자료3개를 생성했다. 후보6개×후속2회 모두 prefix 검증을 통과했다. 이 역시 Qwen 학습/성능 결과에 포함하지 않는다.
