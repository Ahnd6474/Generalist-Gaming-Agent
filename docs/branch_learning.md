# 실제 궤적의 분기 비교와 행동별 기여도 학습

첫 실제 실험은 [24판 비교 결과](branch_learning_results.md)를 완료했다. 분기군은 유효 PPO 응답1개·2step, 교정 정답0개라 SFT는 실행하지 않았으며 기존 그룹 PPO 대비 성능 개선을 확인하지 못했다.

`kaggle/branch_learning_pipeline.ipynb`는 기존 정책944에서 시작하는 짧은 대조 실험이다. 기존 자동 제어기와 도구·main/sub-agent 호출·복귀를 유지한다. 실제 정책944 가중치를 확인하며, 이 컴퓨터에 없는 정책71 대신 현재 실행 계열의 **실제 reference258**을 고정한다. PPO clip .2, reference KL beta .02, old-policy target KL .02를 유지한다. SFT에는 ordinary CE만 적용한다.

## 학습 절차

1. 정책을 고정하고 게임을 플레이해 실제 궤적, 요청·응답·기억, 행동 token과 sampling log-probability를 보존한다.
2. 실제 궤적에서만 결정 지점을 선택한다. 평가할 후속 구간이 남은 지점을 시간에 따라 표집하며, 반사실 후속 궤적에서는 새 분기를 만들지 않는다.
3. 원래 선택, 현재 정책의 독립 표본2개, 실행 스키마에서 생성한 대안을 합쳐 **서로 다른 후보4~6개**를 만든다. 기본 실험은4개다. 중복 정책 표본도 가치 추정에서 원래 표집 횟수를 유지한다. 강제 대안은 도구/행동 종류의 다양성을 먼저 확보하며, 공개 요청에 있는 객체 위치와 문서화된 입력 범위를 사용한다. 정답 경로나 숨은 게임 상태로 후보를 만들지 않는다.
4. 같은 게임 시드로 초기화하고 실제 응답·입력 prefix를 재생한다. 화면의 decoded pixel, 게임 시계, 누른 키/버튼, 입력 프로그램, 공개 정보, 비공개 판독값과 에이전트 요청을 대조한다. 하나라도 다르면 그 노드 전체를 거부한다. 관측 저장 도구인 `scene_snapshot`을 환경 복원 도구로 취급하지 않는다.
5. 결정 하나만 교체하고 이후에는 같은 고정 정책으로 main/sub-agent·도구 결과·반환 후 행동을 새로 생성한다. 후보마다 같은 후속 시드2개와 같은 남은 게임 프레임 예산을 사용한다.
6. 원래 행동의 평균 후속 성과에서 **정책이 직접 표집한 대안들**의 평균 성과를 뺀다. 강제 대안은 이 가치 baseline에 포함하지 않는다. 원래 실제 결정의 token에만 이 advantage를 적용해 PPO한다. 보조 root 표본과 반사실 후속 실행의 token은 PPO actor 표본이 아니다.
7. 원래 행동보다 native 성과가 모든 대응 반복에서 좋아진 강제 대안은 `correction-sft.json`에 따로 저장한다. 실제 요청을 같은 context packer로 인코딩해 정답 JSON과 EOS에 CE를 적용한다. 가짜 behavior log-probability는 만들지 않는다.
8. **PPO 후 교정 SFT** 순서로 업데이트한다. SFT 뒤에는 기존 행동 확률을 재사용하지 않고 다음 cycle에서 새 정책으로 다시 수집한다.

`branch_credit.py`는 후보·기여도 계산, `branch_rollout.py`는 실제 궤적과 prefix 복원, `branch_experiment.py`는 수집·학습·저장·실시간 비교를 담당한다. `pipeline_policy.stream_update`도 강제/보조 표본이 PPO에 들어오면 거부한다.

## 짧은 실험의 범위

- 초기 모델: 실제 SFT 정책944, Qwen3-VL-4B-Thinking/NF4/BF16.
- 환경: RTX Pro6000, Internet OFF. 기존 입력 Dataset과 모델을 재사용한다.
- 학습: Memory·Target·Maze, 학습 시드1961001, 1cycle. 코드·설정은 여러 cycle과 게임을 지원하지만 첫 비교는 이 범위로 한정한다.
- 학습용 환경: 고정 시간, 입력 간격10프레임. factual episode12게임초, 분기 후속12step=6게임초. 모델 추론 중 게임은 멈추며, 재생 가능하도록 학습 기록의 추론 경과 시간은0으로 통일한다.
- 비교군: 고정944 / 전체 궤적 그룹 상대 advantage PPO / 분기 advantage PPO+교정 SFT. 그룹 PPO도 같은 고정 시간 학습 환경을 사용한다. 이는 기존 그룹 PPO 원리의 대조군이며, 과거 전체15게임·국소 delta 설정을 그대로 재현한 실험은 아니다.
- 실제 평가: Memory·Target·Maze·2048 × 새 시드1965001/1965002 × 세 조건=24판. 각60초, 독립·순차·실시간 실행이며 모델 추론 중에도 게임이 진행된다.
- 두 학습군의 수집·학습 계산량은 일치시키지 않는다. 수집 시간, 학습 표본/step 수와 실제 게임 성능을 함께 보고한다. 2시드 파일럿 결과를 통계적 개선 확정이나 공식 Kaggle 점수로 표현하지 않는다.

현재 구현은 **유한 시간창의 Monte Carlo 기여도 근사**다. 원래 VinePPO의 수학 추론 실험이나 LOLS의 이론적 보장을 게임에 그대로 적용했다고 주장하지 않는다. 긴 지연 보상, 여러 행동이 함께 바뀌어야 하는 실패, 모든 후보가0점인 경우에는 추가 시연이나 더 긴 시간창이 필요할 수 있다. 도구 호출·실험 완료 플래그에는 보상을 주지 않으며 native 차이가 없으면 비용 차이만으로 학습하지 않는다.

## 실행과 결과

준비: `python -m scripts.prepare_branch_experiment --out .tools/branch-pilot-<새 버전>`.

재생성은 저장소의 노트북 템플릿과 `config/branch_kaggle.json`을 사용한다. 과거 `.tools` 실험 폴더 없이도 준비할 수 있으며, 모델·게임·wheel은 노트북의 고정된 Kaggle Input에서 읽는다.

노트북: [GGA LOLS Vine Branch Pilot](https://www.kaggle.com/code/dannyahn/gga-lols-vine-branch-pilot). 실행 상태는 실제 Kaggle 상태와 `status.json`으로 확인한다. 제출만으로 GPU 학습·성능 개선이 완료됐다고 보지 않는다.

출력 `/kaggle/working/gga-branch-pilot-results`:

- `*-evaluation.json`, 게임별 `transitions.jsonl`: 실제 플레이·시작·점수·fallback·지연.
- `branch-vs-group/`, `branch-vs-frozen/`: 같은 평가 시드의 실제 점수 비교.
- 각 cycle/game의 `factual.json`, `behavior-samples.pt`, `nodes.jsonl`: 원본 궤적과 후보별 검증·후속 성과·기여도.
- `ppo-experience.json`과 `correction-sft.json`: 분리된 actor 표본과 강제 대안 교정 정답.
- `checkpoints/`: PPO 후·SFT 후 adapter, optimizer, RNG, 설정과 파일 해시. 이전 실험과 원본944는 변경하지 않는다. 현재 파일럿 runner는 중단된 수집 위치의 자동 재개를 구현하지 않았으며 저장된 adapter를 다음 실험의 초기 가중치로 사용할 수 있다.

로컬 검증은 단위/optimizer 검사와 실제 Chromium의 scripted replay 검사다. scripted backend의 native 점수는 Qwen 성능으로 집계하지 않는다. Kaggle의 학습 후 실시간 결과가 나오기 전에는 개선 여부가 미확정이다.

참고: [LOLS](https://proceedings.mlr.press/v37/changb15.html), [VinePPO 논문](https://arxiv.org/abs/2410.01679), [VinePPO 코드](https://github.com/McGill-NLP/VinePPO), [Sampled MuZero](https://proceedings.mlr.press/v139/hubert21a.html).
