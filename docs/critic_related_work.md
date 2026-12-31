# 게임 agent의 critic·기회비용·호출별 보상 귀속 선행연구

정책1194 이후 PPO 설계를 위한 원문 조사다. 논문 원문과 버전을 고정한 공개 구현을 읽었으며, 새 critic 구현이나 PPO 학습을 시작한 결과가 아니다. 문헌 전체를 망라한 체계적 문헌고찰은 아니다.

조사 결론은 **공유 LLM 표현 위의 value head에는 선행 구현이 있지만, 작은 critic이 이 프로젝트의 긴 도구·위임 경로를 정확히 평가한다는 보장은 없다**는 것이다. 선형 head와 작은 MLP를 critic-free 기준선 및 실제 분기 결과와 비교해야 한다.

## 직접 관련된 근거

| 연구/구현 | 실제로 확인한 내용 | 우리 적용 범위와 한계 |
|---|---|---|
| [TRL v0.11.4 ValueHead](https://github.com/huggingface/trl/blob/v0.11.4/trl/models/modeling_value_head.py) | `AutoModelForCausalLMWithValueHead`는 마지막 hidden state를 value head로 보내 token마다 scalar를 만든다. head의 기본 구조는 dropout과 `Linear(hidden_size, 1)`이다. | Qwen 표현에 작은 head를 붙이는 구조의 직접적인 구현 근거다. 우리가 제안한 역할/시간 입력·512→128 MLP·feature detach·호출 경계 pooling의 우월성을 검증한 근거는 아니다. |
| [RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning](https://arxiv.org/abs/2504.20073), 2025 | Bandit·Sokoban·Frozen Lake·WebShop에서 멀티턴 학습을 연구한다. PPO critic이 일부 환경에서 안정성을 돕지만 Frozen Lake에서는 GRPO가 더 안정적인 결과도 보고한다. 반복적 문구와 탐색 붕괴인 Echo Trap, 보상 분산·entropy 감소와 gradient spike를 분석한다. | 수학 단일 응답보다 우리의 상호작용 문제에 가깝다. critic 채택을 지지하는 사례와 반례를 함께 제공한다. 실시간 시각 게임·sub-agent 복귀·기회비용 critic을 그대로 검증한 연구는 아니다. |
| [VinePPO: Refining Credit Assignment in RL Training of LLMs](https://arxiv.org/abs/2410.01679), 2024 최초 공개/확인 원문v2는2025 | MATH·GSM8K에서 learned value network의 중간 가치 및 후보 순위 추정 실패를 분석한다. 상태/prefix에서 추가 continuation을 샘플링하는 Monte Carlo 추정으로 credit assignment를 바꾼다. 연구 조건에서 PPO보다 높은 성능과 최대3배 wall-clock 효율을 보고한다. | critic의 MSE뿐 아니라 **후보 간 우열**을 검증해야 한다는 직접적인 경고다. 언어 prefix를 재개하기 쉬운 실험의 결과이며, 실시간 게임 재생 비용·시간 차이까지 고려하면 같은 속도 이득을 보장하지 않는다. 제한된 suffix의 추정치를 전체 게임 가치에 대해 무편향이라고 부르면 안 된다. |
| [The Option-Critic Architecture](https://arxiv.org/abs/1609.05140), 2016 최초 공개/AAAI2017 | temporally extended option의 내부 정책·종료 조건·상위 선택을 함께 학습한다. 옵션이 있는 MDP를 SMDP로 다루고, option 지속 가치와 종료 후 다른 option 선택 가치를 구분한다. | sub-agent 호출·skill 실행·복귀를 여러 primitive step에 걸친 행동으로 보는 이론적 기반이다. child `return`을 전체 게임 terminal로 취급하면 안 된다는 설계와 연결된다. LLM 호출 스택·부분 관측·실제 초 단위 지연으로의 확장은 우리의 설계/검증 영역이다. |
| [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](https://arxiv.org/abs/2508.03680), 2025, 확인v1 | 각 LLM 호출의 입력 context와 출력 전체를 transition/action으로 다루고 실행과 학습을 분리한다. single-LLM multi-agent와 dynamic workflow를 지원한다. 실험은 text-to-SQL·RAG·수학 tool use다. | 구조화된 goal/memory/context를 매번 재구성하는 현재 하네스와 잘 맞는다. **확인한 구현 설명은 각 호출에 최종 return을 동일 배분**하며 고층 value function은 후속 연구 방향이다. 세밀한 역할별 critic의 효과가 이미 입증됐다는 근거로 인용하면 안 된다. |
| [Selecting Computations: Theory and Applications](https://arxiv.org/abs/1207.5879), 2012 | 실제 행동 전에 어떤 계산을 더 할지, 언제 계산을 중단할지를 메타 수준 의사결정으로 다룬다. 정보 획득으로 기대되는 결정 품질 향상과 계산 비용을 비교하며 Go 탐색 실험을 제공한다. deadline/budget은 time 또는 누적 비용을 상태에 추가하는 방향을 설명한다. | 추가 조회·coach 호출과 즉시 행동 사이의 기회비용에 가장 가까운 개념적 근거다. 계산 중에도 표적이 움직이는 우리 환경의 정확한 기회비용 모델을 제공하는 것은 아니다. |
| [Multi-task Deep Reinforcement Learning with PopArt](https://arxiv.org/abs/1809.04474), 2018 | 보상 규모·밀도가 다른 여러 과제의 value 학습을 다룬다. normalization 통계가 바뀔 때 출력층을 보정해 원래 단위의 가치 예측을 보존한다. Atari57종·DeepMind Lab30종에서 검증했다. 과제 index는 value에만 사용하고 정책은 task-agnostic하게 유지한다. | Target의 수천 점과 Memory의 몇 점을 함께 학습할 때 큰 점수 게임이 critic/gradient를 지배하는 문제와 직접 관련된다. 단순히 배치별 reward를 표준화하는 것과는 다른 방법이다. 초기에는 고정 게임별 scale을 기준선으로 삼고 PopArt를 비교할 수 있다. |
| [Counterfactual Multi-Agent Policy Gradients—COMA](https://arxiv.org/abs/1705.08926), 2017 최초 공개/AAAI2018 | centralized Q critic을 사용한다. 다른 agent의 행동을 고정하고 한 agent의 행동을 정책 분포에 따라 주변화하는 counterfactual baseline을 만든다. StarCraft micromanagement에서 검증했다. | 기여도 추정의 참고가 된다. 그러나 우리 agent는 같은 LLM을 순차 호출하고, 도구 결과가 이후 context와 정책을 바꾼다. 여러 동시 agent의 공동 행동을 전제한 COMA 수식을 그대로 붙이면 동일한 알고리즘이 아니다. |

## PPO·critic 학습의 기본 문헌

- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438), 2015 최초 공개/ICLR2016: value function과 TD 기반 advantage의 편향·분산 절충을 다룬다. 원 실험은 로봇 locomotion이며 역할별 LLM critic이나 실시간 도구 호출을 검증한 것은 아니다.
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017: 환경 상호작용 수집과 clipped surrogate minibatch 갱신의 기본이다. 수집 시점의 실제 행동 확률을 보존하는 것이 전제다.
- [The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization](https://arxiv.org/abs/2403.17031), 2024: PPO 재현에 영향을 주는 구현 세부사항을 분석한다. value network를 reward model로 초기화하는 경로와 advantage/reward normalization 등을 기술한다. 이는 우리에게 별도 reward model이나 거대한 critic이 필수라는 의미는 아니다. 게임에서 검증된 실제 return을 이용한 value warm-up을 별도로 검증해야 한다.
- [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536), 2025: 실제 code interpreter 실행을 포함한 outcome 기반 RL로 도구를 언제/어떻게 호출할지 학습한다. 수학 과제의 tool use 근거이며 게임의 실제 지연·위임 기회비용을 측정한 실험은 아니다.
- [Fine-Tuning Language Models from Human Preferences](https://arxiv.org/abs/1909.08593), 2019도 확인했다. 이 논문의 reward model/policy 공유 실패 논의를 value critic/policy 공유 실패로 바꿔 인용하지 않는다. **reward model과 expected-return value critic은 다르다.**

## 이전 제안을 구체적으로 수정할 점

### value head 구조는 세 가지를 비교한다

1. 기준선: 현재의 critic-free 그룹 비교/검증된 Monte Carlo 분기 추정.
2. 공유 Qwen의 행동 생성 전 표현 위에 선형 value head. 단순하고 선행 구현에 가장 가깝다.
3. 같은 표현에 역할·남은 시간·실행 상태를 추가한 작은 MLP. 이는 이 프로젝트의 실험 가설이다.

critic feature에 actor의 gradient를 허용할지, detach할지도 실험 변수다. 처음 제안한2560→512→128→1과 역할 embedding 자체를 논문에서 검증된 최적 구조라고 볼 수 없다. 작은 head로 충분하지 않으면 별도 critic LoRA를 비교할 수 있지만 그 경우 critic forward 비용이 생겨 기존 prefill을 그대로 재사용하는 장점과 교환해야 한다.

### V(s)만으로 임의의 후보 도구 가치를 알 수는 없다

`V(s)`는 현재 상태에서 현재 정책으로 플레이했을 때의 기대 수익 한 개다. 같은 상태에서 모든 후보를 서로 다르게 평가하려면 실제 분기 실행 후의 `r + discount × V(s')`를 비교하거나, 행동을 입력받는 별도 `Q(s,a)` 추정이 필요하다. 역할과 시간을 입력으로 넣는 것만으로 정확한 counterfactual 기회비용이 자동으로 얻어지지는 않는다.

부모 call의 지속시간과 자식 return 이후의 caller 상태를 연결하고, child return을 전체 게임 terminal로 만들지 않는다. 환경 보상/실제 시간은 하나의 장부에 기록하되 각 정책 결정의 return 추정에는 필요한 미래 결과를 연결한다. 부모와 자식 모두 같은 팀 결과에서 학습할 수 있다는 것과, 환경 보상을 호출 수만큼 중복 지급한다는 것은 구분해야 한다.

### 시간 할인과 기회비용은 구분한다

옵션/SMDP는 가변 지속시간을 다루는 기반을 제공한다. 하지만 `gamma^elapsed_seconds` 자체가 실제 기회비용의 정답은 아니다. 할인은 미래 성과에 대한 선호를 바꾸는 설계 선택이다. 목표가 고정 시간 내 총점이라면 **남은 시간을 상태에 포함하고 원래 목표의 return을 기준선으로 유지**하는 실험부터 할 수 있다. 추가 시간 할인/벌점은 실제 지연 때문에 이미 줄어든 점수와 중복 감점하지 않는지 비교해야 한다.

분기 비교는 같은 재생 시작 상태·동일한 clock 조건·동일 정책 버전에서 수행하고, 도구 반환 이후 실제 행동/게임 진행까지 포함해야 한다. 메뉴·애니메이션·메모리 탐색처럼 즉시 입력이 항상 이득은 아닌 상태를 함께 평가한다. 실행하지 않은 대안의 가치는 불확실한 추정이며, 비용만 줄여 모두 skip하는 정책을 성공으로 집계하지 않는다.

### critic의 검증은 loss 외에도 한다

- 새 훈련 시드에서 현재 정책이 만든 return으로 학습한다. 기존 고정 평가 시드를 학습/분기 수집에 재사용하지 않는다.
- critic을 쓰지 않은 MC 표본을 따로 확보해 calibration·explained variance·후보 Q 순위·유리한 행동을 놓치는 빈도를 평가한다.
- 평균 value loss와 함께 게임별 오차·역할별 오차·남은 시간별 오차를 확인한다. 손쉬운 게임의 예측이 전체 평균을 가리지 않도록 한다.
- RAGEN이 지적한 return 분산·행동 다양성/entropy·gradient norm과 우리 skip/조회 반복률을 관찰한다.
- PPO + 선형 critic, PPO + 작은 MLP critic, 기존 critic-free 방식의 실제 게임 성능과 GPU 시간을 같은 조건에서 비교한다.

현재 문헌으로 정당화되는 선택은 **critic을 확정한 장기 학습보다, 호출 단위 critic과 MC 기준선을 먼저 짧게 A/B한 뒤 유용성이 확인된 경로를 장기로 이어가는 것**이다. role-conditioned MLP·선택적 Vine 보정·실시간 기회비용을 결합한 전체 설계는 이 프로젝트에서 검증해야 한다.

## 재현 자료

원문 HTML·텍스트, TRL 고정 버전 코드, 조회 URL은 `.tools/critic-related-work/`에 보존한다. `sources.json`, `full-sources.json`, `extra-sources.json`이 각각 원문 주소와 확인 버전을 기록한다. 이 조사에서는 모델/하네스 코드를 수정하거나 새 GPU 학습을 실행하지 않았다.
