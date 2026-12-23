# Qwen 모델 호출 그래프

GPTSwarm의 **연산 노드 + 데이터 의존 간선** 표현과 MaAS의 **입력별·비용 기반 호출 선택**에서 아이디어를 가져온 구현이다. 노드는 게임 행동이 아니라 모델 호출이다. 하나의 Qwen3.5-4B 백엔드를 공유한다.

논문 전체 재현은 아니다. 현재는 유한한 그래프 후보 집합을 선택하는 작은 softmax controller이며, MaAS의 다층 supernet 전체 탐색이나 GPTSwarm의 간선 탐색은 구현하지 않았다. Qwen 가중치 미세조정도 별도다.

## 구성

- `submission/call_graph.py`: 직렬화 가능한 DAG, 위상 정렬, 의존성 검사, 입력 조건부 router, REINFORCE, 체크포인트.
- `submission/graph_interface.py`: 공통 LLMBackend로 노드 호출, 노드별 thinking/토큰 설정, 최종 공식 행동 검증, trace, 명시적 보상 피드백.
- `submission/graph_agent.py`: 공식 하네스 entrypoint. 기존 `submission/agent.py`는 단일 호출 기준 모델이다.
- `config/model_graph.json`: 그래프 후보와 예산. 노드·간선을 편집해 분기 후 병합하는 DAG도 추가 가능하다.

기본 경로:

| 경로 | 호출 순서 | thinking | 최대 출력 토큰 |
| --- | --- | --- | --- |
| direct | action | false | 256 |
| planned | plan → action | plan만 true | 512 + 256 |
| reviewed | plan → review → action | plan만 true | 512 + 256 + 256 |

독립 노드도 현재는 순차 실행한다. 조건부 분기는 router가 선택한 DAG로 표현하고, 매 observation에서 다시 선택한다. 노드 의존성에 순환은 허용하지 않으며, 게임 상호작용의 반복은 바깥 step loop가 담당한다. 그래프 하나는 마지막에 행동 하나만 반환한다.

## 상황별 선택과 학습 범위

Router 입력은 새 게임 여부, 이전 행동 실패, 이전 모델이 보고한 uncertainty, 실제 이전 지연, 남은 시간, 유지 입력 프로그램, 동일 화면 여부, 설명·조작법·기억의 해시 특징이다. **현재 화면의 학습된 시각 embedding을 받는 controller는 아직 아니다.** 현재 화면은 선택된 각 모델 호출에 들어간다. 초기 가중치는 명시적인 시작 priors이며 게임에서 학습된 성능을 주장하지 않는다.

현재 학습기는 step별 보상에 대한 contextual-bandit REINFORCE이며, 장기 return이나 전체 에피소드 credit assignment는 아직 구현하지 않았다. 평가는 argmax로 선택한다. 학습은 exploration으로 경로를 표본 추출하고 실제 환경 피드백으로 REINFORCE를 적용한다. 모델의 자기평가를 실제 보상으로 사용하지 않는다.

`utility = measured_reward - call_penalty * calls - token_penalty * completion_tokens - latency_penalty * wall_seconds`

보상 스케일에 맞춰 비용 계수를 조정해야 한다. output usage가 없는 서버는 요청한 최대 출력 토큰을 보수적으로 비용으로 센다. thinking 토큰도 출력 예산에 포함된다. 입력·이미지 토큰의 명시적 비용은 포함하지 않고 실제 지연에 반영된다.

## 실행

이미 준비된 OpenAI Chat Completions 호환 비전 모델 서버가 필요하다. 이 변경은 모델 다운로드·GPU 서버 시작을 수행하지 않는다. 서버는 요청의 `chat_template_kwargs.enable_thinking`을 지원해야 한다. reasoning_content로 분리된 추론과 닫힌 선행 think 태그를 지원하며, 추론 원문은 하위 노드나 실행 trace로 전달하지 않는다.

서버 저장소 루트에서:

```bash
export GGA_LLM_MODEL=Qwen/Qwen3.5-4B
export GGA_LLM_BASE_URL=http://127.0.0.1:8000/v1
export GGA_GRAPH_CONFIG="$PWD/config/model_graph.json"
PYTHONPATH=generalist-gaming-agent python -m submission.graph_interface --config config/model_graph.json
cd generalist-gaming-agent
python -m gga.runner --game off_line --agent ../submission/graph_agent.py --minutes 1
```

제출에는 graph_agent.py, graph_interface.py, call_graph.py, llm_interface.py를 함께 둔다. `GGA_GRAPH_CONFIG` 없이도 내장 기본 그래프를 쓸 수 있다. 최종 행동은 기존 공식 validate를 통과해야 한다.

노드별 max_tokens가 GGA_LLM_MAX_TOKENS보다 우선한다. GGA_LLM_TIMEOUT_S는 각 호출의 socket timeout으로 계속 적용된다. 기본 예산은 3호출 / 출력 1,024토큰 / step 8초다. 전체 DAG의 최대 요청 토큰이 예산에 맞는 경로만 선택한다. 노드 사이와 응답 후에 deadline을 확인하며 HTTP 백엔드에는 남은 시간 이하의 socket timeout을 준다. **강제 중단을 보장하는 hard real-time deadline은 아니다.** 사용자 백엔드가 timeout을 지원하지 않거나 소켓을 조금씩 계속 보내면 실행이 길어질 수 있다. 늦게 온 결과는 행동으로 채택하지 않는다.

## 로컬 게임 기록 및 router 학습

평가/기록만 할 때:

```bash
python -m training collect --games train --agent graph --episodes 2 --seconds 30
```

Router를 실제 보상으로 학습하고 저장/재개할 때:

```bash
python -m training collect --games train --agent graph --episodes 10 \
  --learn-graph-router runs/graph/router.json --graph-reward-scale 0.01
```

scale은 예시다. 게임의 raw reward 단위에 맞춰 정한다. 학습은 등록된 train 게임에서만 허용한다. validation/test/sample에서는 학습을 거부한다. 결측 보상과 하네스가 거절한 행동은 학습하지 않는다. 게임 판독기의 특권 정보는 router 관측이나 모델 prompt에 넣지 않으며, reward만 학습기 피드백으로 사용한다.

체크포인트는 업데이트마다 원자적으로 저장하고, 이미 있으면 이어받는다. 평가에서 `GGA_GRAPH_ROUTER_PATH=runs/graph/router.json`으로 읽을 수 있다. 그래프·예산·비용 계수·특징 버전이 다른 체크포인트는 거부한다. 호출 trace와 보상 피드백은 trajectory의 action.meta에 저장된다. 소스 데이터 수집 toolkit과는 별개의 게임 플레이 기록이다.

직접 Python loop에서는 `agent.step(obs, tools)` → 실제 환경 실행 → `agent.feedback(action.meta["graph"]["decision_id"], measured_reward)` 순서로 사용한다. 이때 GraphConfig(explore=True)가 필요하고, 피드백은 다음 step 전에 한 번만 허용한다. 보상이 없는 자료로 가짜 보상이나 router 학습 목표를 생성하지 않는다.

## 검증과 한계

새 테스트는 조건별 경로 선택, fork/merge 데이터 흐름, 순환/잘못된 참조 거절, 토큰·호출 예산, deadline, HTTP 요청, 공식 행동 검증, 탐색 보상 학습, 저장/복원, split·결측 보상 차단을 확인한다. 테스트 서버·모의 환경에서 검증하며, 실제 Qwen 게임 성능과 실제 GPU 지연은 아직 측정하지 않았다. 고정 step 학습 환경의 성적은 실시간 대회 성적과 구분한다.

- [GPTSwarm 논문](https://proceedings.mlr.press/v235/zhuge24a.html)
- [MaAS 논문](https://arxiv.org/abs/2502.04180)
- [Qwen thinking 설정](https://huggingface.co/Qwen/Qwen3.5-4B#instruct-or-non-thinking-mode)
