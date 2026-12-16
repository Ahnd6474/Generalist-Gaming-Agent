# 메인·서브 agent 공동 강화학습

고정된 네 가지 경로 대신 메인 Qwen이 내부 JSON 연산으로 서브 agent를 호출하고 결과를 받아 이어서 결정한다. 모든 역할은 동일한 Qwen3.5-4B와 언어부 LoRA 하나를 공유한다. 게임에는 검증된 GGA 행동 하나만 전달한다.

## 실행 계약

- 메인: 직접 행동하거나 coach/critic/perceive/skill을 호출한다.
- coach/critic/perceive: 조사·조언 후 결과 객체를 반환한다. 게임 입력 권한은 없다.
- skill: 여러 외부 게임 스텝에 걸쳐 제어권을 유지할 수 있다. 명시적 return으로 메인에 복귀한다.
- 서브 agent의 중첩 호출도 가능하다. 같은 역할의 재귀, 깊이, 호출 수, 출력 토큰, 시간, skill 행동 수를 제한한다.
- 내부 op는 게임 도구가 아니다. 시간 초과·잘못된 JSON·권한 위반은 안전한 skip과 명시적인 host-generated 반환으로 기록한다.
- 도구 응답과 화면은 데이터로 취급한다. 입력에서 공개 게임 ID/제목/장르는 제거하고 설명·조작법·화면·실제 실행 상태만 제공한다.

요청 예:

    {"op":"call","agent":"coach","task":"화면과 조작법으로 다음 행동을 제안","context":{}}
    {"op":"return","result":{"summary":"관측에 근거한 제안"}}
    {"op":"act","tool":"press_key","params":{"key":"ArrowRight"}}

런타임은 submission/delegation.py, 기본 제출 진입점은 submission/agent.py이며 submission/graph_agent.py도 같은 실행기를 사용한다. 새 역할 프롬프트 모듈 delegation_prompts.py를 포함해 submission 폴더의 .py 파일을 함께 배포한다. 기존 단일 actor는 submission/flat_agent.py 또는 --agent llm으로 명시한다.
training.cli의 --agent graph와 --agent subagents도 새 실행기를 사용한다.
기존 경로/밴딧은 --agent graph-legacy로만 사용한다. --learn-graph-router는 이 기존 모드 전용이다.

## 정확한 학습 방법

첫 구현은 **on-policy REINFORCE + 역할별 이전 rollout의 EMA 기준값**이다. PPO나 학습된 critic/value head를 구현했다는 뜻이 아니다.

1. 공식 게임의 실시간 Game 드라이버를 실행한다. Qwen 추론 중에도 게임 시간이 흐른다.
2. 메인의 call/act와 서브 agent의 call/return/act를 Qwen에서 실제 확률 샘플링한다.
3. 호출마다 입력, 생성 토큰, 행동 정책의 토큰 log probability, 역할·프레임·정책 버전을 보존한다.
4. 독립 점수 판독기는 모델 입력 밖에서 점수를 읽는다. 공식 normalize 규칙의 에피소드 최고 점수 차이를 보상으로 사용한다. 관측 사이의 최고값을 놓치지 않도록 판독기의 animation-frame best_value를 우선 사용한다. 리셋 후 같은 점수 재달성으로 보상을 반복 수확할 수 없다.
5. 호출·토큰·실측 추론 시간·잘못된 행동에 작은 비용을 부과한다. 올바른 JSON 자체에 양의 보상을 주지 않는다.
6. 실제 경과 초에 따른 discounted return을 계산한다. 판독 누락은 학습 구간을 끊으며 0점으로 만들어 채우지 않는다.
7. 해당 결정에 참여한 모든 실제 호출에 return을 배분한다. 이전 역할 기준값을 뺀 advantage로 각 호출의 생성 토큰 log probability 합을 학습한다. 프롬프트와 화면 토큰에는 출력 정답 loss를 주지 않는다.
8. 에피소드가 끝난 뒤 공유 LoRA만 한 번 업데이트한다. 게임이 도는 중에는 가중치를 바꾸지 않는다. 오래된 정책 버전의 rollout은 거부한다.

샘플링은 temperature 적용, top_k=0, top_p=1, repetition_penalty=1이며 thinking은 끈다.
캐시를 사용한 샘플링 확률과 전체 문맥 재계산 확률을 비교하고 큰 불일치나 비유한 gradient는 업데이트 전에 중단한다.
새 LoRA의 초기 B는 0이고, 비전부·기본 모델 가중치는 고정한다. 별도 라우터 모델은 없다.
학습률 기본 1e-6, rank 8, gradient norm 상한 1, 배치 크기 1이다. 손실은 전체 rollout의 응답 토큰 수로 나눈다.

공동 학습 증거는 learning.jsonl의 역할별 실제 호출 수, per_call_gradient_norms, 가중치 변경 전후 SHA256, 정책 버전이다.
호출 개수나 가짜 라우터 업데이트 수만으로 공동 학습을 판정하지 않는다.

## 공식 공개 게임 분리

config/joint_official_rl.json:
- 학습: off_line / asteroid_capitalist / blarglike, seed 4101~4103.
- 개발 평가: cavebots, seed 5101~5102.
- 30 에피소드, 각 120초; 실제 소요 시간에는 브라우저 준비와 업데이트 시간이 추가된다.

사용자의 공식 게임 학습 요청에 따른 **이 실험만의 split**이다. registry와 예전 평가 결과의 sample 의미를 변경하지 않는다.
네 게임 모두 공개 자료다. 이 개발 holdout은 숨은 Kaggle 테스트나 미지 게임 일반화의 증명이 아니다.
기존 외부 자료의 72시간 SFT와 별개로 고정 리비전 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a의 Qwen 기본 모델에서 시작한다.

config/joint_official_smoke.json은 두 번의 짧은 역전파를 위한 진단용이다.
점수의 유효한 기준값을 얻은 뒤 첫 메인 출력에 coach 호출을 요청하는 프롬프트를 넣는다. 시작 화면의 측정 불가 호출을 학습에 포함하지 않는다. 호출 자체를 호스트에서 강제로 생성하거나 가짜 log probability를 사용하지 않는다.
이 진단 결과로 자연스러운 위임 전략을 학습했다고 주장하지 않는다. 본 설정의 diagnostic_delegate_first는 false다.

## 실행

의존성과 Playwright/FLA 환경이 준비된 GPU에서:

    python -m training.joint_online --config config/joint_official_rl.json --out runs/joint-official-v1

체크포인트에는 adapter/, processor/, learner.pt, policy.json이 들어간다.
learner.pt는 optimizer, 정책 버전, 역할 기준값과 Torch RNG를 포함한다.
새 출력 폴더로 재개:

    python -m training.joint_online --config config/joint_official_rl.json --out runs/joint-official-v2 --resume runs/joint-official-v1/latest

각 에피소드의 이미지·요청·실제 생성 토큰·확률·호출 그래프·행동 실행 결과·판독값·credit.json과 체크포인트를 저장한다. 학습 에피소드의 rollout.pt에는 실제 인코딩 입력 텐서와 응답 토큰·행동 확률도 저장한다.
manifest.json에는 모델 리비전·실험 분리·공식 harness 해시·실행 코드 해시·라이브러리 버전이 들어간다. 모델을 직접 --model로 지정하면 해당 override를 표시하고 검증하지 않은 리비전을 고정 버전으로 주장하지 않는다. 평가 전 고정 스텝 환경에서 커널을 준비하며 그 호출은 점수와 학습에서 제외한다. 전후 개발 평가는 동일한 게임 seed와 샘플링 RNG seed를 사용한다.

나루 검증 번들은 scripts/prepare_joint_job.py로 .tools 아래에 준비한다. 외부 수집 데이터나 기존 SFT adapter는 포함하지 않는다.
이 저장소의 기존 vendor/Playwright/FLA 런타임을 재사용하며 Torch/CUDA를 다시 설치하지 않는다.
제출할 때 반드시 실제 결과 수신 세션을 명시한다:

    naru submit --json --to-session 7e5eb360 --dir .tools/joint-agent-job-v1 --project gga-joint-subagents-v1 --gpu medium --time 90 --out out -- python bootstrap.py

현재 런타임 원본 폴더가 없는 새 환경은 준비된 환경의 의존성/브라우저를 먼저 제공해야 한다. 번들 준비가 이를 새로 다운로드하는 기능은 아니다.

## 검증과 한계

단위/회귀 테스트: tests/test_delegation.py, tests/test_joint_policy.py, tests/test_joint_rollout.py, tests/test_call_graph.py, tests/test_graph_collection.py.
실제 GPU 결과·실패 진단·수정 내역은 [실행 검증 결과](joint_subagent_rl_results.md)에 기록한다.

단일 공유 LoRA라서 역할 사이 간섭이 가능하다. 현재 기준값은 역할별 스칼라이며 상태별 critic이 아니다.
실제 점수 보상은 희소하고 게임별 자동 증가 점수도 있을 수 있다. 작은 실행 검증의 weight 변경은 성능 향상의 증거가 아니다.
큰 본 학습 전에 여러 seed의 점수, 실측 지연, 유효 행동률, 자연스러운 위임 빈도와 비용을 같이 비교해야 한다.
