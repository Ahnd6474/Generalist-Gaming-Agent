# Offline / online 학습기

저장된 플레이 기록으로 정책을 초기화하고, 같은 모델을 새 게임 경험으로 이어 학습할 수 있습니다.
두 경로 모두 `training.learner.Learner.update()`와 동일한 replay/행동 표현을 사용합니다.

## 설치

```powershell
uv sync --extra learn --locked
uv run --extra learn python -m playwright install chromium
```

기본 lock은 CPU PyTorch를 설치합니다. CUDA PyTorch를 별도로 사용하는 환경에서는
`--device cuda`를 지정할 수 있습니다. 설치한 빌드에 CUDA가 없으면 명확한 오류로 종료합니다.
`--device auto`의 기본 선택은 CUDA 사용 가능 시 CUDA, 그 외 CPU입니다.
데이터 수집·등록만 사용할 때에는 `learn` extra가 필요하지 않습니다.

## 학습하는 모델

- **인코더:** 이전·현재 화면을 64×64로 letterbox 처리해 6채널 CNN에 입력합니다.
- **관측 문맥:** 게임 설명·조작법의 고정 해시 특징, 현재 키·마우스 상태, 시간·화면 크기를 사용합니다.
- **정책·가치:** 이산 행동에 대한 IQL 방식의 twin Q, expectile V, advantage-weighted 행동 모방을 학습합니다.
- **월드 모델:** 행동과 실제 게임 시간 간격을 조건으로 다음 잠재 상태·화면·보상·종료 여부를 예측합니다.
- **표현 학습:** 현재 화면 복원을 함께 학습해 잠재 상태가 상수로 붕괴하는 것을 억제합니다.

정책 개선은 실제 replay 경험으로 수행합니다. 월드 모델은 보조 학습이며,
상상한 rollout으로 정책을 학습하는 Dreamer 구현은 아직 포함하지 않습니다.
설명 문맥의 해시 특징에는 사전학습 언어 모델이 포함되지 않습니다.
현재는 두 관측의 짧은 기억을 사용하는 작은 기준 모델입니다.

IQL 구성의 근거: [Offline Reinforcement Learning with Implicit Q-Learning](https://arxiv.org/abs/2110.06169).
이 코드는 픽셀 입력·공유 인코더·이산 행동·월드 모델 보조 손실을 결합한 변형입니다.

## Offline 학습

먼저 `training collect`로 완성된 에피소드를 생성합니다. 외부 게임은 `train` split로 등록합니다.

```powershell
uv run --extra learn python -m training collect --games train --agent random --episodes 10 --seconds 30
uv run --extra learn python -m training train-offline --data data/trajectories --updates 1000 --batch-size 32 --output runs/offline
```

공개 게임만으로 연결을 확인하는 예시:

```powershell
uv run --extra learn python -m training collect --games off_line --seconds 10 --output data/sample_episodes
uv run --extra learn python -m training train-offline --data data/sample_episodes --split sample --updates 20 --batch-size 8 --device cpu --output runs/offline_smoke
```

완료된 에피소드만 읽고 이미지 해시·관측 연결을 검증합니다. replay 용량을 넘는
데이터는 reservoir sampling으로 담아 파일 후반에만 편향되지 않게 합니다.
학습/평가 분할을 명시하며 `validation`, `test` split은 학습 대상으로 받지 않습니다.

## Online 학습과 offline → online 연결

```powershell
# 새 정책부터 시작
uv run --extra learn python -m training train-online --games train --steps 10000 --warmup 256 --output runs/online_from_scratch

# Offline 체크포인트와 저장 경험으로 시작
uv run --extra learn python -m training train-online --games train --resume runs/offline/latest.pt --prefill-data data/trajectories --steps 10000 --output runs/online
```

브라우저를 열고 `관측 → 행동 → 다음 관측·보상 → replay → update`를 반복합니다.
실제 학습 모델을 정책 객체가 공유하므로 가중치 변경은 다음 행동 선택에 반영됩니다.
기본 warmup은 256개 경험이며, 준비된 replay 크기가 그 이상이어야 업데이트를 시작합니다.
그 전에는 무작위 행동을 수집합니다. 이후에도 `--epsilon` 확률로 탐색하고,
나머지는 학습한 정책에서 행동을 샘플링합니다. `--prefill-data`로 이미 충분한 경험을
채우면 warmup 수집을 건너뛸 수 있습니다.

`--steps`는 이번 호출에서 추가로 수집할 환경 전이 수입니다.
학습기의 수집 예산이나 환경 시간 제한에 도달하면 `truncated`로 기록합니다.
실제 게임 종료(`terminated`)에서는 bootstrap을 막고, 시간 제한에서는 다음 V 값을 사용합니다.
할인율은 기본 0.2 게임초 기준으로 실제 전이 시간에 맞게 거듭제곱합니다.

현재 환경은 fixed-step입니다. 추론·업데이트 중 게임이 진행되는 실시간 학습과는 구분하며,
대회 실시간 검증에는 공식 하네스를 사용합니다.

## 행동 어휘와 데이터 적용 범위

현재 정책은 유한한 행동 어휘에서 한 동작을 고릅니다. 기본 어휘에는 방향키·WASD·
시작/재시작 키, 이동 조합, 화면 격자의 클릭·포인터 이동·발사가 있습니다.
Offline 신규 학습은 여기에 데이터의 실제 행동을 추가하며 기본 상한은 1,024개입니다.
마우스 좌표는 어휘에서 상대 좌표로 저장하고 실행 화면 크기에 맞춰 픽셀로 복원합니다.

입력 데이터는 복원한 행동과 정확히 비교합니다. 표현할 수 없는 행동을 다른 동작으로
조용히 양자화하지 않으며, `unsupported_actions`와 coverage를 보고합니다.
기본 coverage가 95% 미만이면 학습 시작을 거부합니다. `--max-actions`를 늘리거나
게임에 맞는 `--action-catalog` JSON을 지정할 수 있습니다.
Online에서 체크포인트를 불러오면 기존 어휘를 그대로 유지합니다.

작은 게임용 사용자 어휘 예시:

```json
{
  "version": 1,
  "coordinates": "relative",
  "actions": [
    {"tool": "key_down", "params": {"key": "ArrowRight"}},
    {"tool": "skip", "params": {}}
  ]
}
```

키보드·마우스의 모든 조합을 생성하는 foundation 정책은 이 범위에 포함되지 않습니다.
더 넓은 조작 공간에는 구조화된 행동 디코더 등을 추가해야 합니다.

## 보상과 유효성

원시 보상에는 `--reward-scale`을 곱해 Q/V를 학습합니다. 게임별 보상 단위가 크게
다르면 이 값을 조정하거나 별도 정규화 단계를 추가하세요.
보상 결측은 마스크로 제외하며 텐서의 자리 채움 값 0을 실제 보상으로 학습하지 않습니다.
거부된 행동은 정책 모방·Q·V·행동 조건부 dynamics 목표에서 제외합니다.
보상이 없는 유효 행동도 행동 모방·화면·잠재 dynamics 학습에는 사용할 수 있습니다.
보상 예측 head는 symlog 변환한 보상을 예측하고, Q/V는 스케일된 실제 보상을 사용합니다.
정책 입력에는 판독기의 원시 점수나 내부 월드 상태를 전달하지 않습니다.

## 결과와 재개

```text
runs/offline/ 또는 runs/online/
  latest.pt          # 모델·target·optimizer·설정·어휘·업데이트 수·RNG 상태
  actions.json       # 고정된 행동 어휘
  metrics.jsonl      # 정책/Q/V/dynamics/화면/보상/종료 손실, gradient norm
  run.json           # 실행 설정과 상태
  summary.json       # coverage, 업데이트 수, online 수집량 등
  episodes/          # Online에서 새로 수집한 경험
```

```powershell
uv run --extra learn python -m training train-offline --data data/trajectories --resume runs/offline/latest.pt --updates 1000 --output runs/offline
```

`--updates`는 추가 업데이트 수입니다. 저장 주기는 `--checkpoint-every`, 출력 주기는
`--log-every`로 조정합니다. 정상 종료와 중단 시 최신 체크포인트를 저장합니다.
다른 기존 `latest.pt`를 새 학습으로 덮어쓰는 것은 거부합니다.
체크포인트는 임시 파일 작성 후 교체하며 `torch.load(weights_only=True)`로 읽습니다.

재개 시 모델·target·optimizer·학습 설정과 업데이트 수를 이어갑니다.
`--learning-rate`만 명시적으로 새 값으로 바꿀 수 있으며, 다른 모델 설정과 어휘는
체크포인트를 사용합니다. Replay 자체는 체크포인트에 넣지 않습니다. Offline에서는
지정한 데이터로 다시 구성하고, online에서는 `--prefill-data` 또는 새 경험으로 채웁니다.
따라서 중단 지점과 비트 단위로 동일한 데이터 샘플 순서를 보장하지는 않습니다.

## 저장한 정책 사용과 평가

```powershell
uv run --extra learn python -m training evaluate --checkpoint runs/online/latest.pt --games validation --episodes 2 --output runs/evaluation
```

평가에서는 argmax 행동을 선택하고 가중치를 갱신하지 않습니다.
`evaluation.json`에 게임별 로컬 점수와 에피소드 경로를 저장합니다.
초기 모델·짧은 smoke 학습의 점수를 경쟁력이나 일반화 성능의 증거로 해석하지 않습니다.

다른 코드에서는 `CheckpointAgent(checkpoint=Path("..."))`를 사용합니다.
공식 하네스에 연결할 때는 `GGA_POLICY_CHECKPOINT`를 지정하고
`submission/trained_agent.py`를 `Agent` 진입점으로 사용할 수 있습니다.
해당 실행 환경에는 `training` 패키지·학습 의존성과 공식 하네스가 있어야 합니다.

## 검증

```powershell
uv run --extra learn python -m unittest discover -s tests -v
$env:GGA_RUN_BROWSER_TESTS = "1"
uv run --extra learn python -m unittest discover -s tests -v
```

학습 테스트는 보상 결측·행동 거부 마스크, terminal/시간 제한 bootstrap, 이미지별 행동
학습, checkpoint 재개, offline CLI, 실제 브라우저 online 업데이트와 고정 정책 평가를 검증합니다.
`learn` extra가 없으면 학습 테스트는 생략하고 기존 데이터 수집·LLM 테스트는 실행합니다.
