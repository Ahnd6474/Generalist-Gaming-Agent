# 외부 게임 행동 변환과 Qwen 학습

`training/native_data.py`는 검증된 native 자료를 Qwen3.5-4B의 ms-swift 대화 JSONL로 변환한다. 수집 원본·audit overlay·평가 split을 보존하고, 실제 읽은 파일은 SHA256을 다시 계산한다. 초기 데이터는 `config/qwen35_native_data.json`의 게임별 예산으로 제한한 균형 샘플이다. 약 490GB 전부를 이미지 파일로 복제하거나 모든 프레임을 학습에 넣는 설정은 아니다.

Atari·BabyAI·Procgen은 게임당 최대 1,024건, 최대 2개 shard를 선택한다. Small Worlds는 단계/split별 4,096건, CoinRun 역동역학은 총 8,192건의 별도 상한을 둔다. JAT는 episode별 최대 16개 step을 뽑고, Procgen은 선택한 shard의 앞부분을 사용한다. 전체 프레임에서 균등 추출한 표본은 아니며 예산은 설정으로 늘릴 수 있다.

## 행동 공간과 관측

| 소스 | 관측 | 행동 및 용도 |
|---|---|---|
| JAT Atari | RGBA 채널을 과거 4장의 흑백 관측으로 각각 복원 | 게임별 native 정수 ID, expert 정책 SFT |
| JAT BabyAI | 원본 방향 + 7×7×3 기호 관측 + 목표 문장 | MiniGrid 7개 native 행동, text 입력 SFT |
| Procgen expert | RGB 화면 | 15개 native 행동과 공식 key-combo 표, 정책 SFT |
| Small Worlds v2 | 현재/다음 RGB, 원본 goal ID | native 6개 행동. 순수 scripted만 정책 SFT, 나머지는 역동역학 |
| CoinRun | 동일 chunk 안의 현재/다음 RGB | native 15개 행동, 무작위 정책이므로 역동역학 전용 |

공통 정답은 `{"tool":"native_step","params":{"domain":"procgen/ninja","action":8}}` 형태다. `training/native_actions.py`에서 원래 ID로 무손실 복원하고 scalar Gym/Gymnasium 환경의 `env.step()`으로 실행한다. Gym3 배치 처리는 호출자가 한다. 잘못된 게임 domain, bool/실수 ID, 실행 환경의 행동 수를 넘는 ID는 거절한다.

Atari ID는 게임별 minimal action space에 속할 수 있다. ALE의 전역 18행동 이름이나 임의의 방향키로 번역하지 않는다. Small Worlds의 native 연속 벡터는 provenance에 유지한다. 이 명령은 GGA 공식 브라우저 tool이 아니므로 Kaggle 제출 경로에 그대로 보내면 안 된다. 마지막 GUI SFT 단계가 공식 GGA 행동 형식을 학습하며, GGA validator는 계속 native 명령을 거절한다.

## 분할·품질 정책

- Atari/BabyAI/Procgen은 게임 또는 BabyAI task 전체를 held out한다. Procgen의 shard 경계에서 episode를 잘못 추정하지 않는다. 새 분할은 내부 일반화 평가이며 공식 Kaggle split이 아니다.
- Small Worlds는 원래 train/val을 그대로 사용하고 test/probe_ledge는 훈련에 넣지 않는다. 원본 transition mask를 재계산해 대조하고 terminal, 255 sentinel, 마지막 프레임, episode 경계의 행동을 제외한다. 원래 episode별 policy metadata를 사용해 random/noisy policy를 정책 SFT에서 제외한다.
- 수집된 CoinRun은 train뿐이다. chunk ID를 episode ID로 간주하지 않고, CoinRun 전용 validation 성능을 주장하지 않는다. 역동역학 validation은 Small Worlds의 원래 val을 사용한다.
- CoinRun은 chunk 간 연결을 만들지 않고, 생성기가 마지막에 reset 관측을 담을 수 있어 각 chunk의 마지막 pair도 보수적으로 제외한다. action[t]는 frame[t]에서 frame[t+1]로 이동하는 action이다.
- validation을 먼저 만들고 정확 이미지·기호 관측·episode가 겹치는 train 예제를 제거한다. 정책/역동역학 두 단계 사이에도 같은 누출 방지를 적용한다. 근접 이미지·의미적 중복까지 보장하는 검사는 아니다.
- 원본 reward는 정책 입력으로 사용하지 않는다. 없는 duration/held-state/thinking/reward는 생성하지 않는다. BabyAI의 기호 관측을 가짜 스크린샷으로 만들지 않는다.
- GameplayCaptions validation, 게임 코드/에셋, 분류 이미지, 텍스트 QA, BrowserGym element-ID 자료, 보드게임 텍스트는 이번 native 행동 데이터와 구분한다. 이들은 기존 catalog의 purpose/원래 split과 새 manifest의 source_inventory에서 확인할 수 있다. 화면·좌표·전문가 행동이 없는 자료에 행동 정답을 붙이지 않는다.

최초 native-v1 생성 중 추가로 발견한 과제 간 기호 관측 중복은 native-v2에서 전역 대조해 제거한다. 이전 bundle은 SUPERSEDED.json으로 사용을 차단한다.

## 실행

```bash
# 원본 collector 환경 또는 requirements-qwen.txt 환경에서
python -m training.native_data convert --data data/qwen_sft/native-v2
python -m training.native_data verify --data data/qwen_sft/native-v2

# 기본값은 검증과 실행 계획 출력뿐이다.
python -m training.qwen_curriculum

# 전용 GPU 학습 환경에서 명시적으로 전체 학습을 시작한다.
python -m training.qwen_curriculum --run
```

순서는 **역동역학 보조 학습 → native expert 정책 SFT → 기존 GGA GUI SFT**다. 각 단계는 이전 LoRA adapter 가중치를 읽고 optimizer는 새로 시작한다. 역동역학을 생략하려면 `--skip-inverse`를 사용한다. 미래 이미지를 쓰는 역동역학 예제를 정책 평가에 섞지 않는다. 공유 Qwen의 계획/비평 node나 호출 그래프 router를 이 자료로 직접 지도학습하지 않으며, router는 기존 실제 보상 기반 학습 경로를 사용한다.

단계별 이어가기는 `training.qwen_sft --resume <checkpoint>`를 사용한다. 커리큘럼 전체 실행은 새 출력 폴더만 허용한다. 기존 학습 상태를 덮어쓰지 않는다. 상세 LoRA 설정은 [qwen_sft.md](qwen_sft.md)를 참고한다.

## 환경과 실제 GPU 점검

학교 서버 전용 `.tools/qwen-env`는 CUDA PyTorch 환경을 상속하며, `requirements-qwen.txt`는 ms-swift 4.6.2 / Transformers 5.24.0 / PEFT 0.22.0 / Datasets 4.8.4 / Hugging Face Hub 1.33.0을 고정한다. collector 환경은 별도로 보존한다. Transformers 5.26의 Hub >=2.4 요구와 Datasets 4.8.4의 Hub <2 요구가 충돌하므로 위 조합과 requirements-qwen.lock.txt 제약을 사용한다. USE_HUB_KERNELS=0과 model_kwargs.use_kernels=false를 기본으로 설정해 추가 CUDA 커널 자동 다운로드를 끈다. 실제 검증은 기본 PyTorch + SDPA 경로로 수행했다.

`scripts/qwen_gpu_smoke.py`는 검증한 작은 배치로 실제 모델 다운로드, 템플릿 처리, loss/backward, LoRA 저장까지 검사한다. 최대 12개 예제만 허용하며 저장된 adapter와 loss/gradient의 유한성 및 시각부 adapter 제외를 확인한다. 전체 학습 또는 게임 성능 평가를 대신하지 않는다. GPU 작업은 `naru-job`으로 제출하고 결과를 별도 보존한다.

원본 변환 결과와 GUI 결과는 절대 이미지 경로를 사용한다. 다른 경로에서 쓰려면 JSONL·manifest를 재생성해야 한다. GPU 작업에 490GB 원본이나 모델 가중치를 함께 보내지 말고, 필요한 변환 데이터와 코드만 준비한다.

근거:

- [JAT 관측 래퍼](https://github.com/huggingface/jat/blob/main/jat/eval/rl/core.py)
- [Procgen 행동 조합](https://github.com/openai/procgen/blob/master/procgen/env.py)
- [CoinRun 생성기와 관측/행동 정렬](https://github.com/p-doom/jasmine/blob/420859bc99eecf6b07a7e9edf65d5d145935f1e1/data/jasmine_data/coinrun/generate_coinrun_dataset.py)
- [Small Worlds 정책·split·format](https://huggingface.co/datasets/maxmill/small-worlds-pixel-platformer)
- [ms-swift adapter 이어 학습](https://swift.readthedocs.io/en/v4.6/Instruction/Command-line-parameters.html)

학교 GPU용 묶음은 `python scripts/prepare_qwen_job.py`로 생성한다. 데이터의 절대 이미지 경로와 manifest를 새 작업 경로로 함께 바꾸고 검증하며, 원본·가중치·자격 증명·가상환경은 제외한다. `.tools/qwen-train-job/job.json`에 크기와 제출 명령을 기록한다. 시간 제한에 도달하면 받은 checkpoint에서 `training.qwen_sft --resume`으로 해당 단계를 이어갈 수 있다.

최종 준비 결과: native 정책 train 86,276 / validation 12,262, 역동역학 train 9,197 / validation 3,483, native 이미지 파일 187,833개. 기존 GUI는 train 29,369 / validation 8,659이다. 최초 전역 중복 검사 외에 BabyAI의 과제 이름만 달랐던 관측·목표 중복 19건을 제거했다. A6000의 실제 7-step 학습과 검증, LoRA 저장/업데이트가 통과했다. 전체 학습과 게임 성능 평가는 실행하지 않았다.

## 본 학습 실행 상태

현재 서버의 `runs/qwen35-curriculum-v1`에서 학습을 시작했다. 할당된 세션 GPU1, 각 단계 1epoch, `.tools/qwen35-active-recipe.json`의 100step 체크포인트/단계 종료 전체 평가 설정이다. 상태는 `data/state/qwen_training.json`, 로그는 `data/state/qwen_training.log`, 단계 및 최신 adapter는 출력 폴더의 `curriculum.json`에 기록한다.

캐시된 모델은 `--model-path .tools/models/Qwen3.5-4B`, 실행 설정은 `--recipe .tools/qwen35-active-recipe.json`으로 지정한다. 로컬 모델은 index 경계와 고정 revision metadata를 검사한다. 기본 모델 경로 옵션 없이 실행하면 기존 HF 모델 ID를 사용한다. 기존 학습이 진행 중일 때 같은 커리큘럼을 다시 실행하지 않는다.

## 두 GPU 사용

현재 학습은 `runs/qwen35-curriculum-2gpu-v1`의 2-GPU DDP다. `NPROC_PER_NODE=2 CUDA_VISIBLE_DEVICES=0,1` 설정이면 SFT 실행기가 torchrun을 사용한다. 1개 controller만 실행하며 curriculum 자체를 rank별로 중복 실행하지 않는다. GPU당 microbatch1/누적8로 전체배치16을 유지한다. 새 출력 경로에 `--resume-first <기존 trainer checkpoint>`를 주면 첫 단계를 복원하고 이후 단계는 기존 커리큘럼 순서로 이어진다. 현재 실제 실행은 기존100step에서 재개했다. 설정은 `.tools/qwen35-active-recipe-2gpu.json`, 상태는 `data/state/qwen_training.json`이다.
