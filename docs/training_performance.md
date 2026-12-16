# Qwen3.5-4B 학습 병목 실측

> 2026-12-10 업데이트: 이 문서는 이전 full-v1 병목 진단 기록입니다. 현재 balanced_72h 학습은 실행 중이며 최신 구성과 상태는 [데이터 구성 보고서](data_composition.md)와 data/state/qwen_training.json을 확인하세요.


실험 시각: 2026-12-10T00:06:27.907330 (서버 KST).
기존 전량 본 학습은 checkpoint-100을 보존하고 중지했다. 아래는 **짧은 진단 학습**이며 본 학습 재개/전체 변환 완료/게임 능력 향상을 뜻하지 않는다.

## 실측 결론

계측 훅을 제거한 동일 데이터 prefix 비교에서 기존 배치1/누적8은 8업데이트(128예제)에 87.93초,
FLA+정답 위치 출력 선택+배치4/누적2는 59.62초였다.
이 구간의 실측 개선은 1.47배이다. 시작 시 모델/검증 해시 로딩은 Trainer runtime 밖이며,
FLA 컴파일은 앞선 진단에서 예열되었다. 전량 실행의 신규 shape 컴파일/긴 입력 비용은 이 짧은 측정에 모두 포함되지 않는다.

둘 다 A6000 2장, Qwen3.5-4B 기존 checkpoint-100 LoRA, effective batch16, BF16, SDPA, gradient checkpointing,
LR2e-5/warmup100, worker0, seed20261209, 원본 streaming loader를 사용했다. 본 학습 optimizer는 건드리지 않았다.
진단은 같은 parent 가중치로 새 optimizer를 초기화했다. 8스텝은 처리량 진단이며 수렴/플레이 검증이 아니다.

## 원인과 검증

1. **Gated DeltaNet reference 경로**: flash-linear-attention 미설치로 수많은 PyTorch 연산을 실행하고 있었다.
   fla-core/flash-linear-attention0.6.1을 .tools/perf-kernels에 --no-deps로 격리했다.
   C 컴파일러 부재도 확인해 .tools/perf-build의 ziglang0.15.2와 .tools/perf-cc로 Triton을 초기화했다.
   기존 /opt/tools PyTorch/CUDA 및 pinned venv 패키지를 재설치하지 않았다.
   FLA forward/backward parity는 두 GPU 모두 통과: 출력 상대L2 약0.00451, gradient 최대 약0.00521.
   BF16 결과를 bitwise 동일하다고 주장하지 않는다. causal-conv1d는 여전히 reference 경로다.
2. **어휘 출력층 낭비**: ms-swift4.6.2는 batch>1에서 가장 앞선 정답부터 끝까지 공통 suffix의 logits를 계산한다.
   길이가 다른 문맥을 묶으면 -100 위치에도 vocab248320 크기의 행렬이 생긴다.
   batch8의 실제 실패는 13.52GiB 추가 할당 OOM이었다.
   training/qwen_performance.py는 각 행의 supervised 위치 합집합을 공통 logits mask로 사용한다.
   labels/loss_scale의 무시 위치와 causal shift를 보존하고 attention/입력 sequence는 유지한다.
   작은 FP32 검증에서 loss/hidden gradient/head gradient가 동등했다. 실제 BF16 학습은 유한 loss/grad를 확인했다.
   이 기능은 진단 plugin에서만 opt-in이며 본 학습 설정은 아직 바꾸지 않았다.
3. **배치 padding/부하 불균형**: 짧은 원본/긴 DOM·보조 텍스트가 섞인다. batch만4로 늘리면 총 처리량 이득이 없거나 악화되고 예약 메모리가 증가했다.
   batch8 및 batch4+checkpointing 해제는 기존 출력층에서 OOM이었다. 고정 batch를 전량에 바로 적용할 근거는 없다.
4. **데이터/통신**: worker2는 대기만 일부 줄였고 전체 속도를 크게 개선하지 못했다.
   같은 gradient bucket 크기129859584bytes의 단독 NCCL all-reduce 중앙값은 두 rank 최대 8.94ms.
   DDP backward_comm 통계의 수초를 순수 PCIe 전송 지연으로 해석하면 안 된다. 다른 rank의 계산 완료 대기도 포함된다.
   vision 시간은 작은 비중이어서 frozen vision feature cache가 첫 번째 대책은 아니다.

## 비교 결과

timing probe는 get_batch/training_step/forward/vision 경계에서 CUDA synchronize를 하므로 실제 본 학습과 절대값을 혼합하지 않는다.
warm 열은 첫2업데이트 제외 compute wall 평균이며 data wait/시작 및 일부 추가 shape 컴파일을 별도로 고려해야 한다.
최종 *_plain은 이러한 계측 훅이 없고 train runtime으로 비교했다.
worker2는 IterableDataset shard interleaving이 달라 정확히 같은 예제 prefix 비교가 아니다.
모든 성공 케이스는 8업데이트/effective batch16이다.

| 케이스 | 종료코드 | train runtime 초 | 예열 후 compute 초/update | 두 GPU 중 최대 reserved GiB |
|---|---:|---:|---:|---:|
| baseline | 0 | 88.04 | 9.74 | 13.04 |
| batch4 | 0 | 103.81 | 9.58 | 39.04 |
| batch8 | 1 | — | — | 실패 로그 참조 |
| batch4_no_gc | 1 | — | — | 실패 로그 참조 |
| batch4_workers2 | 0 | 109.22 | 10.47 | 46.42 |
| fla_batch4 | 0 | 219.82 | 6.04 | 38.91 |
| sparse_ref4 | 0 | 81.02 | 7.58 | 26.38 |
| sparse_fla4 | 0 | 44.02 | 4.26 | 25.85 |
| sparse_fla8 | 0 | 94.91 | 9.81 | 37.85 |
| baseline_plain | 0 | 87.93 | — | 실패 로그 참조 |
| sparse_fla4_plain | 0 | 59.62 | — | 실패 로그 참조 |

첫 CUPTI 상세 trace는 reference 연산 이벤트 집계가 과도하게 느려 해당 진단만 종료했다.
그 trace로 연산별 CUDA 비중을 주장하지 않으며, 위 결과는 저부하 타이머/내장 DDP 통계/독립 통신 probe에 근거한다.
FLA 첫 import와 shape별 JIT 시간은 정상 반복 속도와 구분했다.

## 전량 학습 비용과 다음 순서

raw 후보 상한255829347은 최종 accepted SFT 수/토큰 수가 아니다.
JAT135634570, Procgen61028574, CoinRun55185433, SmallWorlds1990385 transition(정책/역동역학으로 두 번 생성)이 큰 부분이다.
따라서 수년 값은 오래 걸리는 첫 측정의 선형 외삽이지 확정 ETA가 아니다.
하지만 이 정도 단기 커널 개선만으로 전량 독립 프레임 처리를 며칠로 줄일 수 있다고 말할 근거도 없다.

권장 순서:
- 검증된 FLA 및 sparse logits를 opt-in 설정으로 정리하고 다양한 긴 입력/각 자료 종류의 save/resume 검사를 진행한다.
- 제한된 버퍼에서 입력 길이에 따라 batch를 구성하고 긴 입력은 작은 batch로 보내는 token budget 방식으로 OOM과 padding을 줄인다.
  샘플 누락/중복, DDP rank 간 균형, 결정적 resume를 함께 검증해야 한다.
- 같은 episode의8~16프레임을 multi-turn trajectory로 묶어 공통 system/action-space prompt를 반복하지 않는 변환을 시험한다.
  모든 행동에 loss를 주고 policy는 미래 frame에 접근하지 않게 하며 inverse만 명시된 미래 관측을 사용한다.
  이는 설계 제안이며 이번에 구현/가속 배율 검증한 기능이 아니다. 첫 CoinRun 예제는 전체270토큰 중 이미지8토큰/정답29토큰이어서 공통 지시문 반복을 줄일 여지가 있다.
- 학습 예산과 게임/행동/성공 시연의 균형을 정한다. 모든 게임 종류를 사용하는 것과 모든 raw frame을 별도 샘플로 한 번씩 처리하는 비용을 분리한다.
  전량 정책을 자동으로 downsample 하거나 기존 원본을 삭제하지 않았다.

## 상태·재현 자료

- 본 학습 재개점: runs/qwen35-full-corpus-v1/full-sft/v0-20261209-232122/checkpoint-100
- primary: data/state/qwen_training.json / 상세 data/state/qwen_full_training.json
- 진단 결과: .tools/training-performance-report.json / proof.json
- 진단 launcher: .tools/training_perf_driver_v2.py, training_perf_phase4.py, training_perf_confirm.py
- 통신 probe: .tools/training_perf_network.py
- 수치 검증: .tools/training_perf_kernel_check.py, tests/test_qwen_performance.py
- 46개 관련 unit tests 통과. 실제 GPU save/resume를 sparse 최적화까지 검증한 상태는 아니다.
- Git commit/push나 로컬 D: 미존재 상태에서 다른 checkout 복사는 하지 않았다.

공식 근거: [Transformers Qwen3.5](https://huggingface.co/docs/transformers/model_doc/qwen3_5),
[ms-swift Qwen3.5 best practice](https://github.com/mtu/ms-swift/blob/main/docs/source_en/BestPractices/Qwen3_5-Best-Practice.md).
