# GRPO 학습 속도 최적화 — 2026-12-16

`dshs-7e5eb360`의 RTX A6000 48GB 두 장에서 실제 저장된 Memory G4 학습 그룹을 재생했다. 모델은 원래와 같은 NF4 Qwen3.5-4B + FP32 언어 LoRA이며, 학습 부모는 1176, reference는 71, 별도 grounding은 1080이다. 현재 운영 후보 1179와 기존 모델 파일은 변경하지 않았다. 로컬 D: 경로가 연결되지 않아 서버에만 반영했다.

## 실측 결과

| 측정 | 기존 | 균형화 |
|---|---:|---:|
| 전체 업데이트 | 457.68초 | 379.91초 |
| old/ref 준비 | 96.09초 | 79.33초 |
| minibatch 역전파 구간 | 312.67초 | 259.77초 |
| 최종 full-vocabulary KL 진단 | 47.56초 | 39.19초 |
| GPU별 응답 수 | 41 / 31 | 36 / 36 |
| GPU별 예상 연산량 | 285800 / 185228 | 235089 / 235939 |
| 최종 old-policy KL | 0.00419686 | 0.00407947 |

소요시간 **16.99% 감소**, 업데이트 처리량 **1.205배**다. 한 그룹을 비교한 결과이며 여러 게임·반복 측정에 대한 일반화 수치는 아니다. 같은 CUDA 동기화 계측을 양쪽에 적용했다. 모델 로딩, 실제 게임의 진행 시간, 체크포인트 저장은 위 업데이트 시간에서 제외했다. G4 후보를 GPU 2장으로 60초씩 두 번 플레이하는 시간은 별도로 필요하다. 따라서 전체 본학습의 단축률은 17%보다 작을 수 있다.

## 적용한 변경

`training/tool_grpo_fast.py`가 CPU에 저장된 실제 rollout 입력·토큰·행동 확률·advantage·trajectory weight·teacher mask를 함께 이동한다. 문맥 길이 + 출력 길이 + 호출 고정비 512를 비용으로 보고 긴 샘플부터 GPU에 배정하며 샘플 수도 균등하게 제한한다. 원본 호출 ID가 rank 사이에 겹치므로 manifest는 source_rank/source_index/sample_id를 함께 보존한다. 동일 호스트에서만 교환하며 rank당 1GiB 교환 상한을 넘으면 원래 배정으로 진행한다.

old/ref FP32 분포 캐시는 각각 rank당 512MiB에서 2048MiB로 확대했다. 두 GPU에서 최대 8GiB의 호스트 캐시 한도이며 초과분은 기존대로 .tools에 저장한다. 이번 그룹은 disk spill이 없어졌다. 기존 디스크 비용은 약 1초여서 주요 개선은 GPU 연산량 균형화에서 나왔다. GPU 간 gradient 통신도 기존 전체 그룹 약 0.29초로 주요 병목이 아니었다.

모델 커널, 정밀도, 입력 문맥, 학습 데이터, trajectory 정규화, epoch=2, minibatch 최대 16/rank, LR=5e-7, clip=.2는 유지했다. 정책71의 전체 어휘 KL penalty beta=.02, old-policy target KL=.02 early stop, 실제 생성 확률 parity guard(mean .15 / max 1), 양쪽 오류 동기화와 Adam rollback도 같은 updater를 사용한다.

**샘플 재배정으로 shuffle와 global minibatch 구성은 달라진다.** 따라서 최종 가중치와 minibatch별 gradient의 비트 일치를 요구하지 않는다. 동일한 full minibatch에서는 FP64 CPU 두 rank와 serial 업데이트가 rtol/atol 1e-12 이내로 일치함을 확인했다. 실제 비교에서는 72개 응답·1,419개 응답 토큰 위치·2 epoch·6 optimizer step 및 모든 trajectory weight를 유지했다. 두 rank의 최종 weights와 Adam은 완전히 일치했다. 실제 게임 점수 개선은 이번 속도 비교의 평가 항목이 아니다.

## 운영

옵트인 설정은 `config/tool_grpo_fast_v1.json`이다. 기존 설정의 기본 실행 방식은 유지했다. 제공 preset은 기존 부모1176/5그룹 파일럿 재현 설정이다. 새로운 장기 학습은 시작하지 않았다.

```bash
.tools/graph-node-eval-env/bin/python -m scripts.prepare_tool_grpo \
  --config config/tool_grpo_fast_v1.json \
  --out runs/tool-grpo-balanced-ready --check
```

`--check`는 새 run 생성이나 GPU 실행 없이 source/model pin을 검사한다. 실제 실행은 별도 새 run과 `--launch`를 명시해야 한다. 준비기와 학습기가 balanced 엔진을 선택하고 해당 소스도 새 run의 manifest에 포함한다.

## 재현 및 기록

- 기준 측정: `.tools/tool-grpo-speed-v1/baseline-rank*.json`.
- 완료 비교: `.tools/tool-grpo-speed-v3/comparison.json`.
- 측정 당시 코드: 각 측정 폴더의 `source/`와 `source-sha256.json`.
- 기준 재사용 SHA: `.tools/tool-grpo-speed-v3/baseline-provenance.json`.
- 최종 코드/보존/프로세스 검사: `.tools/tool-grpo-speed-v3/final-verification.json`.
- CUDA operator profile: `.tools/tool-grpo-operators-v1/operators-rank*.txt`, trace JSON.
- 재생기: `python -m training.tool_grpo_speed_bench --out .tools/NEW --variants baseline,balanced` (torchrun 2 rank, 기존 GPU 환경 필요).
- 집계기: `python -m scripts.summarize_tool_grpo_speed --out .tools/tool-grpo-speed-v3`.

전체 checkpointing 해제와 큰 adaptive 보존 예산은 메모리 한도에 걸려 채택하지 않았다. 소규모 adaptive 설정은 메모리 증가에 비해 효과가 작았다. Liger/compiled 정규화는 단건 속도가 개선됐으나 gradient 차이가 native 반복 오차보다 커서 채택하지 않았다. 실험 소스와 결과는 .tools에 보존하고 운영 학습 코드에는 연결하지 않았다. CUDA profile의 주 비용은 mm 약38%, copy 약19%, mul 약16%였다. 긴 문맥은 약9천 토큰까지 증가한다. 문맥 길이를 바꾸는 다음 최적화는 생성/재계산 확률 일관성과 실제 게임 성능을 별도로 검증해야 한다.
