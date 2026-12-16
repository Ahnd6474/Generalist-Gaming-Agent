# 공동 강화학습 실행 검증

검증 시각: 2026-12-10T23:20:38+09:00. 원격 저장소 /home/kasm-user/Generalist-Gaming-Agent.
로컬 지정 경로 D:/files/github/Generalist-Gaming-Agent는 현재 접근 불가이므로 이번 변경을 로컬 동기화했다고 주장하지 않는다.

## 실행기와 실제 공동 업데이트

- GPU: 학교 13호기 RTX 3070 8GB. 기존 A6000 2장의 72시간 본학습은 변경하지 않았다.
- 기본 모델: Qwen3.5-4B, 리비전 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a.
- 언어부 LoRA rank 8, 학습 파라미터 16,232,448개. 비전부/기본 가중치는 고정.
- 메인 call → coach return → 메인 재개가 실제 모델 샘플링으로 실행됐다.
- 역할별 log probability를 재계산하여 같은 공유 LoRA에 실제로 역전파했다.
- 정책 버전 0 → 1 → 2, 업데이트 2회. 각 업데이트는 main 8호출 + coach 1호출, 합계 18호출/328개 응답 토큰이다.
- 시작 화면의 최초 main 출력 2개는 판독 불가 구간이어서 학습에서 제외했다.
- coach의 실제 호출별 gradient norm은 0.102012와 0.065893으로 0이 아니다. 메인 출력도 각각 0이 아닌 gradient를 가진다.
- v2 가중치 파일 SHA256: 090588c16df4ffa5a5a93dacd953a75f4bbde3b08f95408e101ff973b9580a1d.
- Naru 작업 a5c24fefe2는 종료 코드 0, session 7e5eb360으로 delivered. 원본 수신 파일과 저장소 복사본 SHA256 동일.

## 실제 게임 결과

| 구분 | 게임 | seed | 정책 버전 | 최고 원점수 | 정규화 점수 |
|---|---|---:|---:|---:|---:|
| 개발 평가 전 | Cavebots | 5101 | 0 | 판독 없음 | 0 |
| 학습 1 | OffLine | 4101 | 0 | 46 | 0.05889885 |
| 학습 2 | OffLine | 4102 | 1 | 46 | 0.05889885 |
| 개발 평가 후 | Cavebots | 5101 | 2 | 판독 없음 | 0 |

각 에피소드는 최대 65초/8결정의 작은 기능 검증이다. 실제로는 8결정 상한에서 일찍 끝났다.
Cavebots는 전후 모두 시작 화면을 벗어나지 못했다. 점수 개선이나 미지 게임 일반화를 입증한 결과가 아니다.
네 에피소드의 브라우저 오류·reader lost·input timeout은 모두 0이다.
invalid/fallback 결정은 4개 존재하므로 모델 프로토콜 오류까지 없었다고 주장하지 않는다.
warmup은 점수·학습에서 제외했고 전후 평가는 같은 게임/샘플링 seed로 비교했다.

결과 폴더: runs/joint-official-smoke-a5c24fefe2.
summary.json, learning.jsonl, 각 에피소드의 transitions.jsonl/credit.json/rollout.pt,
final/adapter와 final/learner.pt, import-verification.json을 보존했다.
공개 게임의 이 실험 분리는 숨은 Kaggle test가 아니다.

## 검증 중 수정한 문제

첫 진단 98f126690c에서는 coach 호출이 점수 판독 전 시작 화면에 있었다.
판독 불가 구간을 억지로 0점으로 채우지 않았기 때문에 coach는 업데이트에서 제외됐고,
joint-gradient assertion이 의도대로 실패했다. 이 실패 자료는 runs/joint-official-diagnostic-98f126690c에 별도 보존했다.
진단 호출을 유효한 점수 기준값 이후로 옮긴 v2가 위 공동 업데이트를 통과했다.
이것은 진단 프롬프트로 위임을 요청한 실행 검증이며 자연스럽게 최적 위임 전략을 학습했다는 뜻은 아니다.

추가 검토에서 추론 사이에 지나간 점수 최고값을 현재 화면 값만으로 놓치는 경우를 확인했다.
수정된 보상은 공식 판독기의 animation-frame best_value를 우선 사용한다.
v2의 16전이를 다시 재생하면 4전이의 보상 시점/크기가 달라진다. 기록은 reward-replay.json에 보존했다.
수정 보상과 실제 체크포인트 재개는 후속 GPU 작업 d62117120b에서 종료 코드 0으로 검증을 마쳤다.
기존 v2 결과를 수정된 보상으로 학습한 것처럼 소급 해석하지 않는다.

현재 단위·회귀 검증 55개 통과.
기본 진입점·다중 스텝 skill·호출/복귀·예산·오류 격리·점수 누락 경계·오래된 정책 거부·응답 토큰 마스크·체크포인트 복구를 포함한다.


## 최종: 수정 보상 + 실제 재개 검증 완료

후속 작업 d62117120b는 RTX 3070 8GB에서 v2의 adapter/optimizer/역할 기준값을 복구했다.
초기 가중치 SHA와 역할 기준값이 v2 최종 상태와 정확히 일치하는지 확인했다.
판독기의 animation-frame best_value를 사용하는 수정 보상으로 OffLine seed 4103을 직접 플레이했다.
정책 버전 2 → 3으로 갱신했으며 main 8호출 + coach 1호출, 응답 153토큰 모두 실제 정책경사에 참여했다.
coach gradient norm은 0.08073766, 전체 clipping 전 gradient norm은 0.08146303이었다.
현재 소스의 delegation.py/joint_policy.py/joint_online.py 해시가 이 GPU 실행 manifest와 일치한다.

| 구분 | 게임 | seed | 정책 버전 | 최고 원점수 | 정규화 점수 |
|---|---|---:|---:|---:|---:|
| 개발 평가 전 | Cavebots | 5102 | 2 | 16 | 0.02666667 |
| 학습 | OffLine | 4103 | 2 | 46 | 0.05889885 |
| 개발 평가 후 | Cavebots | 5102 | 3 | 17 | 0.02833333 |

한 번의 짧은 실시간 실행에서 1점 차이는 프레임/실행 시간 차이로도 생긴다. 성능 향상으로 확정하지 않는다.
추가 세 에피소드의 브라우저 오류·input timeout·reader lost는 0, invalid/fallback 결정은 2개다.
seed 5101에서의 이전 0점 결과도 그대로 보존하며 좋은 결과만 선택해 평균을 주장하지 않는다.

최종 결과: runs/joint-official-smoke-d62117120b.
최종 adapter: final/adapter/adapter_model.safetensors.
파일 SHA256: 38fcf66a1d940270f04259a11486c66fea12deac54a05cded467e3e42919bb11.
학습 파라미터 SHA256: 843f9fd0ae2f8f956faa288e630c0a733e2ee912d1d74f0969bf9a6f3f63c71c.
결과 수신 상태 delivered, 원본 수신 파일과 저장소 복사본 해시 동일.
현재 상태 포인터는 data/state/joint_official_rl.json이다.

성공한 v2와 후속 재개 검증을 합쳐 실제 공동 업데이트는 3회, 학습 호출은 main 24개 + coach 3개, 응답 481토큰이다.
이는 기능·역전파·체크포인트 재개의 검증량이며 본 학습 완료량이나 성능 증명의 양으로 해석하지 않는다.
본 설정 config/joint_official_rl.json의 공식 학습 게임 3개/30에피소드는 준비됐으며 이번 검증에서 장기 학습으로 자동 전환하지 않았다.
