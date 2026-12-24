# 분기 학습 첫 실제 게임 비교 결과

**구현과24판 평가를 완료했지만, 이번 설정에서 기존 그룹 PPO 대비 개선은 없었다.** 분기군은 유효 PPO 응답1개로2optimizer step만 학습했다. 강제 대안 중 반복2회에서 모두 나아진 정답이 없어 **SFT는 실제로 실행하지 않았다.** 따라서 이번 결과는 충분히 학습한 LOLS/Vine+SFT 조합의 성능 검증이 아니다.

실행: [GGA LOLS Vine Branch Pilot](https://www.kaggle.com/code/dannyahn/gga-lols-vine-branch-pilot)의 버전1. Kaggle worker와 출력 `status.json` 모두 complete를 확인했다. 실제 버전은 로컬 `.tools/branch-pilot-v3/published.json`에도 고정했다.

## 실제 플레이

RTX Pro6000 Blackwell·BF16/NF4·Internet OFF. 세 조건 모두 동일한 실제 정책944 가중치에서 시작했다. Memory·Target·Maze를 학습 대상으로 삼고,2048을 포함한4게임×새 평가 시드1965001/1965002×조건3개=24판을 독립·순차·실시간으로 평가했다. 각 판60게임초이며 추론 중에도 게임이 진행된다. 공식 Kaggle 점수가 아니다.

| 게임 | 고정944 | 그룹 PPO | 분기 PPO |
|---|---|---|---|
| Memory | 0·0 | 0·0 | 0·0 |
| Target | 1125·1415 | 1708·시작 실패 | 1452·시작 실패 |
| Maze | 0·0 | 0·0 | 0·0 |
| 2048 | 84·60 | 180·24 | 152·24 |

모든24판의 fallback은0회다. 시작 성공은 고정944가8/8, 그룹 PPO와 분기 PPO가 각각7/8이었다. 시작 실패의 native 원점수는 `None`이며, 위 표에서0점으로 바꾸지 않았다.

분기군과 그룹 PPO를 같은 판끼리 비교하면 개선0판, 같은 점수5판, 동일한 시작 실패1판, 퇴행2판이다. Target 첫 시드는1708→1452,2048 첫 시드는180→152였다. Memory·Maze 회복도 확인하지 못했다. 두 학습군의 계산량은 일치시키지 않았고 시드는2개이므로, 알고리즘 일반의 우열이나 통계적 유의성을 주장하지 않는다.

## 실제 학습과 보상 귀속

| 항목 | 그룹 PPO | 분기군 |
|---|---:|---:|
| 수집 시간 | 384.55초 | 892.48초 |
| PPO에 사용한 실제 응답 | 98개 | 1개 |
| PPO optimizer step | 14 | 2 |
| 강제 대안 교정 SFT 정답 | 0 | 0 |
| SFT optimizer step | 0 | 0 |

분기군은 실제 궤적6개 결정 지점에서 후보4개씩을 비교했다.5개 지점이 재생 검증을 통과했고, 이20개 후보의 후속 실행40개를 측정했다. Target의 나머지1개 지점은 step3의 환경 prefix가 달라져 노드 전체를 버렸다. 불일치한 부분 후보로 advantage나 정답을 만들지 않았다.

검증된5개 지점의 독립 정책 root 표본10개 중8개는 원래 선택과 같았다. 유효한 PPO 신호는 Memory의 main 클릭 응답1개에서만 나왔다. 원래 클릭과 다른 카드 클릭은 평균 정규화 return .125, 조회 대안은0이었다. 아래의 소수 return은 정규화된 게임 성과와 시작 보상으로 계산한 값이며 원점수가 아니다. `Q(original)−V(policy)`는 .0625475, 정책 표본 표준편차로 나눈 실제 advantage는1이었다. 이 **23-token 실제 응답**만 PPO2epoch로 업데이트했다. 강제 후보나 반사실 후속 응답을 PPO actor 표본으로 사용하지 않았다.

생성 확률 재계산·gradient 사전 검사를 통과했고, 실제 reference258을 동결한 KL penalty beta .02와 old-policy target KL .02를 적용했다. 두 번째 분기 PPO step 직전 old-policy KL mean은 .002969였다. reference KL은 별도 penalty의 대상이며 .02 이하라는 뜻이 아니다. 전체 미니배치의 loss/KL은 `branch-vine-sft-training.json`에 있다. PPO loss는 CE가 아니며, 음수 loss 자체로 실제 게임 개선을 판단하지 않는다.

## 학습 신호가 적었던 이유

1. **정책 대안이 거의 같은 선택이었다.**5개 검증 지점 중4개에서는 정책 표본과 원래 선택의 측정 성과 차이가 없어 PPO 신호가0이었다. 현재2개 root 표본·2개 지점/게임 설정으로는 역할별 실패를 충분히 포괄하지 못했다. 유효 학습 응답은 main뿐이며 sub-agent 학습 개선은 검증하지 못했다.
2. **스키마 유효성만으로 만든 강제 후보의 의미가 약했다.**0거리 scroll, 화면 모서리 click/move,1픽셀 높이 crop, 목적 없는 일반 문장의 find_ui query가 포함됐다. 강제 후보13개에서 일관된 개선 정답은 없었다. 이는 후보 생성기 개선이 먼저 필요하다는 실제 관찰이다.
3. **우연한 평균 상승을 교정 정답으로 채택하지 않았다.**Target의1픽셀 crop은 두 후속 실행에서 .3595/.3255였다. 원래 선택은 .326/.326이므로 평균만 보면 더 높지만 한 반복에서는 낮다. 이런 사례를 SFT 정답으로 만들지 않는 필터가 작동했다. 이 결과가 crop의 기여도를 입증하지는 않는다.
4. **짧은 보상 창과 시간 분포 차이가 남는다.**Maze는 모든 후보의6게임초 native return이0이었다. 현재 수집은 고정 시간 환경이라 추론 중 게임이 멈추며, 실시간의 조회·추론 지연 비용을 게임 시간에 반영하지 않는다. 실제 플레이의 반복 조회·시작 지연을 충분히 학습했다는 근거가 없다.

다음 우선순위는 단순히 epoch를 늘리는 것이 아니라, 공개 객체·문서화된 입력에 근거한 의미 있는 후보 생성, 실패 지점 표집과 정책 대안 다양성, Target 재생 불일치의 세부 진단, 지연을 반영한 시간창과 검증된 진행 보상이다. 현재 결과만으로 장기 학습 효과를 기대하기는 어렵다.

## 저장과 검증

코드/노트북: [실행 설명](branch_learning.md), `kaggle/branch_learning_pipeline.ipynb`. 실행한 버전1은 `.tools/branch-pilot-v3/deploy/branch-pilot.ipynb`에 고정했다. 이후 로컬 템플릿의 불필요한 설정 제거·진행 로그·결과 회수만 정리했으며, `branch_credit.py`, `branch_rollout.py`, `pipeline_policy.py`의 핵심 학습 코드는 실행 버전과 동일함을 확인했다.

원본 결과와 두 모델은 다음 로컬 경로에 있다.

```text
.tools/branch-pilot-v3/output/gga-branch-pilot-results/
  frozen-evaluation.json
  group-ppo-evaluation.json
  branch-vine-sft-evaluation.json
  branch-vine-sft/cycle-0/collection.json
  branch-vine-sft/cycle-0/ppo-experience.json
  branch-vine-sft/cycle-0/correction-sft.json
  checkpoints/group-ppo-cycle-0-ppo/
  checkpoints/branch-vine-sft-cycle-0-ppo/
```

2개 checkpoint의 adapter·optimizer·RNG·메타데이터를 인증서의 모든 파일 SHA와 대조했다. 각 모델은 정책 번호945지만 서로 다른 분기 모델이므로 디렉터리와 digest로 구분한다. 원본944와 이전 GGA V1은 교체하지 않았다. 큰 원본 factual JSON/tensor는 Kaggle Output에 남아 있으며 기본 회수에서는 제외했다.

로컬 단위·실제 optimizer·하네스 관련62개 검사가 통과했다. 실제 Chromium의 scripted prefix replay6건과 후보4개 노드 연결 검사도 통과했다. scripted 결과는 모델 점수로 집계하지 않았다.

재검증 명령:

```text
python -m scripts.check_branch_experiment --retrieve
python -m scripts.analyze_branch_experiment
```

상세 감사 결과는 `.tools/branch-pilot-v3/audit.json`이다. 기존 notebook의 최신24판 결과를 기준으로 판단하며, 중간 로그나 optimizer loss만으로 개선을 주장하지 않는다.
