# 전체 게임 수집 후 순차 MC PPO

최신 수집 정책은 실패 판의 새 시드 재시도다. 한 판에 유효 호출이 없으면 원본 응답·종료 사유와 시도 텐서를 감사용으로 보존하고, 게임 시드와 모델 표집 시드를 바꿔 최대3회(첫 시도 포함) 수집한다. 재시도에서 실제 실행된 유효 호출을 얻으면 모두 PPO에 사용한다. 3회 모두 실행 가능한 호출을 못 얻은 게임은 무신호로 명시하고 다른 게임을 계속 수집하며, 다음 라운드에서는 다시 새 시드로 시도한다. 모든 게임의 시도 절차가 끝나야 업데이트한다. 전부 무신호면 optimizer를 실행하거나 보상을 만들지 않는다. 보상 검증 실패·가중치 불일치·캐시 훼손은 단순 무신호와 구분해 계속 차단한다.

재시도 진행도도 manifest의 `attempts`에 기록하므로 세션을 재개해도 이미 실패한 같은 시드를 반복하지 않는다. 최종 유효 호출은 `entries`에서 로드하고, 실패·대기 중 재시도 파일도 SHA 검사와 회수 대상에 포함한다. 수집 시도 수·유효 게임 수·무신호 시도 수는 분리해 집계한다. 최신 이전 기록과 실제 실행 상태는 [dannyahn 재개 기록](sequential_dannyahn.md)을 참조한다.

현재 노트북은 [sequential_mc_ppo.ipynb](../kaggle/sequential_mc_ppo.ipynb)다. 실제1212 adapter/head 복원·별도 worker 초기화·63개 검사를 통과한 뒤, 사용자 지시에 따라2026-12-28 13:44:21 UTC에 [hyeonsoo15/gga-sequential-all-game-mc-ppo](https://www.kaggle.com/code/hyeonsoo15/gga-sequential-all-game-mc-ppo) 버전1을 API로 접수했다. RTX Pro6000·Internet OFF·대회 연결이며 기존 오프라인 Dataset을 재사용한다. GPU 배정·수집과 실제 optimizer step은 `.tools/sequential-ppo-v1/latest-status.json`과 원본 로그로 확인한다. 접수 자체를 학습 업데이트 완료로 해석하지 않는다. 기존 버전4의 소스와 결과는 `.tools/policy-owned-ppo-v1/`에 보존한다.

## 실행 순서

고정 4게임 기준 평가 → 학습 37게임을 빠짐없이 수집 → 전체 유효 호출로 공용 MC PPO → 체크포인트 → 다음 라운드 → 고정 4게임 최종 평가 순서다. 완료 기준은 지정한 라운드와 평가 사례의 소진이다. 세션 시간이 부족하면 `paused`이며 미완료 수집으로 업데이트하거나 학습을 끝낸 것으로 처리하지 않는다.

기본값은 다음과 같다.

| 설정 | 값 |
|---|---|
| 시작 정책 | 검증된1212; 과거 보조 제어기와 학습한 이력은 유지됨 |
| 학습 게임 | 기존 학습용37게임; Cavebots는 계속 학습 제외 |
| 게임당 시도 | 라운드당1판; `EPISODES_PER_GAME`으로 늘림 |
| 수집 순서 | 모든 게임의1판째를 마친 다음 모든 게임의2판째 진행 |
| 학습 라운드 | 3 |
| PPO | 공유 LoRA, MC return, clip0.1, LR5e-7,2epoch |
| 미니배치 | 호출8개; 게임을 섞고 게임·에피소드별 총 가중치를 균등화 |
| 호출 상한 | 없음; 올바르게 실행되고 생성이 완료된 모든 호출 보존 |
| 평가 | Target·Tower·Memory·Asteroid의 고정 시드, 전후 각4판 |
| 정책 선택 | 마지막 실제 학습 정책을 평가; 기준 정책으로 자동 교체하지 않음 |
| 세션 경계 | 최대11시간, 저장 여유120초; 완료 기준으로 사용하지 않음 |
| 하드웨어 | RTX Pro6000, 대회 연결, Internet OFF |
| KL | 벌점0, target-KL 중단 OFF; clipping 사용 |

모든37게임을 하나의 GPU tensor batch에 한꺼번에 올린다는 뜻은 아니다. 동일한 행동 정책으로 모은 전체 게임의 논리적 rollout batch를 만든 뒤, 작은 미니배치로 순회하며 gradient를 계산한다. 자원이 늘면 판수와 라운드를 늘릴 수 있다.

## 호출 보존과 보상

입력 텐서·생성 토큰·old log-probability·JSON schema·역할·호출별 return을 CPU tensor 파일에 저장한다. main, sub-agent, 정보 도구, 직접 행동을 이름으로 거르지 않는다. 실제로 실행되지 않은 응답, 미완료 생성, 무효 결과는 actor 학습에서 제외하고 게임별 coverage에 남긴다. 유효한 호출이 없는 에피소드는 수집 완료로 인정하지 않는다.

기존의 양의 진행만 남기는 필터와 에피소드당8호출 상한은 새 경로에서 사용하지 않는다. 득점이 없어도 실제 피격·오발 등에서 나온 MC 신호를 유지한다. 게임별로 advantage 규모를 보정하고 호출 수가 많은 게임이 전체 loss를 지배하지 않도록 한다. 모든 return이0인 게임의 호출은 보존·집계하되 임의의 양의 보상을 만들지 않는다. 순수0 advantage 미니배치는 Adam momentum/weight decay만으로 가중치를 바꾸지 않도록 optimizer step을 생략한다. 그러므로 수집 coverage와 실제 학습 신호 coverage는 구분한다.

전체 유효 호출을2epoch 방문하며,8optimizer step 같은 총 상한을 두지 않는다. 역할별 학습량은 실제 샘플링된 호출에 달려 있다. sub-agent가 호출되지 않았다면 sub-agent 학습이 있었다고 표시하지 않는다. 자동 조준·카드 짝 선택·미로 풀이 등 이전 자동 제어기는 활성화하지 않는다.

순수 MC 경로는 사용하지 않는 linear/MLP critic의 예측·특징 저장·학습을 생략한다. 호출 경계의 native 점수 probe는 유지한다. 현재 방식은 미래 팀 return이며 COMA나 인과적 counterfactual 기여도 추정은 아니다.

## 일시정지와 재개

버전1은 지뢰찾기의 재시작으로 현재 점수가 내려가자 이전 delta 검증이 `score reset/decrease`를 반환해 수집2/37에서 paused가 됐다. GPU 장애나 시간 제한이 아니며 실제 PPO 업데이트는0이었다. 새 MC가 사용하는 native 최고점 원장은 유효했으므로 판정 경로를 분리했다. 현재 점수가 내려가도 이전 최고점까지 다시 올린 부분은 보상을 중복 지급하지 않는다. 실제 플레이 중의 판독 실패·비정상 시간창은 계속 거부하며, 점수가 없는 시작 메뉴는0보상으로 처리한다.

`.tools/sequential-ppo-v2/cache-migration.json`은 정책1212와 원래 입력·토큰·old 확률이 바뀌지 않았고, 보존한 Snake·Pong의91개 호출(유효88개)의 MC return을 원본 native probe로 재계산해 정확히 일치함을 확인한 기록이다. 기준4판도 재사용한다. 버전2는 Kaggle이 내부 감사ZIP을 풀어 원본 컨테이너를 없앤 영향으로 모델 로딩 전 중단됐다. 버전3은 펼친81개 파일을 원래 파일별SHA와 대조하도록 고치고68개 사전 검사 후 재접수했다. 실제 진행은 `.tools/sequential-ppo-v3/`에서 확인하며 버전1/2 결과는 보존한다.

`sequential-state.json`에 `baseline/collect/update/evaluation/complete` 단계와 완료 라운드를 저장한다. `round-buffers/round-N/`에는 완료한 에피소드의 텐서와 파일별 SHA가 있다. 정책 가중치 digest·버전·게임/시드·프롬프트 실행 코드·보상/생성 설정이 일치할 때만 미완료 라운드의 자료를 재사용한다. 수집 중 가중치를 변경하지 않는다.

PPO 도중 세션 경계에 도달하면 진행 중인 라운드의 업데이트를 원래 가중치·optimizer로 되돌리고, 완성된 수집 버퍼는 그대로 보존한다. 재개 시 그 라운드의 PPO를 처음부터 다시 실행한다. 이미 완료·저장한 라운드는 재수집하거나 재학습하지 않는다. 미니배치 중간부터의 gradient 재개는 구현하지 않았다.

Kaggle 이전 Output을 Input으로 연결하고 노트북의 `SEQUENTIAL_RESUME_ROOT`를 `sequential-state.json`이 있는 결과 폴더로 지정한다. 그 상태가 가리키는 체크포인트를 로드한 뒤 미완료 에피소드/단계부터 이어간다. 동일한 준비 버전과 설정을 유지해야 한다. `training-audit.zip`에는 JSON 감사 자료만 있고 tensor cache·checkpoint는 포함되지 않으므로, 감사 ZIP만으로 재개할 수 없다.

필수 보존 자료는 `sequential-state.json`, 해당 체크포인트 전체, 미완료 라운드의 `round-buffers`다. 최종 평가는 진행 커서가 저장되어 중단된 평가만 이어간다. 중단 후 새 Kaggle 세션을 자동 제출하지 않는다.

## 준비와 검증

`python -m scripts.prepare_sequential_ppo`는 기존 오프라인 Input을 재사용하고 `.tools/sequential-ppo-v1/`에 노트북·배포 정보·고정 소스를 준비한다. 기존 실행을 덮어쓰거나 업로드하지 않는다.

`python -m scripts.preflight_critic_ppo --root .tools/sequential-ppo-v1`은 실제1212 adapter/head 복원, 별도 worker 초기화, 전체 게임 순서와 수집 장벽, tensor 무손실 재개, 모든 호출 gradient 및 세션 경계 rollback을 검사한다. CPU 사전 검사이며 새 Linux GPU 실행 검증을 대신하지 않는다.

2026-12-28 22:16 KST API 조회에서 hyeonsoo15의 GPU 주간 총량은30시간, 사용량은14,561.573초, 예약은0초였다. 잔여는 약25시간57분이며 갱신 시각은2027-01-02 00:00 UTC다. 실제 잔여량과 GPU 배정 가능성은 실행 시 다시 확인해야 한다. 이전8단계 종료의 원인은 잔여 할당량 부족이 아니라2시간 중75분의 평가 예약, 작은 수집 버퍼, 양의 진행 필터와8호출 표집이었다.
