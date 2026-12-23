# 정책1422: owned-local delta PPO 재학습

서버 실행 경로: `dshs-7e5eb360:/home/kasm-user/Generalist-Gaming-Agent/runs/tool-local-delta-ppo-v2`.
로컬 기준 경로는 C:\Users\HOME\Documents\GitHub\Generalist-Gaming-Agent.
실제 실행 상태·점수는 [자동 결과 문서](local_delta_1422_results.md)와 `.tools/local-delta-v2/comparison.json`에서 확인한다. 이 문서는 실험 설계이며 실행 성공·정책 개선을 미리 뜻하지 않는다.

## 변경

- `training/local_delta.py`: 전환별 실제 control owner의 보상만 합산한다. 다른 호출이 제어한 미래 구간은 포함하지 않는다. parent/sub-agent 공동 소유자는 한 이벤트를 균등 분배해 총 보상 질량을 보존한다. 값 함수/GAE는 없다. 장기 효과는 별도 전체 성과 항으로 남기며 국소 항은 편향된 auxiliary policy gradient이다.
- 전체 성과: 같은 게임·시드의 실제 G4 결과에 leave-one-out baseline, 그룹 표준편차 하한 .02와 ±1 제한. 국소 항: Asteroid/Breakout/Pong/Tower 점수 단위 .02/.05/.1/.02, Maze signed potential을 .002 단위로 환산, 벽 한 번 −1, 실제 목숨 손실/실점/새 pause 각각 −3. 최종 A = global + .5×owned_local − bounded own cost. 목숨·실점·충돌을 기존 누적 cap 소진 후에도 빠짐없이 계측한다. 단위와 가중치는 실험 하이퍼파라미터이며 게임 간 최적 균형을 보장하지 않는다.
- 국소 이벤트 절댓값 합이 64를 넘으면 궤적 전체에 동일한 대칭 스케일을 적용한다. 호출마다 이득만 나누고 손실을 묶어 clipping 이득을 만드는 일을 막고, Maze 왕복의 signed delta 합 0을 보존한다. Maze 완료 binary 점수는 전체 성과에만 넣어 중복 보상하지 않는다.
- `navigate_maze`: 모델이 선택하는 공개 스크린샷 도구. 벽·플레이어·목표·키를 픽셀에서 판독하고 perfect-maze 연결성과 벽 상호성을 확인한 뒤 최대16칸(기본12) 키 누름/해제를 sequence로 실행한다. 불확실한 화면은 거부한다. sequence 완료와 .2초 settle까지 모델 재호출을 기다린다. DOM·native grid를 actor 도구에 전달하지 않는다. 현재 공개 게임의 색·격자 문법에 맞춘 도구로 다른 미로에 대한 일반성은 검증하지 않았다.
- Maze 학습 시간창 120→240초. 전후 평가 시간창은 동일하게120초 유지한다.
- main/skill의 system schema와 user `host_tools_available`가 같은 도구 목록을 보게 한다. `track_paddle`·`navigate_maze` op=act alias는 명시적으로 op=tool로 정규화하고 원래 토큰 확률을 보존한다.
- 정책1422 가중치와 rank별 RNG를 복구하되 기존 Adam 모멘트는 초기화한다. 국소 A를 예전 GRPO와 비슷한 단위로 보정한다. 학습률 PPO 5e−7 유지. 성공 CE 후에도 PPO용 Adam을 새로 만든다. 이전 체크포인트/optimizer 파일은 보존한다.

## 데이터와 비교

신규 train seed의 실제 성공 시연만 SFT에 보존한다. native teacher 상태는 격리된 asset copy의 행동 정답 생성·성공 검증에만 사용하며 student 관측에 포함하지 않는다. 별도 공개 도구 시연은 실전 main→coach→main→host tool 호출·복귀를 실행하고 native 목표 달성 시에만 보존한다. 고정 시간 간격의 시연 성공 점수는 실시간 Qwen 평가 점수와 구별한다.

게임·역할·operation·도구·teacher별 균형 표집으로 최대256행, CE 4회(LR2e−6), reference71 penalty와 old-policy targetKL 유지. CE 정답 토큰에 PPO behavior logp를 만들어 붙이지 않는다. 원래12개 게임 모두를 새 PPO에 다시 넣는 실험은 아니며, 이번 PPO 학습 대상은 진단한5개 게임이다.

PPO: Asteroid/Maze/Breakout/Pong/Tower를 교대로 각각10개 새 시드, **50그룹 G4 = 200실제 플레이**, 이전5그룹의10배. train1621000..1621049, 성공 시연1622000대, 평가1625001..1625004로 분리한다. 8시간 상한·마지막 평가1시간 예약으로 중단 시 실제 완료 그룹 수를 보고한다. 각 그룹 원자 저장, 소스/모델/데이터 SHA pin, 수동 STOP은 그룹 경계 저장 후 평가로 이어진다. 격리된 무효 그룹은 학습량에 포함하지 않는다.

평가: 동일한 새 runtime에서 parent1422(before), 성공 CE 직후(after-warmup), PPO 후(after), 각 **8게임×4새 시드=32판**, 총96판. native 원점수·목숨·상대 득점·Maze 충돌과 잔여거리/완료·Tower 실제 처치와 pause·도구 호출·추론 시간을 함께 비교한다. 소스/제어 변경과 SFT/PPO 효과를 구분하기 위한 3단계이며, 공식 Kaggle 벤치마크 점수는 아니다. 실시간 타이밍 변동과4seed 표본 한계가 있다. 기본 정책을 자동 승격하지 않는다.

## 유지하는 제약

두 RTX A6000 동기 gradient SUM/균형 minibatch, on-policy 실제 generation logp parity 검사, PPO clip .2/2epochs/target old-policy KL .02, frozen reference71 full-vocab KL beta .02 penalty_only, frozen1080 grounding/head. reference에 대한 hard cap을 새로 추가하지 않는다.

## 사전 검증 증거

- 새 public Maze seed1622490: 140칸 이동·native 출구 완료. public Breakout seed1622590: 200점·목숨3·native 6개 이상 벽돌 목표 완료. 둘 다 scripted teacher 검증이며 Qwen 향상 수치가 아니다.
- 실제 native Maze sequence 벽 충돌3회가 private counter에서도 정확히3회; actor info에 private telemetry 없음.
- 저장된 v3 학습 기록의 Maze 전진68건을 새 target으로 진단 재계산하면68건 모두 양수(기존0건). 옛 기록에는 누적 counter가 없어 단일tap wall flag로 재구성한 진단이며, 새 live counter는 별도로 검증했다.
- foreign-future 분리·공동 owner 질량 보존·양/음 호출 분할 루프·모든 Pong 실점 penalty·deferred 도구 ownership·공개 Maze 연결성·양 role 도구 목록·CE/PPO 분리의 CPU2rank 검증을 수행한다. 원본 정책1422·71 SHA 보존은 준비 및 실행 종료 시 검증한다.

실행 사전검사 완료: GPU2장 parent1422 동일 weights digest/두 rank RNG 복원/Adam state0 확인. 최종64회귀·Ruff 통과. 성공19episode5194행에서256행(도구선택 navigate31/track52)을 선별,7544출력token·최대47token·prompt818..3422token 모두 실제processor인코딩검증. source/data285파일·기존checkpoint99파일 pin. 현재 단계와 최종 비교는 자동 결과 문서를 조회한다.
