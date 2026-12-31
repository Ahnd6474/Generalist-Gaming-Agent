# 정책1215에서 추가12라운드 PPO

23:56:09 UTC 관측에서 정책1215 로딩과 실제 수집 시작을 확인했다. 초기 체크포인트 로그의 목표는 training_rounds12, 기존 이력897회·이번 새 단계0회였다. 첫 Connect Four를27호출(유효26개)로 완료해1라운드1/37판을 저장했고 다음 Maze를 sequence 행동으로 플레이 중이었다. traceback은 없었다. 아직 첫37게임 수집 전이므로 새 PPO optimizer 단계는0이다. 확인 근거는 `.tools/sequential-ppo-dannyahn-v4/collection-start-observed.json`과 원본 로그다.

[노트북 버전4(session389708905)](https://www.kaggle.com/code/dannyahn/gga-sequential-all-game-mc-ppo?scriptVersionId=389708905)를2026-12-28 23:51:38 UTC에 접수했다. 최초23:52:19 UTC 관측에서 실제 실행 로그·RTX Pro6000 배정·CUDA probe 통과를 확인했다. 당시 모델 로딩과 optimizer 업데이트는 아직 관측 전이었다. 자동 모니터는5분 간격으로 하나만 실행한다. 접수 시 GPU 잔여량은 약27시간28분이며 실제 세션 진행과 구분한다.

사용자 요청에 따라 완료된 정책1215에서 추가12라운드를 준비했다. 한 라운드는37게임 각1판의 수집 절차 완료 후 전체 유효 호출로 공용 PPO2epoch를 수행하는 단위다. optimizer를12번만 실행한다는 뜻이 아니다. 새 게임 사례는37×12=444개이며 무신호 판의 재시도는 별도다. 이전3라운드의 tensor를 새 정책의 on-policy 표본으로 재사용하지 않는다.

이전 마지막 정책1215의 LoRA·optimizer·RNG·critic·동결 head 파일을 그대로 보존했고 SHA 검증을 통과했다. 기준 digest는 `e768d496a5f5499fd44b40dce2b9f6e1f1a8f8a26c33275143196882155eda9c`다. 기존 총 optimizer 이력897회(그 이전48회+직전849회)를 이어가되 이번 실행의 새 단계는0부터 별도로 센다. SFT는 추가하지 않는다.

게임·모델 표집 시드 시작값은각7,501,111과7,503,111이다. 직전3라운드와 기본 시드·재시도 시드가 겹치지 않음을 검사했다. 게임 목록37종, 정책 하네스86개 모듈, 보상, PPO-Clip0.1, LR5e-7,2epoch, KL 벌점/target-KL 중단OFF를 유지한다. Pixel Hop의 일시적 사망·레벨 전환 판독 교정과 게임당 최대3회 새 시드 재수집도 유지한다. 자동 조준·카드 풀이·타워 배치 제어기를 추가하지 않는다.

정책1215의 직전 최종 평가4판을 학습 전 기준선으로 재사용한다. 게임/시드/정책/status/보상 유효성을 검증했고 원본 trace도 Input에 보존한다. 기준 원점수는 Target0·Tower0·Memory1·Asteroid90이다. 학습 후 같은4게임·같은 시드8505001을 최신 정책으로 평가한다. 공식 Kaggle 점수나 독립 일반화 성능으로 해석하지 않는다.

새 Input은 checkpoint와 감사 자료를 평범한 파일로 담아 내부 ZIP 자동 해제 문제를 피했다. 실제1215 adapter504개와 두 head 복원, 격리 worker 초기화 및74개 사전 검사를 통과했다.44개 Input 파일을 압축/해제 상태 모두 SHA로 검증했고 훼손 거부·런타임 수집 계약 일치도 확인했다. 이 검증은 GPU 학습 완료를 의미하지 않는다.

Kaggle 설정은 dannyahn 계정의 기존 노트북 버전4, RTX Pro6000, 대회 연결·Internet OFF, 세션 상한11시간이다.12라운드를 먼저 끝내면 종료하고, 세션 경계에 먼저 도달하면 체크포인트·미완료 수집 버퍼를 보존한다. PPO 미니배치 중 경계에 걸리면 현재 라운드 업데이트 전체를 되돌린 후 완성된 on-policy 버퍼로 재개한다. 세션을 넘기는 후속 실행은 실제 paused 상태와 보존 파일 검증 후 판단한다.

준비 도구는 `scripts/prepare_sequential_continuation.py`, 로컬 노트북은 `kaggle/sequential_mc_ppo.ipynb`, 고정 배포/검증/실행 자료는 `.tools/sequential-ppo-dannyahn-v4/`다. 직전3라운드 결과와 정책1215는 `.tools/sequential-ppo-dannyahn-v3/`에 보존한다.
