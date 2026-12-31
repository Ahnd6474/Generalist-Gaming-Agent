# dannyahn 계정의 순차 PPO 재개

## 버전3 완료 결과

PPO와 Tower 배치의 관계를 원본 전후 trace로 추가 확인했다. 같은 평가 시드의 정책1212는 전 구간 타워0개였고 정책1215는 최대2개였다. 학습 궤적에서는 정책1212(첫 라운드)·1213(둘째 라운드)가0개,1214(셋째 라운드)가 최대2개를 배치했으나 이후 재시작으로0개가 됐고 처치 점수는 모두0이었다. 이번 실행은 SFT나 규칙 기반 배치를 추가하지 않은 PPO 전용 실행이다. 출발1212는 기존 SFT/PPO 이력이 있는 모델이므로 처음부터 PPO만으로 능력을 획득했다고 해석하지 않는다. 여러 평가 시드 없이 배치의 안정적 학습이나 PPO의 인과 효과를 확정하지 않는다.

정책1215의 최종 Tower/Target 원본 trace도 확인했다. Tower는 약28.65초에 타워1개·30.25초에2개가 되었고 골드는180→105→30으로 감소해 실제 배치가 확정된다. 다만 첫 웨이브 전환은109.05초로 늦었고 마지막 상태는 wave1·towers2·lives20·kill_points0이었다. 원점수0을 타워 미배치로 해석하지 않는다. Target은 START 좌표(398,549)를 클릭해 시작한 뒤(276,355)를17회 클릭했고 최종 hits0·misses17이었다. `find_ui`1회·`track_objects`1회 호출은 있었으나 반복 고정 좌표 클릭이 명중으로 이어지지 않았다. 도구 호출 자체를 효과적인 추적으로 표시하지 않는다. 원본 입력 승인과 실제 게임 상태를 구분한 근거는 `.tools/sequential-ppo-dannyahn-v3/tower-target-trace-audit.json`이다.

API에서 COMPLETE를 재확인했다. 정책1212에서1215로3라운드를 완료했고 각 라운드37게임 모두 유효 호출을 확보했다.111개 게임 사례의 유효 호출은1,172/1,137/1,147개(총3,456개), optimizer 단계는286/281/282회(새849회)다. Pixel Hop도 라운드마다 유효2개씩 총6개를 학습 대상으로 확보했다. 첫 라운드만 세 번째 시드까지 재시도했고 후속 두 라운드는 첫 시도에 성공했다. 평균 PPO loss는-0.4181/-0.3335/-0.3996, 마지막 미니배치 loss는0.1368이며 전부 유한했다. 서로 다른 라운드의 PPO loss를 지도학습 오차처럼 단조 개선 지표로 해석하지 않는다.

고정 시드8505001의4게임 실제 원점수는 Target0→0, Tower150→0, Memory1→1, Asteroid50→90이다. 게임당 전후1판이며 공식 Kaggle 점수가 아니다. Asteroid는 개선, Tower는 퇴행했고 나머지 두 게임은 동일해 전반적 성능 향상으로 결론 내릴 수 없다. Tower의 normalized_score는 원점수150과0에서 모두0이므로 현재 자동 평균만으로 전체 개선을 주장하지 않는다. 원점수 퇴행을 우선 보고하며 normalized 집계 불일치는 별도 점검 대상이다.

최종 checkpoint·감사 로그·평가 자료를 로컬로 회수했고 다운로드 오류는0이다. 최종 정책1215의 checkpoint manifest SHA 검증을 통과했으며 LoRA digest는 `e768d496a5f5499fd44b40dce2b9f6e1f1a8f8a26c33275143196882155eda9c`다. CPU 무결성 검증은 새 GPU 재평가를 뜻하지 않는다. 결과는 `.tools/sequential-ppo-dannyahn-v3/completion-audit.json`, 모델은 `.tools/sequential-ppo-dannyahn-v3/output/checkpoints/final/`에 있다. 설정된3라운드를 소진해 종료됐으며 자동 후속 학습은 접수하지 않았다. 아래 시작·수집 기록은 그 당시 상태다.

2026-12-29 02:59:22 KST 실제 관측에서 모델 로딩과 수집 재개를 확인했다. Pixel Hop은 세 번째 시드27501070에서 호출3개 중 유효2개를 확보해18/37판째로 버퍼에 저장했고 다음 Maze를 플레이 중이었다. 첫 번째 실패를 포함한 재시도 이력이 유지되며, 점수0의 실패 플레이도 실제 유효 호출이면 학습 대상에 포함된다. 새 PPO optimizer 단계는 아직0이고 모든 게임 시도 후 업데이트한다. 이 결과는 Pixel Hop의 높은 점수나 학습 효과를 입증하지 않으며, 이전0유효호출 때문에 전체 수집이 막히던 문제를 실제 GPU 실행에서 통과한 근거다. 원본 로그와 `.tools/sequential-ppo-dannyahn-v3/retry-observed.json`에 보존했다.

수정 [버전3(session389601763)](https://www.kaggle.com/code/dannyahn/gga-sequential-all-game-mc-ppo?scriptVersionId=389601763)은2026-12-29 02:54:26 KST에 dannyahn 계정으로 접수했다. 02:55:20 KST 최초 관측에서 RTX Pro6000 배정·CUDA probe 통과와 초기 설정 로그가 확인됐으며 아직 새 optimizer 업데이트는0이었다. 자동 모니터는 하나만5분 간격으로 실행한다. 실제 모델 로딩·재수집 결과는 `.tools/sequential-ppo-dannyahn-v3/latest-status.json`과 원본 로그를 확인한다.

Pixel Hop의 원인은 별도로 확정했다. 원래 `src/main.js` 판독기는 `dead`, `gameOver`, `levelComplete`를 모두 terminal로 분류했으나 엔진은 목숨이 남은 dead에서 Enter/시간 경과로 부활하고 levelComplete에서 다음 레벨로 넘어간다. 기존 delta 입력 가드는 terminal을 고정하고 Enter까지 막으므로 Python 종료 검사만 바꾸면 불충분하다. 버전3은 원본 SHA가 고정된 파일의 점수 판독식만 serve-time Hook으로 바꿔, 목숨이 남은 사망과 레벨 전환을 playing으로 유지한다. 실제 gameOver 또는 목숨0의 사망은 계속 terminal이며 점수·물리·입력은 바꾸지 않는다. 자동 재시작 제어기도 추가하지 않는다. Node에서 실제 reader/입력 guard를 함께 실행해 재개 가능 상태의 Enter 허용·완전 종료 차단과 점수 보존을 확인했다.

재시도만 반영한 버전2(session389599155)는 이 원인을 확인해 모델 로딩 중 취소했고 취소 ACK를 받았다. 원본17판은 버전1 Output에서 보존돼 있다. 새 수집·optimizer 업데이트 로그는 버전2에서 관측되지 않았고 중단 후 새 학습 Output도 공개되지 않았다. 수정 버전3의 준비·검증·실행 증거는 `.tools/sequential-ppo-dannyahn-v3/`에 저장한다.

후속 버전2는 Pixel Hop의 무신호 판을 그대로 버리는 대신 새 시드로 재시도한다. 원본17판535호출(유효517개)과 기준4판을 재사용하며, 첫 Pixel Hop 실패는 감사 자료로 보존하고 다음 시드부터 시작한다. 첫 실패의 텐서는 이전 구현이 저장하지 않았고 모든 호출이 실행 전 종료로 부적격임을 원본 credit에서 확인했으므로 학습용 샘플을 재구성하지 않는다. 게임당 최대3회 시도 후 유효 호출을 얻은 게임 전체를 PPO에 사용한다. 전부 실패한 게임은 다음 라운드에 새 시드로 다시 수집하며 원래37게임 목록에서 제거하지 않는다. 실제1212 복원·격리 worker 초기화와72개 사전 검사, 모니터5개 검사, Kaggle ZIP/자동 해제 입력과 훼손 검출을 통과했다. 준비 도구는 `scripts/resume_sequential_retries.py`, 증거와 새 실행 상태는 `.tools/sequential-ppo-dannyahn-v2/`에 있다.

사용자 요청에 따라 제공된 다른 계정의 토큰을 확인하고 dannyahn으로 옮겼다. 인증과 약29시간57분의 GPU 잔여량을 확인한 뒤 [dannyahn/gga-sequential-all-game-mc-ppo](https://www.kaggle.com/code/dannyahn/gga-sequential-all-game-mc-ppo) 버전1을2026-12-29 01:34:00 KST에 API로 접수했다. 이 접수는 GPU 배정·학습 업데이트 확인과 구분한다.

정책1212, 원래37게임 수집 순서·시드, PPO2epoch×3라운드, clip0.1·LR5e-7, KL 벌점/중단OFF를 유지한다. 기준4판과 Snake·Pong2판의 원본 입력·생성 토큰·old 확률·보상은 재사용한다. 공유 정책/하네스86개 모듈은 변경하지 않았다. 평가는 Target·Tower·Memory·Asteroid 고정4게임이며 이전 hyeonsoo15 버전3은 취소 상태로 보존한다.

기존 dannyahn의37게임 Dataset은 data/manifest.json을 다운로드해 기대SHA `7a92a2cef34014a1e0cb9679599aa7e643e743ac6b56e55538957f788bf16b55`와 일치함을 확인했다. 의존성·원래1212 checkpoint·감사된 resume Input은 원본 바이트 그대로 비공개 Dataset 세 개로 업로드했다. 계정 자격 증명은 업로드에 포함하지 않고 로컬 DPAPI로 보관한다.

이번 노트북에는 첫 셀의 `STARTUP_PHASE notebook-enter`, 코드 셀별 시작·완료 기록과 `startup-stages.jsonl`을 추가했다. torch import·CUDA 확인·작은 GPU 연산은 별도 자식 프로세스에서90초 제한으로 먼저 검사하고 `cuda-startup-probe.json`에 남긴다. 모델 학습 로직과 수집 확률은 바꾸지 않는다. 실행 worker가 시작되지 않으면 이 기록도 생기지 않으므로 API RUNNING만으로 초기화 성공을 표시하지 않는다.

실제1212 adapter/head 복원과68개 사전 검사를 통과했다. 초기 단계 파일의 실제 줄별 기록도 CPU에서 확인했다. CPU 검사만으로 새 GPU 학습을 검증했다고 표시하지 않는다. 실제 GPU·model_ready·전체 수집 장벽·PPO 단계는 `.tools/sequential-ppo-dannyahn-v1/latest-status.json`, 원본 로그와 session receipt로 확인한다. 자동 모니터는 하나만5분 간격으로 사용하며 terminal 후처리 오류에서 반복 다운로드하지 않는다.

준비/계정 이전 도구는 `scripts/prepare_sequential_account.py`, API 접수 도구는 `scripts/run_critic_ppo.py`다. 원래 hyeonsoo15 상태와 [중단·회수 결과](sequential_session_recovery.md)를 새 계정의 실제 성과와 섞지 않는다.

2026-12-29 01:38:25 KST 관측에서 session389570744의 실제 시작 로그, RTX Pro6000 CUDA 검사 통과(6.524초), 정책1212 모델 로딩과 수집 재개를 확인했다. 첫 라운드는 기존 Snake·Pong2판과 새 Mines1판을 합쳐3/37판 완료했고 Connect Four를 플레이 중이었다. Mines는 원점수0.2624113475, 유효 호출10개로 저장됐다. 새 PPO optimizer 업데이트는 아직0회다. 상태에 남은 actor_optimizer_steps48은 재개한 원본 이력이며 이번 실행의 새 업데이트로 세지 않는다. 이 시점의 로그에는 traceback이 없었다.

후속 확인에서 실행은 약16분 만에 종료됐고 Kaggle 상태는 COMPLETE이나 내부 학습 상태는 paused였다. 첫 라운드17/37판의 버퍼를 저장한 뒤18번째 Pixel Hop이 `episode has no eligible model calls`로 전체 수집을 막았다. trace상0.2초 관측에 대한 첫 추론은 약1.02초였고1.25초에 phase=dead·lives=1을 terminal로 읽었다. 모델이 반환한 Enter는 `episode-ended-before-execution`으로 실행되지 않아 호출1개가 학습 부적격이었다. terminal 판독이 올바른 게임 종료인지 재개 가능한 중간 사망인지 추가 검증이 필요하며, 현재 증거만으로 게임 자체 결함으로 단정하지 않는다. 37게임 장벽을 통과하지 못해 새 optimizer 단계·사후 평가는0이다. 체크포인트와17개 캐시 파일을 로컬로 회수했고 SHA 검증을 통과했다. 정책은1212·기존 가중치 digest 그대로다. 상세 근거는 `.tools/sequential-ppo-dannyahn-v1/pause-analysis.json`에 보존했다.
