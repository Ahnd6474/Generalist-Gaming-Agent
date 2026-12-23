# 오프라인 멀티게임·도구 SFT 노트북

주 실행 파일은 `kaggle/multigame_tools_offline_rtx_pro_6000.ipynb`다. 사용자가 이미 올린 **GGA data bundle 폴더**를 그대로 읽는다. 입력 ZIP 경로를 지정해도 된다. 별도의 데이터 재업로드나 코드 clone은 필요 없다. 노트북 안에 수정 실행기·데이터 병합기·기존 공개 도구·공식 입력 검증기를 포함했다.

인터넷은 OFF로 유지한다. 사용자 설치 환경을 확인하며 기본값에서 pip를 실행하지 않는다. 설치가 필요할 때만 `INSTALL_LOCAL_WHEELS=True`, `WHEEL_DIR`를 지정하고 `pip --no-index --find-links`로 설치한다. Hub 관련 offline 환경변수와 `local_files_only=True`를 적용했다. Qwen은 `/kaggle/input`에 연결한 실제 모델 디렉터리에서만 읽고 원격 모델 ID를 거부한다. `MODEL_DIR=None`이면 Qwen3.5-4B config/가중치를 찾아 유일한 경로를 선택하고, 여러 개이거나 없으면 경로 지정을 요구한다.

`DATA_INPUTS=[]`는 `/kaggle/input`에서 `gga-rendered-sft-v1/v2` manifest와 `train.jsonl`을 찾는다. 스크린샷의 `GGA data/data/manifest.json` 구조에 대응한다. 필요하면 `DATA_INPUTS=[Path('/kaggle/input/.../bundle.zip')]`처럼 지정한다. ZIP은 경로 탈출·중복 항목·symlink·압축 해제 예산을 검증하고, 모든 데이터·이미지는 manifest SHA를 대조한다. 다른 형식의 게임 코드 ZIP을 행동 정답으로 간주하지 않는다.

현재 bundle에서 사용 가능한 게임은 다음7종이다.

| 게임 | 원본 입력 행 | 도구 리플레이 및 중복 제거 후 행 |
|---|---:|---:|
| Tower | 240 | 293 |
| Asteroid | 160 | 226 |
| Memory | 128 | 188 |
| Target | 32 | 92 |
| Maze | 32 | 96 |
| Pong | 32 | 94 |
| Breakout | 16 | 69 |

원본640행 중 정확히 같은 요청·정답16개를 제거해 native 검증 정답624행을 유지하고, 공개 도구 인터페이스 리플레이434행을 추가했다. 총1058행이다. main993, coach22, critic24, skill16, perceive3이며 act451/tool479/call63/return65다. 이 수치는 실제 기존 bundle으로 CPU에서 재생성·검사한 결과다. 모델이나 GPU를 로드하지 않았다.

도구는 `vision`, `effect`, `input_program`, `wait_change`, `notes`, `object_action`, `track_paddle`, `navigate_maze`, `hold_pointer`, `release_inputs`10종이 모두 포함된다. 기존 직접 행동과 main/sub-agent 호출·복귀를 보존하며, 도구가 필요 없는 직접 행동도 학습한다. 추가 리플레이는 저장된 public screenshot과 public controls에 실제 기존 도구를 실행해 생성한다. notes 저장/조회/값 활용, 한 번의 vision과 객체 ID 선택, 잘못된 ID 복구, 중복 조회 후 정상 관측으로 복귀, bounded 대기·입력·패들 추적·미로 요청, 명시적 입력 중단, 픽셀 변화 활용을 다룬다. 각 리플레이에는 명시적 작업 문맥을 넣으며 평소 게임에서 무조건 도구를 쓰라고 지도하지 않는다.

이 자료는 **새 게임 성공 시연이 아니다**. `native_event_verified=False`, `supervision.kind=public_tool_replay`, 실제 tool 검증/source native 증빙을 분리해 저장한다. 화면 변화는 보상·성공이나 인과 효과로 취급하지 않는다. 도구 검증은 브라우저를 실행하거나 미래 프레임을 만들어내지 않는다.

표집은 Tower 집중 구성에서 **게임별 균형**으로 바꿨다. 각 게임의 모든 정답을 먼저 포함하고 작은 게임을 반복해 같은 노출량을 맞춘다. 현재7게임이면 round당293×7=2051개/65 global batches다. global batch32, BF16/NF4, response 길이128·전체8192 상한, LR1e-6, KL beta .02/old target .02, GPU1/2장, 5업데이트마다 atomic 저장·재개를 사용한다. 역할은 공용 언어 LoRA를 학습하며 frozen vision/좌표 head는 변경하지 않는다.

**모든 원래 게임의 정답이 복구된 것은 아니다.** Blarglike, off_line, Invaders, Gravity, Laser, Dive, Mines, 2048의8종은 현재 bundle에 없다. Cavebots는 기존 선언에 따라 held-out으로 유지한다. coverage.json에 이 목록을 기록한다. 추가 호환 정답 폴더·ZIP을 연결하면 자동 병합하고 게임 수에 맞춰 균형 표집한다. `REQUIRE_ALL_15_TRAIN_GAMES=True`로 설정하면15종의 정답이 모두 있어야 학습한다. 기본 False에서는 실제 자료가 있는7게임으로 진행하며 누락을 출력한다. 이름을 all-game으로 바꾸어 누락을 숨기지 않는다.

노트북을 재실행할 때는 준비 recipe와 데이터 SHA를 확인해 전처리를 재사용한다. 입력·도구 리플레이 설정을 바꾸면 PREPARED를 새 경로로 지정한다. 동일 모델·데이터·코드·GPU 수/정밀도·조건의 체크포인트만 optimizer/cursor 재개를 허용한다. 정책1474/정책71 가중치가 없어 기본은 명시적인 fresh/base이며, 기존 학습 재개나 reference71 유지라고 주장하지 않는다. 복구한 학교 모델에는 checkpoint 모드와 정책71 실제 adapter를 지정한다.

실제 게임 평가는 이 노트북의 범위 밖이다. CPU 도구/데이터/수학 검증과 실제 GPU 실행을 구분한다. RTX Pro6000에서의 모델 로드·학습·속도·점수는 아직 검증하지 않았다.
