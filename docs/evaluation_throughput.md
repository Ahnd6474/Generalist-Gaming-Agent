# 평가 병목 측정과 게임 환경1·2·4개 비교

현재 단계는 로컬 CPU 측정·구현·회귀 검사 완료, RTX Pro6000 실제 비교 실행 중이다. GPU 처리량·지연·점수의 개선 수치는 아직 완료 결과로 확인하지 않았다.

## 로컬에서 실측한 범위

`python -m scripts.profile_local_inference`는 모델을 내려받거나 실행하지 않고 실제 정책712의 Qwen3-VL tokenizer와 실제 Tower 공개 입력4개를 사용한다. 기존 응답을 필드 순서에 맞게 JSON 정규화·재토큰화해 JSON schema parser에 재생한다. 원본 생성 token을 그대로 재생하는 PPO 확률 검사가 아니다.

| CPU 구간 | 입력별 중앙값 범위 |
|---|---:|
| 텍스트 토큰화만 |8–9ms|
| JPEG 디코드·240×270 축소만 |12–14ms|
| JSON schema/BPE parser 초기화·응답 재생 |110–552ms|

응답은13–56token이다. 텍스트·이미지는 각10회, parser는 각3회 측정했다. tokenizer 제약 테이블의 최초 생성은2.74초였으며 요청마다 반복되는 작업이 아니다. GPU 추론·전체 AutoProcessor 처리·비전 encoder·GPU 동기화·실제 게임 성능은 이 수치에 포함하지 않는다. Windows 로컬 CPU 결과를 Kaggle의 절대 지연이나 전체 병목 비율로 대체하지 않는다.

결과: `.tools/eval-throughput-v1/local-cpu-profile.json`.

## 구현한 평가 전용 경로

`kaggle/eval_inference.py`는 전체 vocabulary score 반환과 PPO 입력 복사·log-prob 계산을 생략한다. 실제 응답 token·도구 schema·응답 원문·역할·샘플 ID·호출 시간은 기록한다. 경량 sample에는 입력/old_logps가 없고 `supports_tool_ppo=False`인 모델만 허용한다. 기존 학습 경로의 확률 계산은 유지한다.

요청마다 JSON parser와 난수 generator를 분리한다. 각 요청에서 schema로 마스킹한 logits에 온도0.6·top-p1·top-k0의 multinomial sampling을 적용하고 그 token을 선택한다. 요청별 RNG seed는 episode sampling seed와 호출 순번으로 결정하므로 worker 번호·배치 도착 순서가 난수 흐름을 공유하지 않는다. 배치 형태에 따른 부동소수점 차이까지 동일하다고 주장하지 않는다.

서로 다른 prompt 길이를 left padding하고 이미지 patch/grid를 요청 순서대로 합친다. 완료된 행은 멈추고 자신의 최초 완료 길이를 보존한다. 각 요청의 token 제한도 따로 적용한다. Qwen 배치에 알 수 없는 processor 필드가 생기면 임의 처리하지 않고 중단한다.

CPU의 작은 실제 Transformers 모델로 서로 다른 schema·prompt 길이·완료 길이, 이미지 순서, 배치 위치와 난수 분리, 학습 경험 저장 차단을 검사했다. 기존 schema 생성과 실제 PPO probability 재계산/optimizer 회귀 검사, spawn한4개 worker의 실제 배치·응답 라우팅을 포함한 관련12개 테스트가 통과했다. Kaggle에서도 실제 Qwen 멀티모달4요청 preflight와 operator profiler를 통과해 실제 게임 단계가 시작됐다.

## 게임 병렬 실행

`kaggle/parallel_evaluation.py`는 spawn한 환경 process마다 Chromium·메모리·main/sub-agent stack·게임 seed를 분리한다. CUDA 모델은 부모 process 한 곳에만 존재한다. 환경들은 pipe로 요청하고 공용 모델이 준비된 요청을 최대2ms 기다려 microbatch로 처리한다. 고정 크기 배치가 채워질 때까지 기다리지 않는다. 한 게임에는 동시에 한 모델 호출만 진행한다.

이는 고정된 microbatch 생성이며 실행 도중 새 요청을 끼워 넣는 continuous batching은 아니다. 배치 내 짧은 응답이 긴 응답을 기다리는 영향도 실제 지연/점수에 포함된다. 게임 시뮬레이션을 추론 중 멈추지 않는다.

`python -m scripts.smoke_parallel_evaluation`로 로컬의 실제 브라우저를1·2·4개 실행해 각4종, 총12판의 process/IPC/driver 동작을 확인했다. 이 검사는 scripted skip backend이므로 모델 성능·유효 학습 자료가 아니다. 결과는 `.tools/eval-throughput-v1/local-browser-smoke.json`에 해당 제한과 함께 저장된다.

## Pro6000 비교 계획

[실행 노트북](https://www.kaggle.com/code/dannyahn/gga-eval-throughput-policy712) 버전1. 비공개·Internet OFF·RTX Pro6000·정책712 가중치 고정. 게시된 소스와 로컬 소스 일치를 확인했다. 기존 피드백 압축 평가와는 별도의 작업이다.

1. 같은 공개 입력에서 기존/평가 전용 경로를 측정한다. CPU의 encode·경험 복사·JSON mask callback·종료 검사·score 후처리와 CUDA forward/비전 encoder event를 구분해 기록한다. 비전 encoder 시간은 첫 forward에 포함되므로 합산해 이중 계산하지 않는다. 진단 hook과 operator profiler는 점수를 재는 실제 게임에서 사용하지 않는다.
2. 실제 Qwen 이미지4요청 배치로 schema와 생성 동작을 확인한다. token 제한으로 잘린 응답은 별도로 기록하며 게임 평가에서도 fallback으로 집계한다.
3. 전체16게임×새 시드2개×네 조건=128판을 수행한다.

| 조건 | 모델 호출 | 동시 게임 환경 |
|---|---|---:|
| legacy_1 | 기존 score/경험 캡처 |1|
| eval_1 | 평가 전용 |1|
| eval_2 | 평가 전용 microbatch |2|
| eval_4 | 평가 전용 microbatch |4|

모든 조건에서 기존 v4 하네스·NF4/BF16·SDPA·이미지 제한·시간 예산·같은 게임/샘플링 seed를 사용한다. 피드백 하네스 변경과 속도 변경을 섞지 않는다. 두 번째 시드에서는 조건 순서를 뒤집는다. 게임은 일반60초, Pong/Maze/Tower120초이며 게임을 pause하지 않는다.

처리량은 완료 게임/시간·모델 요청/s·출력 token/s·접수된 입력/s로 측정한다. 브라우저/환경 process 시작과 IPC는 포함하고, 모델 가중치 로드·공통 warm-up은 제외한다. 지연은 worker가 본 실제 request round trip의 평균·p50·p95와 queue p95를 기록한다. 원점수·시작 여부·실행 입력·fallback은 게임/시드별로 유지하며 미측정 점수를0으로 바꾸거나 서로 다른 게임의 원점수를 합산하지 않는다.

측정으로 어느 동시성이 가장 나은지 결정한다. 처리량만 높고 실시간 점수/지연이 나빠지는 설정을 개선으로 보고하지 않는다. 정책712 digest의 전후 불변을 확인한다. 이 평가 전용 backend는 PPO용으로 사용하지 않는다.

## GPU 초반 구간 측정

모델 로드·warm-up 후 같은 입력4개에서 기존 생성 호출은0.847–1.137초, 평가 전용 생성 호출은0.852–1.122초였다. 각 입력의 출력 길이는22–27token이다. 기존 확률 후처리·token 복사는1.2–3.8ms, CPU 입력 복사는약0.04ms로 작았다. JSON 제약 callback wall time은약91–113ms였다. callback 시간은 GPU→CPU 동기화를 포함할 수 있으며 순수 CPU 연산 시간으로 단정하지 않는다.

따라서 불필요한 평가 계산을 제거한 것만으로 큰 속도 향상을 주장할 근거는 없다. 총 생성 시간에는 callback·장치 연산·framework 비용이 함께 포함된다. CUDA forward/vision event와 operator trace는 별도 파일에 보존하고, 최종128판 결과에서 병렬 실행의 처리량·지연·점수를 비교한다.

초반 값의 출처는 `.tools/eval-throughput-v1/live-stream.log`의 `INFERENCE_PROFILE` 행이다. 완료 결과는 `.tools/eval-throughput-v1/output-v1/`에 회수하며, 분석기는 `python -m scripts.analyze_eval_throughput <결과폴더> --out <분석폴더>`다. 상태 watcher와 완료 후 분석기를 실행해 비교표 생성까지 연결했다.

재생성: `python -m scripts.prepare_eval_throughput`. 로컬 실행 노트북은 `.tools/eval-throughput-v1/deploy/eval-throughput.ipynb`, 실제 실행 worker는 `kaggle/eval_throughput.py`다. 원본 런타임과 모델·입력 Dataset은 이전과 동일한 검증된 오프라인 자산을 사용한다.
