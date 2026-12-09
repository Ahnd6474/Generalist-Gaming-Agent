# 재시작 시 작업 인계

## 2026-12-09: 2-GPU DDP로 본 학습 전환

사용자가 두 GPU 사용을 요청해 할당된 세션 A6000 GPU0/1에 DDP로 전환했다. GPU0의 기존 약5.8GB 점유 프로세스는 종료하지 않았다. NCCL 2-rank all-reduce와 실제 LoRA4step DDP 학습/저장을 먼저 통과했다(.tools/qwen-ddp-smoke-result.json).

현재 출력은 runs/qwen35-curriculum-2gpu-v1이다. primary 상태 data/state/qwen_training.json의 supervisor PID5386 / child PID5389를 따른다. single-GPU의 PID3558/3561 실행은 종료했고 원래 출력은 보존했다. 기존 단일GPU 최신 완전 저장 checkpoint-100에서 optimizer/scheduler와 함께 재개했다. 전환 직전 단일GPU 로그의 미저장 업데이트(최대140step)는 새 실행에서 재계산하므로 이전 로그와 새 로그를 섞어 진행률을 해석하지 말 것.

실행 recipe는 .tools/qwen35-active-recipe-2gpu.json, CUDA_VISIBLE_DEVICES=0,1 / NPROC_PER_NODE=2이다. microbatch1×GPU2×gradient_accumulation8=전체배치16으로 유지했다. gradient checkpointing은 use_reentrant=False, ddp_find_unused_parameters=False, SDPA를 사용한다. 기존처럼 각 단계1epoch,100step 저장/단계 끝 전체 평가다. 최초 확인에서 재개 후120/575step, loss0.09178723/grad_norm0.05457713, 약3.285초/update로 단일GPU 약5.54초 대비 약1.7배였다. 최신 진행은 반드시 새 출력의 logging.jsonl을 다시 읽는다.

training.qwen_sft는 NPROC_PER_NODE>1일 때 torch.distributed.run으로 rank를 시작한다. curriculum의 --resume-first는 첫 단계의 trainer checkpoint를 복원하고 뒤 단계는 이전 LoRA로 초기화한다. 출력은 새 폴더만 허용하므로 기존 경로에 --run을 중복 실행하지 않는다. 총배치와 LR는 유지했지만 world size 변경으로 단일GPU와 비트 단위 동일한 난수·샘플 순서를 주장하지 않는다. 런처/재개 테스트5개와 native17+GUI11개가 통과했다.

## 2026-12-09: Qwen 본 학습 시작

사용자가 학습 시작을 명시했다. 현재 실행은 runs/qwen35-curriculum-v1, 할당된 사용자 세션 A6000 GPU1이다. supervisor PID3558, curriculum PID3561. 상태는 data/state/qwen_training.json, 전체 stdout/stderr는 data/state/qwen_training.log, 단계 진행은 runs/qwen35-curriculum-v1/curriculum.json과 각 stage의 logging.jsonl을 읽는다. 중복 실행 방지는 data/state/qwen_training.lock의 flock이다. 새로운 --run을 동시에 실행하지 말 것.

실행 순서는 01-inverse -> 02-native-policy -> 03-gga-gui, 각1epoch, LoRA16/alpha32/BF16, microbatch1/gradient accumulation16이다. 실행 recipe는 .tools/qwen35-active-recipe.json으로 고정했다. 전체 검증은 단계 끝(epoch), 체크포인트는100step마다, 최근2개를 유지하고 optimizer/RNG도 저장한다. 최초 확인에서 역동역학10/575step, loss0.148/grad_norm0.3566, GPU1 사용률100%였다. 이 수치는 최초 상태이며 최신 logging.jsonl을 다시 읽어야 한다.

공유 A6000 여유0으로 나루 예약 대신 이미 할당된 세션의 유휴 GPU1을 사용했다. GPU0 기존 작업은 유지했다. SSH가 끊어져도 detached supervisor가 현재 세션에서 실행된다. 컨테이너 자체가 종료되면 checkpoint에서 해당 단계를 training.qwen_sft --resume으로 이어간다. --run은 기존 출력 폴더를 덮어쓰지 않는다.

training.qwen_sft와 qwen_curriculum에 --model-path를 추가했다. .tools/models/Qwen3.5-4B의 HF revision attestation을 검사한 뒤 사용하므로 모델/커널을 재다운로드하지 않는다. --recipe도 curriculum 전체에 전달한다. 로컬모델 pin/경로 이탈/인자 전파 테스트3개 및 기존 native17+GUI11개가 통과했다. 본 학습은 smoke adapter가 아닌 원래 사전학습 모델에서 시작했다.

## 2026-12-09: 외부 게임 변환과 Qwen 학습 준비 완료

운영 서버는 /home/kasm-user/Generalist-Gaming-Agent다. 기존 collection READY/5284파일/490GB 원본과 audit/state를 그대로 사용했으며 새 수집은 시작하지 않았다. training/native_data.py가 실제 소비한 원본 234개를 SHA256/기존 audit overlay와 대조해 변환했다.

최종 데이터는 data/qwen_sft/native-v2다. policy train86276 / validation12262, inverse train9197 / validation3483, native 이미지187833개. 기존 MiniWoB GUI는 train29369 / validation8659 / JPEG3597개다. native-v1은 SUPERSEDED.json으로 차단한다. 기존 정확 중복7241건/검증 중복6706건 제외에 더해, 과제 이름을 제외하고 비교한 BabyAI 기호 관측·목표 중복19건을 v2에서 추가 제거했다.

Atari는 RGBA의 4개 grayscale history 채널을 각각 이미지로 보존한다. BabyAI는 방향+147개 기호+목표 문장인 text 입력이다. Procgen은 native 15행동, Small Worlds는 v2 6행동이며 순수 scripted만 정책 SFT에 쓴다. random CoinRun과 Small Worlds의 noisy/random 자료는 2프레임 역동역학으로 분리한다. native_step은 게임 domain+원래 ID로 복원하는 외부 환경 API이고 GGA 브라우저 tool이 아니다. 마지막 GUI 단계가 공식 GGA 행동 형식을 학습한다. 기타 분류/QA/게임 코드에는 행동을 임의 생성하지 않았다.

Atari/BabyAI/Procgen 초기 세트는 게임당 최대1024건/최대2파일, JAT episode당 최대16step의 예산이다. Small Worlds는 단계/split별4096건, CoinRun 역동역학은8192건의 별도 상한이다. 모든 원본 프레임을 materialize한 결과가 아니다. source split/episode/goal/ID/vector/license/revision은 provenance에 보존하며 test/probe 자료는 훈련에 넣지 않는다. CoinRun은 수집된 train만 사용하고 전용 validation을 꾸며내지 않았다.

전용 환경 .tools/qwen-env: ms-swift4.6.2, Transformers5.24.0, PEFT0.22.0, Datasets4.8.4, Hub1.33.0, PyTorch2.14.1+cu126. requirements-qwen.txt 및 constraints requirements-qwen.lock.txt를 함께 사용한다. 5.26과 Datasets4.8.4는 Hub 버전 요구가 충돌한다. USE_HUB_KERNELS=0으로 추가 Hub CUDA 커널 다운로드를 끈다. 모델은 .tools/models/Qwen3.5-4B에 revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a로 받았다.

실제 GPU 확인: .tools/qwen-direct-smoke-v2/out/result.json status=passed, A6000의 할당된 사용자 세션 GPU1에서 7step, loss/grad 유한, 검증과 LoRA496 tensors 저장, B 가중치 비영 업데이트, 시각부 adapter 없음. 공유 GPU 첫 작업 beec4075cf는 추가 Mamba CUDA binary 다운로드 중 30분 시간 초과했다. 후속 공유 예약 1b45647b46는 낮 시간 large 등급 여유 GPU가 0장이어서 취소했고, 사용자 세션의 유휴 GPU1에서 timeout900초 제한으로 수정된 검증을 마쳤다. 전체 커리큘럼 학습은 시작하지 않았다. smoke adapter를 본 학습의 초기 adapter로 재사용하지 말 것.

실행 준비물: .tools/qwen-train-job 약1.03GB, training.qwen_curriculum의 inverse -> native policy -> GGA GUI 순서, 각 단계는 이전 LoRA 가중치를 읽고 optimizer를 재설정한다. 기본은 plan 출력이고 --run 때만 학습한다. scripts/prepare_qwen_job.py가 코드+정제 데이터만 묶고 이미지 절대 경로/manifest를 재생성해 검증한다. raw/모델가중치/가상환경/자격 증명은 묶지 않는다. 시간 제한으로 중단하면 training.qwen_sft --resume으로 해당 단계를 이어간다. 자세한 설명은 docs/native_training.md.

공식 게임 자산62개는 동일한 local assets.sha256 목록과 모든 바이트를 대조해 서버에 복원했다. data/audit/local_asset_restore.json 참고. 최종 서버 전체126 tests 오류0/skip15, 신규 native17+기존GUI11 tests 통과. Ruff 및 실제 bundle 검증/학습 dry run 통과. 실제 게임 실행 성공률·전체 SFT 성능은 아직 측정하지 않았다.

D:는 현재 연결된 Windows 환경에 없어, 로컬 복사본은 GitHub Desktop이 사용한 C:/Users/HOME/Documents/GitHub/Generalist-Gaming-Agent다. 서버 Git HEAD가 과거 base이며 dirty 상태라도 reset/checkout하지 말 것. 이전 모델 호출 그래프 커밋70e9129는 보존했다. 이번 변환/학습 준비 변경의 commit/push는 아직 하지 않았다.

## 2026-12-09: 전체 수집 READY + Qwen GUI SFT 변환

서버의 공개 원본 5,284파일 / 489,977,862,940바이트 파이프라인이 2026-12-09 00:46 KST에 완료되어 data/READY.json이 생성됐다. 전수검사 pass5267/filtered17, source_errors/unresolved_issues/복구 오류0. LFS 파일 참조407개(고유 객체404), 수정ZIP3개, PNG프로필CRC9개, 빈에셋2개 제외를 재검증했다. MiniWoB GUI 후보38,028쌍/JPEG3597개. PID40056은 정상 종료했다.

사용자의 Qwen3.5-4B 학습용 변환 요청으로 training/qwen_data.py를 추가하고 서버 data/qwen_sft/miniwob-v1에 실제 변환했다. train29369 / validation8659 / images3597. task family별 heldout + image/episode 중복 차단, source split 보존, SHA256/PIL/공식 action 재검증. 대부분 클릭이므로 GUI 행동 SFT warm-up이며 전체 게임 행동 어댑터나 thinking 학습 자료는 아니다.

training/qwen_sft.py는 ms-swift4.6.2의 언어부 LoRA(rank16/alpha32) 계획을 기본 출력하고 --run을 명시할 때만 학습한다. config/qwen35_gui_lora.json, docs/qwen_sft.md 참고. Qwen 모델 revision은 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a. 실제 모델 다운로드·학습·GPU forward는 아직 하지 않았다.

변환 코드·설정·문서를 로컬에도 복사했다. 신규 테스트11개는 양쪽 통과, 실제 bundle verify/dry run과 Ruff 통과. 전체 검사에서는 로컬 pyarrow/cv2 미설치(97 tests 중 import 오류3, skipped6), 서버 게임 자산4개 누락(109 tests 중 오류4, skipped15)이 남는다. 누락 게임은 off_line/blarglike/asteroid_capitalist/cavebots다. 전체 검사 통과나 실제 GPU 학습 준비 완료로 오해하지 말 것.

앞선 그래프 구현 11개 파일은 로컬 C:/Users/HOME/Documents/GitHub/Generalist-Gaming-Agent에도 동일하게 반영했고 GitHub Desktop으로 main의 70e9129에 커밋·푸시했다. 서버 Git HEAD는 과거 base지만 코드 내용은 해당 커밋과 같다. 서버에서 데이터가 생성된 상태이므로 무작정 checkout/reset/새 수집을 하지 말 것.



## 2026-12-08: 학교 서버 모델 호출 그래프 구현

사용자가 SSH 서버에 현재 저장소 설치 및 구현을 지시하여 작업 위치는 학교 세션의 `/home/kasm-user/Generalist-Gaming-Agent`이다. Windows D: 원본을 수정하거나 동기화한 것은 아니다. 변경은 서버 checkout에 있으며 commit/push는 하지 않았다.

`submission/graph_agent.py`는 Qwen3.5-4B 공유 백엔드의 모델 호출 DAG entrypoint다. `call_graph.py`는 직렬화/검증과 비용 기반 조건부 softmax router, `graph_interface.py`는 DAG 실행과 노드별 thinking/예산/trace/행동 검증을 담당한다. 기본 경로는 direct / planned / reviewed, 설정은 `config/model_graph.json`. GPTSwarm/MaAS inspired route-pool baseline이며 전체 supernet/간선 탐색 재현이 아니다. Router 입력은 public metadata/문맥 해시/이전 uncertainty이며 학습된 현재 화면 embedding은 아직 없다.

`training collect --agent graph`로 기록한다. `--learn-graph-router runs/graph/router.json`을 명시해야 train 게임에서 실제 유효 reward로 step별 contextual-bandit REINFORCE를 적용한다. 보상 결측/거절 행동은 학습하지 않는다. `--graph-reward-scale`은 게임별 reward 단위에 맞춰 정한다. checkpoint는 갱신마다 원자 저장/재개하며 평가에서는 `GGA_GRAPH_ROUTER_PATH`로 읽는다. 기본 예산은 3호출/출력1024토큰/8초이며 hard real-time cancellation을 보장하지 않는다.

검증: graph 17 + collection integration 4 + 기존 LLM 14 = 35 tests 통과. 실제 HTTP 테스트 서버, 공식 loader/validator, 모의 환경/실제 trajectory writer와 피드백·저장 경로를 확인했다. 실제 Qwen 가중치 다운로드/추론/미세조정/GPU 게임 성능 측정은 하지 않았다. 상세: `docs/model_call_graph.md`.

대용량 자료 수집 PID11500은 기존 `data_toolkit.py` 파이프라인이다. 이 작업에서 재시작/중단/manifest 변경은 하지 않았다. 최신 진행은 `data/state/status.json`, `pipeline.json`, 로그를 읽어 확인한다. 서버의 `.tools/collector.sh`, `.tools/collector-env`는 앞선 수집 준비 시 생성한 로컬 전용 도구다.


## 최신: data 전체 교체 + 통합 파이프라인 배포

사용자는 정제·검증까지 포함한 도구 완성과 GitHub 게시를 요청했고, 추가 질문에 **GitHub와 로컬 data를 모두 비우고 수집기로 교체**한다고 명시했다. 이전 data 14,590파일 / 465,508,750,543바이트는 삭제 대상이며 공식 ZIP·정제본·감사 보고서도 포함한다. **그러나 2026-12-08 최종 재귀 삭제 명령이 실행 환경의 자동 검토에서 blocked by policy로 거절되어 원본은 아직 남아 있다. 다른 도구로 우회 삭제하지 않았다.** 수집 PID19608은 STOP으로 종료, 감사 PID16756 트리는 종료했고 이전 로그인 바로가기 2개를 제거했다. 새 대용량 수집이나 자동 시작은 켜지 않는다. 새 toolkit과 기존 데이터가 로컬에 공존하므로 로컬 정리는 아직 완료라고 말하면 안 된다. 사용자가 직접 정리하려면 data의 기존 audit/curated/official/processed/provenance/raw/state/tools 8개 폴더를 삭제하고 collector/README.md/*.cmd는 보존하면 된다.

새 진입점 `data/Start.cmd` → `data/collector/Launch.ps1` → 동봉 Windows x64 실행 패키지. `scripts/data_toolkit.py`가 수집→전수 검사→LFS/PNG 복구→MiniWoB 정적 검사/JPEG 정제→metadata/catalog/최종 재검증을 수행하고 통과해야 `data/READY.json`을 게시한다. 실패/중단 시 준비 완료를 남기지 않는다. 5,284개 약490GB 원본, 최소540GB/권장550GB 여유. Python/Git/WSL 설치 불필요. 공식 ZIP 없이 해시를 고정한 검토 코드(`config/reviewed_protocol`)로 정적 검사가 가능하며 공식 에셋은 따로 받아야 한다.

Windows ArrayRecord v1 simple/Zstd 판독기를 추가했다. 원본 SHA256 선검증 뒤 footer·레코드·RGB/행동 길이 검사. 실제 CoinRun100레코드/14,493프레임이 기존 Linux 판독 결과와 일치했다. HighwayHash는 별도 재계산하지 않고 전체 SHA256에 의존하며 다른 인코딩은 거절한다. 기존 데이터 테스트29개 통과. 실행파일 통합 테스트는 임시 HTTP 소스의 다운로드→수정/제외→GUI 중복 제거→READY→중지/재개→의도적 손상 거절→재수집 복구를 검사한다. 전체490GB를 새 패키지로 다시 받거나 재검사한 것은 아니다.

빌드: `.tools/collector-build-env/Scripts/python.exe scripts/build_data_toolkit.py`. PyInstaller 포함 의존성은 `requirements-toolkit.txt`. 결과 ZIP `dist/GGA-Toolkit-Windows-x64.zip`, 게시 준비본 `.tools/publish-data` (내부 `.runtime` 테스트 폴더는 게시 금지). GitHub data에는 45MiB 이하 패키지 조각3개·체크섬·실행기·설명만 게시한다. Git에는 실제 다운로드·로그·정제 데이터가 들어가지 않게 whitelist ignore 적용. 삭제/검증 기록은 `.tools/data-replacement.json`에 보존한다.

## 2026-12-07: 다른 PC용 포터블 수집기

사용자 요청으로 데이터 자체를 업로드하는 대신 수집 도구만 배포하도록 Windows x64 실행파일을 만들었다. `dist/GGA-Collector-Windows-x64.zip` 약 9.9MB, `docs/PORTABLE_COLLECTOR.md` 사용법. `Start.cmd`로 공개 원본 5,284개/489,977,862,940바이트 재수집, 기본 저장은 배포 폴더 `downloads/data/`. 약 540GB 여유 필요. Stop/Status/Retry 및 선택적 로그인 자동 재개 제공. 원본 수집기/감사 프로세스 및 현재 PC의 자동 시작 설정은 변경하지 않았다. Git commit/push/데이터 업로드도 하지 않았다.

`config/collection.lock.json`은 현재 DB의 고정 URL·크기·SHA256을 내보낸 목록이며 개인 인증정보/진행 상태는 없다. `scripts/portable_collect.py`가 기존 collect.py를 재사용하고 별도 출력 DB로 재개한다. 정제본·복구 LFS 객체·Kaggle 공식 자료는 이 배포 범위에 포함하지 않는다. URL 삭제 시 기존 백업을 대체할 수 없다.

빌드: `data/tools/collector-build-env/Scripts/python.exe scripts/build_portable_collector.py` (Python 3.11/PyInstaller 6.22.0). 목록 재생성은 명시적 `--refresh-lock`일 때만. `dist/`는 Git 제외, 코드/고정 목록은 추적 가능. 검증: 기존 재개 테스트 7개 통과, 포터블 4개 통과(환경변수 `GGA_PORTABLE_NETWORK_TEST=1`). 실행파일의 실제 GitHub/HF 다운로드 SHA256, Python 없는 PATH, 한글 출력 경로, Range 재개, 완료 파일 재사용/누락 복구, STOP 유지 및 명시적 재개를 확인했다. 재현 전체 490GB를 두 번째로 다운로드한 것은 아니다.

## 최초 전수 검사·수정 완료, 추가 다운로드 자동 검사 중

**2026-12-07 11:17 UTC 최종 확인:** 요청 시점 스냅샷 **1,300파일 / 279,478,829,859바이트**의 전수 검사·수정·재검증이 모두 끝났다. `data/audit/completion_summary.initial.json`의 `snapshot_audit_and_repairs_complete=true`, pending/source_errors/unresolved_issues/archive_repair_errors/metadata_problems 모두 비어 있다. 보고서·목록·수정본 검증 결과의 `.initial` 사본을 보존했다. baseline pass1,283 / filtered17, 이미지 검사47,730,549항목(동일 바이트 캐시 재사용 포함), 모든 원본 바이트 SHA256 재계산 완료.

후처리 전체가 정상 종료된 뒤 **watcher가 새 완료 파일33개를 포함한1,333파일 스냅샷으로 이어서 검사 중**이다. 최신 진행은 `data/audit/report.json`, `watch_status.json`; 최초 완료 증거는 `.initial` 파일들이다. supervisor launcher **16756**은 계속 실행 중이고 실제 PID/명령은 `data/state/audit.pid`와 대조한다. collector도 계속 실행 중. 새 대기열까지 모두 끝났다고 말하지 않는다. Windows 로그인 바로가기2개가 새 프로젝트 폴더/숨김 실행/-Follow를 사용하는 것을 재확인했다.

최종 수정본 검증(11:17:30 UTC): GUI38,028쌍/JPEG3,597개/정확중복0/입력49,091과 제외11,063의 수량 대조 및 gzipSHA 확인, 수정ZIP3개/LFS407파일 참조, NPZ215마스크/유효전이2,623,646/문맥42,200, PNG9개/수정환경52파일/빈에셋2개 제외, 공식에셋62개 모두 통과. `data/curated/verification.json` 및 보존본 참조. 데이터 관련 테스트29개는 `scripts/run_audit_tests.py`로 실행하며 `code_tests.json`에 통과 기록. 별도 Python3.11의 LLM14테스트 및 training12테스트 통과, 브라우저3개는 미실행. 원본/게임 코드의 의미적 성공·런타임은 이번 데이터 검사로 보장하지 않는다.

`README.md`를 완료 상태로 갱신했다. 아래 내용은 작업 중 이력이며 최신 상태가 아니다. 다른 작업에서 들어온 training/submission 및 커밋을 보존한다. 이번 턴에서 git commit/push는 하지 않았다.

**10:55 UTC 최신:** baseline1,297/1,300완료, Ninja/Plunder/Fruitbot3개남음. supervisor16756→baseline2408대기 그대로. PC사용중이라 현재약6~10만화면/분/worker. 반드시끝까지확인. 검사중다른작업의커밋(bcb02d0 construct data/809f9d3 training toolkit)이들어와기존스크립트가추적상태로바뀌었으므로그변경을되돌리지말것. 새training테스트가추가되어전체discover를Python3.9로돌리면dataclass(slots)오류: collection/audit29테스트는통과(추가loader변경검사포함), 공식protocol기반테스트는Python3.11사용. LLM14테스트통과. training12통과/브라우저3skip.

새로발견한실제누락: `generalist-gaming-agent/assets/`가없어training score-reader4게임테스트실패. 공식ZIP의assets.sha256와repo해시목록62개가줄바꿈외완전히같음확인. **`restore_official_assets.py`로62파일22,425,119바이트복원,모두고정SHA256대조**했고training12통과로해결. 코드/게임실행안함. `data/audit/official_asset_restore.json`;새pipeline에복원단계추가(현재supervisor는옛코드라이번에는이미수동복원완료). `verify_curated.py`에62공식에셋재검증추가했으므로후처리실행후verification에반영될것.

로더 `curated_data.iter_records`도원본mtime/size/version현재성을다시확인해오래된catalog만으로변경파일을학습하지못하게했다. `test_training_loader_rejects_modified_source`통과. Atari batch1로메모리부담완화. `.initial`보존파일은fsync+atomicreplace하고completion_summary.initial을마지막으로게시한다. 최종README완료상태수정은아직하지않음. README가다른작업에서확장되었으므로해당전수검사문단만수정.

**10:05 UTC 최신:** baseline **1,290/1,300 완료, 10개 Procgen 남음, error0**. 이 턴은 끝내지 않고 전체 baseline 완료까지 계속 확인 중이다. baseline audit launcher2408/actual13352/4workers. 후처리 supervisor **16756**을 `run_audit_pipeline.py --wait-for-pid 2408 --follow`로 숨김 실행했고 `data/state/audit.pid`도16756으로 바꿨다. baseline 종료 후 모든 수정·검증·catalog를 다시 실행하고 watcher로 이어진다. supervisor는 마지막 summarize 추가 전 코드로 시작했지만 watcher의 시작 부분에서 summarize를 실행하므로 initial 최종결과가 생성된다. 중복 시작하지 말 것.

`summarize_audit.py`는 raw issue마다 실제 복구/제외 연결을 확인해 `data/audit/completion_summary.json`을 만든다. 09:42 실행에서 처리누락0, metadata문제0, 수정실패0이었으나 pending이 있어 complete=false. watcher는 baseline 완료 후 snapshot/report/catalog/validation_summary/verification/completion_summary의 **`.initial` 사본**을 보존한 뒤 신규 다운로드를 검사한다. `completion_summary.initial.json`을 마지막에 원자적으로 기록해 power-loss 후 미완료 보존 작업을 재실행한다. 최종 답변은 이 initial 범위(1,300파일279.479GB)와 이후 다운로드 검사를 구분할 것. 현재 README/형식분석은38,028쌍/3,597JPEG/137,528static행동으로 갱신했다. 테스트28개 통과; 그 이후 catalog 단위표기, 요약기, watcher 보존코드 추가(최종 compile/실행 확인 필요). requirements-audit-windows/linux.txt 패키지 버전도 저장.

진행 중 이미지 외 추가 작업은 거의 끝났다. baseline pending0을 기다린 뒤 pipeline 후처리 및 initial 완료보고서 확인, 새 오류 수정, README 상태완료로 갱신, 현재 다운로드/검사 지속 확인 후 사용자에게 정확한 범위를 설명한다. 근거없는 전체대기열 완료나 모든native→GGA변환 완료를 주장하지 않는다. 원본이미지decode는Pillow이며 환경의PNG/JPEG/WebP외 미디어는컨테이너무결성만 검사한다. 게임실행·행동의의미적정답판정은미실행.

**09:36 UTC 최신:** baseline 전수 검사는 여전히 실행 중이며 `data/state/audit.pid` launcher 2408, **4 workers**. 1,283/1,300 완료, Procgen 17개가 남아 있으므로 완료라고 말하지 않는다. 아래 08:36 기록은 과거다. 현재 코드에 `current_result`를 추가해 버전/size/mtime이 바뀐 파일은 기존 결과를 재사용하지 않는다. 기존 실행 워커에는 재시작 후 적용된다. 전체 테스트 28개 통과. PNG 빠른 디코더 실험은 이득이 작아 적용하지 않았고 Pillow 전체 디코딩을 유지한다.

최신 수정 수치: 공식 schema + static 검증 137,528행동, 성공 후보49,091, 정확중복11,063제외 후 **38,028쌍 / JPEG3,597개**. 오른쪽 클릭/단일 키956개 매핑 추가. Git LFS407파일 참조/수정ZIP3개. GameZone의 PNG9개 iCCP CRC만 복구(픽셀/프로필 불변, OpenCV 원본↔Pillow 수정 픽셀 동일), 수정 환경2개/52파일 materialize, 빈PNG2개 관련 환경 제외. `repair_png_profiles.py`, `data/audit/png_profile_repairs.json`. `verify_curated.py`로 모든 정제본/원본 대응/NPZ215마스크까지 재검증 완료. 유효SmallWorlds전이2,623,646,문맥42,200. `verify_metadata.py` 최신 실행은 SmallWorlds215/mini12tar90,066episodes/CoinRun1file 모두 문제0.

baseline 완료 후 반드시 supplement → metadata → catalog 갱신하고 최종 수치 확인. `watch_audit.py`는 아직 실행하지 않았다. baseline snapshot/report를 initial로 보존한 뒤 watcher 숨김 실행하여 baseline 이후 완료된 다운로드도 검증할 것. 로그인 바로가기는 이미 `Start-Audit.ps1 -Follow`. watcher는 매30초 완료파일 추가 확인, 새 파일 검증→보조검사→metadata→catalog. `audit_all` 오류 시 exit1, metadata 문제 시 exit1 처리 추가. 원본은 수정하지 않는다. Windows 원자적 JSON은 고유tmp+fsync+replace재시도 적용. 현재 수집기는 계속 실행 중이며 최신상태는 파일에서 확인할 것.

**08:36 UTC 갱신:** 대형 Atari 에피소드에서 6-worker 메모리 과다 사용을 확인해 **2 workers로 재개**했다. 파일 체크포인트는 보존했다. Atari 이미지는 에피소드 전체를 Python list/bytes로 복제하지 않고 Arrow scalar에서 하나씩 읽도록 바꿨고, 파일 종료 후 Arrow 메모리를 반환한다. pipeline 기본도 2 workers. 현재 PID는 다시 읽을 것(마지막 launcher 8640). 1,091/1,300파일 완료 시점에 원본 오류 0, filtered 8. 검증은 계속 진행 중. 아래 6 workers 언급은 이전 상태다. 테스트는 23개 통과. `verify_curated.py`로 38,014후보/3,590JPEG/3수정ZIP/407LFS 객체를 모두 재검증 완료했다.

현재 요청은 **"그래 전수 검증해 줘, 잘못된 건 올바르게 수정까지 해"**이다. 표본 검사만으로 끝내지 않는다. `data/audit/snapshot.json`에 요청 시점 완료 자료 **1,300파일 / 279,478,829,859바이트(공식 ZIP 포함)**를 고정했다. 이 스냅샷은 전체 대기열과 다르다. `data/audit/report.json`의 pending=0을 확인하기 전 전수 완료라고 말하지 않는다. 수집기는 별도로 계속 실행 중이라 이후 완료된 파일은 `--refresh`로 추가 검사할 수 있다.

`scripts/audit_all.py`를 숨김 백그라운드 **6 workers**로 실행 중. PID는 `data/state/audit.pid`(venv launcher와 실제 자식 Python 구분), stdout/stderr는 `data/state/audit.*.log`, 활성 파일은 `data/audit/active/*.json`. 2 workers로 시작했다가 파일별 체크포인트를 보존한 채 6개로 재시작했다. 모든 파일 SHA256 재계산, 모든 Parquet/Arrow 레코드, NPZ 전체 RGB 바이트/배열, tar 전체 멤버/PNG decode, ZIP CRC/이미지, JSON/JSONL 전체 구문을 검사한다. 원본 게임 코드는 실행하지 않는다. 이미지 캐시는 동일 바이트 재디코딩만 생략한다. 파일 단위 중단 재개이며 미완료 파일은 다시 검사한다.

**이미 수정 완료:** GitHub 256 ZIP의 LFS 참조를 추가 전수 검사해 kenamick/game-off-2017 49개 + Lunavael-Studios/IONFALL 358개 **총 407 LFS 객체**를 고정 커밋 URL/원본 SHA256/크기로 복구했다. Rayne/js13k-lost-robot의 Windows 불가 콜론 파일명 1개도 수정. 원본 유지, `data/curated/github/`에 수정 ZIP 3개, 전체 CRC 통과. `data/audit/archive_repairs.json`에 매핑/해시, 오류 없음. 실행 스크립트 `scripts/repair_archives.py`.

MiniWoB 공식 검증은 이제 `protocol.validate`의 **schema + Inputs.check_static**까지 수행했다. pinned inputs.py SHA256 `dbb7b98e59107dab2b88866ba908f5c2c373f569f868af665c114da1ada85db2`. 136,572 후보 전부 통과, 잘못된 입력 경계 사례 10개 거절. 실제 브라우저/유지 상태 검증은 아니다. `scripts/curate_miniwob.py`가 성공 후보 49,075개 전부를 점검해 정확중복 **11,061개 제외 / 38,014개 유지 / 이미지 실패 0**. 원본 PNG 3,590개를 RGB JPEG 품질95/원래 해상도로 변환하고 재디코딩, `data/curated/miniwob/records.jsonl.gz`, `validation.json`, `excluded.jsonl.gz` 생성 완료. 중복 키는 PNG SHA + task + goal + mapped action. source_defined split 유지하며 공식 시연으로 표시하지 않는다.

Small Worlds action=255는 오류가 아닌 terminal sentinel: 원본 보존, `data/audit/masks/<file-id>.npz`에 valid_transition mask로 terminal/cross-episode 구간 제외. BabyAI pickup-dist에서 빈 에피소드 5,360개 발견해 overlay에서 제외했다. 초기 워커는 trajectory_length_mismatch로 기록했으므로 **audit 완료 후 `scripts/audit_supplement.py`를 실행**해 전 필드 길이0인 경우 empty_episode로 정확히 분류한다. 이 스크립트는 Captions 전체 텍스트 필드/SFT assistant target도 추가 검사하고 report를 갱신한다.

CoinRun ArrayRecord는 Windows 패키지 미지원으로 기존 Ubuntu WSL 사용. 프로젝트 안 `.venv-audit-linux`에 array-record0.10.0, numpy2.5.5 설치. `audit_arrayrecord.py`는 허용한 NumPy 데이터 생성자만 복원하는 제한 unpickler 사용(임의 코드 실행 금지). 실제 첫 파일 100에피소드/14,493프레임 전수 검사 통과. Windows `.venv`에는 Pillow11.3.0/msgpack1.1.2 추가. 데이터/가상환경 gitignore 유지.

`scripts/curated_data.py`는 행별 수정/제외 overlay를 실제 적용하는 로더이며, 미검증/error 파일 및 요청 split과 다른 파일은 거부한다. `scripts/build_audit_catalog.py`는 `data/curated/catalog.jsonl` 및 validation_summary.json 작성. 같은 파일 SHA가 train/eval에 중복되면 eval 쪽 우선 보존, train 복제 제외. 중복 검사 범위는 전체 파일 동일성 및 MiniWoB 후보 동일성이지 모든 소스의 의미적/근사 중복이 아니다. 다른 소스 정수 행동을 GGA 키보드로 임의 매핑하지 않는다. native 형식 검증을 GGA 호환 완료로 표현하지 않는다.

남은 일: (1) snapshot 전수 작업 종료를 계속 확인, 오류가 있으면 실제 원인을 보고 수정/재검사 (2) audit_supplement 실행 (3) build_audit_catalog 재실행 (4) 수정본/로더/내보낸 모든 레코드 검증과 최종 보고. 최근 테스트 22개 통과. 추가 코드 변경 후 관련 테스트만 재실행. 원본 삭제 금지, 별도 normalized/overlay 사용. `data/state/backups/before_full_audit/`에 manifest/이전 MiniWoB DB 백업.

Windows 로그인 `GGA Data Audit.lnk` → `Start-Audit.ps1` → `run_audit_pipeline.py`로 이어서 검사/수정. 현재는 개별 audit 프로세스가 돌고 있으므로 중복 실행하지 않는다. pipeline은 audit → supplement → archive repair → official static validation → MiniWoB curation → catalog 순서다. 최신 상태/숫자는 파일에서 읽는다. 아직 전수 작업은 완료되지 않았다.

## 최신: 6차 확대와 공식 원본 검사 (2026-12-07)

사용자가 공식 ZIP을 `data/official/generalist-gaming-agent.zip`에 넣었다. 인증 요청을 반복하지 않는다. 원본 371,519,427바이트 / 725 ZIP 항목, 전체 CRC 통과, API 1.3, 공개 게임 4개 확인. SHA256 `4389ccac9f11cadcd38c4a4cfd1fd742e86c602c0cd0381c607087a9e32301bb`. 자세한 인자/시간/화면 규약은 `research/GGA_FORMAT_ANALYSIS.md`.

현재 config: **495 GB / 최소 여유 50 GB / workers 4**, 총 **5,284파일 / 489,977,862,940바이트**, GitHub 256 + HF 12. 아래의 이전 설정은 과거 기록이다. 6차 추가는 40파일 / 26,664,749,989바이트: gavinlaw/miniwob-qwen3vl4b-rollouts 36파일 8,377,630,500바이트와 saital/browser-agent-phase1-sft-action-only 2파일 14,234,795바이트 저장 완료, Procgen bossfight/caveflyer train-00002 2파일 18,272,884,694바이트 수집 중. 최신 상태를 조회해 수치를 갱신한다. 기존 Procgen 34파일은 patterns 목록으로 모두 유지했다.

MiniWoB 전체 12tar 인덱스 `data/processed/miniwob/index.sqlite3`: 130과제, 90,066에피소드, 453,134행동. 원본 스크린샷 누락 248,886행동, 정렬 미검증 26,719행동, 실행 오류 1,566행동 등을 보존/분리한다. 공식 스키마 통과 클릭·이동 136,572개, 이 중 성공 에피소드 후보 49,075개. `successful_schema_candidates` SQLite view와 동일 이름 JSONL.gz가 있고 tar 내부 이미지 경로/해시를 참조한다. PNG 헤더만 확인, 전체 이미지 디코딩·실제 게임 실행·시각 중복 제거·학습 split 생성은 미수행. provider success 및 source_defined split 유지. 성공과 공식 게임 호환을 혼동하지 않는다.

`python scripts/index_miniwob.py`는 샤드별 트랜잭션과 SHA로 이어서 인덱싱한다. 일부 goal은 dict라 JSON 텍스트로 보존한다. tar member 사전을 먼저 만들어 이미지 조회의 O(n²) 병목을 피했다. 다음 `py -3.11 scripts/validate_official_actions.py`로 해시를 고정한 검토 완료 protocol/lockstep만 로드하여 공식 check_action과 후보 내보내기를 재실행한다. 공식 dataclass(slots=True) 때문에 Python 3.10+가 필요하다. 게임·브라우저 입력·서버는 실행하지 않는다. check_action은 schema 검사이며 Inputs.check_static/runtime 검증과 다르다. 순서대로 실행한 뒤 `.venv/Scripts/python.exe scripts/report_expansion6.py`로 집계한다.

원본 정적 검사: `python scripts/inspect_official.py`, 도구 스키마 `data/state/official_tools_schema.json`, 후보 검증 `official_action_validation.json`, 전체 집계 `expansion6_report.json`. 15개 복구/선택/좌표 테스트 통과. 이전 5,244개 ID 및 이전 완료 1,258파일 manifest 해시/실물 크기 보존 확인(전체 재해시 아님). 백업 `data/state/backups/before_expansion6_20261207_164659`.

수집기 PID는 `launcher.pid`에서 확인하고 실제 command line과 대조한다. 숨김 백그라운드와 LG 로그인 바로가기의 자동 재개를 유지했다. 모든 명령은 새 프로젝트 루트를 workdir로 지정한다. 예측 잔여 여유 약 55 GB이므로 다음 대규모 확대 전 남은 전체 대기열을 포함해 디스크 공간을 계산한다.

## 이후 작업 폴더 지정 (사용자 지시)

모든 후속 프로젝트 작업은 `D:\files\github\Generalist-Gaming-Agent`에서 수행한다. `AGENTS.md`에 명시했고 이전 폴더에는 초기 cwd가 남아 있는 채팅을 위한 경로 안내용 `AGENTS.md`만 두었다. 각 shell 호출에 새 경로를 workdir로 명시한다. 앱 프로젝트 등록은 아직 이전 경로를 가리키며 앱 화면 캡처가 두 번 시간 초과되어 이번 설정 변경에서 UI 연결까지 갱신하지는 못했다. 프로젝트 파일·수집기·자동 로그인 재개는 새 경로를 사용한다.

## 프로젝트 이동 (2026-12-07)

현재 프로젝트 루트는 **`D:\files\github\Generalist-Gaming-Agent`**다. 이전 `gaimu_agento`의 모든 파일을 같은 드라이브 안에서 이동했으며 이동 직후 **5,322개 파일 / 228,814,211,692바이트**의 경로와 크기가 모두 일치함을 확인했다(전체 재해시는 아님). 이동 목록은 `data/state/relocation_inventory.json`. 대상 저장소의 기존 `.git`과 LICENSE는 유지했고 기존 README는 `README.repository-original.md`에 보존했다.

Windows 로그인 바로가기, 가상환경 활성화/실행 스크립트, 백업 위치 포인터, 게임 소스 인덱스 경로를 갱신했다. 과거 보고서/로그 안의 이전 경로는 역사적 기록이며 실제 파일은 현재 루트 아래 같은 상대 경로에 있다. 수집기를 정지한 뒤 이동했으므로 `.part`와 SQLite 상태가 함께 보존된다. 이후 작업과 명령은 반드시 현재 루트에서 수행한다.

## 다섯 번째 확장: 현재 상태 (2026-12-07)

5차 완료 확인(06:42 UTC): 신규 GitHub **183 ZIP**과 ARACHNID **6파일**, 총 **189파일 / 114,739,616바이트 전부 저장 완료**. 전체 대기열 확정 크기 **463,313,112,951바이트**. 기존 완료 970파일의 manifest 해시와 파일 크기 보존 확인. ARACHNID **2,831행 전부 파싱**, 정확히 동일한 행 중복 없음, 상태/다음 상태 JSON·유한 보상·종료 bool 검증. 실제 action 값은 down/left/none/right/up, terminal 1개. 원본 제공자의 인간 플레이 주장은 별도 검증하지 않았다. 게임 소스 인덱스 **2,309후보 / 2,119고유 파일 해시**이며 실제 게임 개수가 아니다. 신규 183 ZIP의 커밋·MIT·완료 상태도 선정 목록과 대조 완료. 06:42:45 UTC 기준 기존 전송 오류의 재시도 상태도 해소됐고 수집기 running, 동시 4파일 유지. 로그인 자동 재개 바로가기 존재 및 STOP 없음 확인.

사용자의 "더더" 요청으로 MIT 라이선스를 검증한 GitHub 게임 저장소 **183개**와 `webxos/arachnid_RL` **6파일**을 추가했다. 총 **5,244파일 / GitHub 256개 저장소 + HF 10개 데이터셋**. 아래 1~4차 수치는 과거 이력이다. 상한 465 GB, 최소 여유 80 GB, 동시 4개 유지. 새 저장소 후보 185개 중 2개는 예상 MIT 원문을 확인하지 못해 제외했다. 목록/사유는 `research/expansion5_verified.json`.

ARACHNID는 제공자가 인간 플레이에서 수집했다고 설명한 상태·행동·보상·다음 상태·종료 신호 JSONL이다. 이미지 시연이 아니며 `human_reported_symbolic_game_transitions`로 분류한다. 6파일은 train.jsonl, 게임 HTML, README, LICENSE 및 메타데이터 2개. 중복 형식 CSV는 제외했다. 게임 HTML과 다운로드한 코드의 실행은 하지 않는다. `data/train.jsonl`처럼 파일명에 하이픈이 없는 split도 보존하도록 infer_split을 수정했고 기존 12개 복구/선택 테스트 통과.

백업 위치는 `data/state/expansion5_backup.txt`에 저장. SQLite online backup 사용. `python scripts/report_expansion5.py`는 기존 ID/완료 파일 보존, 새 다운로드 수, 디스크 예상 여유, ARACHNID JSONL 전체 구조 검사를 수행하고 `data/state/expansion5_report.json`에 저장한다. 진행 수치는 `status.json`에서 확인. 전체 용량은 신규 ZIP 완료 후 확정한다. GitHub ZIP은 환경 코드이며 시연 데이터로 세지 않는다. 실행 가능 여부 미검증.

다운로더는 숨김 백그라운드에서 기존 대기열과 새 자료를 이어받는다. 로그인 자동 재개 유지. PID는 `launcher.pid`; STOP은 사용자 중단 요청 시 유지한다. 코드 소스 중복 후보는 `python scripts/inventory.py`로 인덱스화하며 후보 수를 실제 게임 수로 표현하지 않는다.

## 네 번째 확장: 현재 상태 (2026-12-07)

4차 최종 확인(06:00 UTC): 신규 GitHub 48 ZIP + BabyAI 326 Parquet **총 374파일 모두 다운로드 완료**, 추가 2,426,615,078바이트. BabyAI 전체 footer와 행동 배열 길이 집계 결과 **3,720,000 에피소드 행 / 122,924,780 행동 단계**이며 중복 제거 전 원본 기록 수다. 39종 과제 모두 최대 4에피소드의 지시문·관측·행동·보상 길이 표본 검사 통과. 결과 `data/state/babyai_validation.json`. 원본 SHA256 대조는 다운로더가 수행했다. 게임 코드 인덱스는 1,933후보/1,747고유 소스 해시(게임 개수 아님). 전체 수집기는 오류 없이 기존 대기열을 계속 처리 중이다.

사용자의 "더 수집해 더" 요청으로 BabyAI 39종 과제의 train 326파일(2,391,725,839바이트)과 MIT 라이선스를 검증한 GitHub 저장소 48개를 추가했다. 현재 총 5,055파일 / 463.198 GB, GitHub 73개 + HF 9개. 아래 1~3차 기록의 용량과 저장소 수는 과거 이력이다. 상한 465 GB, 여유 80 GB 유지. 기존 대기열까지 고려한 추가 가능 공간이 약 4 GB뿐이라 작은 게임 환경과 BabyAI를 우선 선정했다.

BabyAI는 이미지가 아니라 지시문, 상징 관측, 이산 행동, 보상이며 `expert_symbolic_instruction_action_trajectories`로 구별한다. JAT config는 patterns로 Atari/BabyAI train만 선택한다. 기존 Atari 152파일이 모두 유지됨을 확인했다. 기존 완료 562파일의 manifest SHA256과 실물 크기 보존 확인(전체 파일 재해시는 아님). `data/state/backups/before_expansion4_20261207_145039`에 SQLite online backup과 이전 설정 보관.

GitHub 신규 48개 ZIP은 모두 다운로드 완료했다. 검증 정보는 `research/expansion4_verified.json`, 각 소스 라이선스와 고정 커밋은 provenance에 저장. 검증된 revision을 config에서 지정할 수 있게 했고 40자리 Git SHA만 허용한다. `purpose_by_prefix`로 혼합 데이터셋의 도메인 용도를 분리한다. 12개 기존 복구/선택 테스트 통과, 실제 pinned JAT tree로 선택 확대가 추가적이며 test를 포함하지 않는지 확인했다.

`python scripts/report_expansion4.py`는 당시 보존·용량 현황을 갱신하고 `.venv/Scripts/python.exe scripts/inspect_babyai.py`는 완료 BabyAI 파일의 footer 및 과제당 최대 4에피소드를 검사한다. 해시는 다운로더에서 원본 SHA256과 대조하며 표본 검사기는 manifest 결과를 확인한다. `python scripts/inventory.py`로 코드 후보 인덱스를 갱신한다. 후보 파일 수는 게임 수가 아니며 게임 실행은 미검증. 다운로드 데이터의 코드를 실행하지 않았다.

수집기는 숨김 백그라운드 실행 중이고 로그인 자동 재개 바로가기 유지. 최신 PID/status는 `data/state/launcher.pid`, `status.json` 확인. 사용자 수동 중단 요청은 존중한다.

## 최신 상태: 3차 추가 수집 (2026-12-07)

사용자가 다시 "더 많은 데이터를 수집해 줘"라고 요청해 총 **4,681파일 / 약 460 GB**, GitHub **25개 저장소** + Hugging Face **9개 데이터셋**으로 확장했다. 상한 **465 GB**, 최소 디스크 여유 **80 GB**, 동시 다운로드 **4개**. 아래 1·2차 기록의 380 GB/17개 저장소 수치는 이력이며 현재 설정은 `config/sources.json`이다.

이번 추가: GameplayCaptions 66.66 GB(화면·모델 생성 설명, 원본 validation split 유지), Gameplay_Images 2.69 GB(10개 게임 이미지 분류), Gameplay-Walkthrough-QA train 0.85 GB(bad_jsons 제외, 영상 자체 미다운로드), competitive-game-dataset 7.54 GB(체스/커넥트포/틱택토의 텍스트 행동·평가), playable-05 약 3.3 MB(게임 코드 예제). 모두 기존 화면-행동 시연과 `purpose`를 구분한다.

GitHub 추가 8개: sausi-7/games, mashukui/web-games, Rysm/html-minigames, lemonade-sdk/playable-data, iamkun/tower_game, dmcinnes/HTML5-Asteroids, lance-ying/aigamestore, kunjgit/GameZone. 라이선스 원문과 리비전 보존. 개별 ZIP 다운로드 제한은 3 GB로 올렸고, 전체 용량 예약에도 같은 값을 적용한다. GameZone은 큰 저장소라 다운로드/ZIP 검사에 시간이 걸린다.

12개 복구·선택 테스트 통과. HF의 한 항목 라이선스 리스트를 처리하되 복수 라이선스는 자동 승인하지 않는다. 새 파일의 validation/test split을 파일명에서도 인식해 보존한다. `data/state/backups/before_expansion3_20261207_143915/`에 확대 전 DB와 설정 백업. 보존 검증은 `data/state/expansion3_report.json`.

새 보조 데이터 표본 검사: `.venv/Scripts/python.exe scripts/inspect_expansion.py`. 결과는 `data/state/expansion3_sample_validation.json`. JSONL 222행 전체 구문 확인, 다른 형식은 첫 완료 샤드의 스키마와 최대 4행 표본 검사다. 코드 데이터는 실행하지 않는다. 이미지 중복 제거/모델 품질 필터링/학습 형식 변환은 미수행.

기존 Procgen miner 3.19 GB 샤드 다운로드 및 원본 SHA256 검증, 실제 8행 내용 검증도 이번 턴에 완료했다(`sample_validation.json`). 최신 진행은 항상 `status.json`에서 확인하고, 완료 용량과 `.part` 포함 용량을 구분한다. 자동 로그인 재개 유지. 사용자 중단 표시 STOP은 존중한다.

3차 인계 직전 GitHub 25개 ZIP **전부 완료**(GameZone 포함). 신규 HF 5종 모두 첫 완료 파일 내용 표본 검사 통과. Q&A 표본 JSON 4/4 파싱 성공, Playable JSONL 222행 전체 파싱. 환경 인덱스 1,797개 후보 파일/1,612개 고유 소스 해시이며 실제 게임 수는 아니다. 확정 대기열 용량과 보존 검증은 `expansion3_report.json`을 따른다. 수집기는 백그라운드에서 계속 작동 중이다.

## 1·2차 수집 이력과 운영 참고

사용자 요청: Kaggle Generalist Gaming Agent를 위해 GitHub 등에서 대량 공개 데이터를 모으고, 컴퓨터가 꺼져도 저장된 상태로 계속할 것.

현재 작업은 `scripts/collect.py`와 `config/sources.json`에 구현돼 있다. 먼저 `python scripts/collect.py status`와 `data/state/status.json`의 시각을 확인한다. 다운로드 프로세스는 `data/state/launcher.pid`를 참고한다. 새 다운로드를 무작정 만들거나 완료 파일을 삭제하지 않는다.

추가 요청 "훨씬 많은 데이터를 추가해 줘"에 따라 대기열을 **4,495파일 / 약 380.4 GB**로 확대했다. JAT Atari train 57게임 152파일(60.17 GB) 전체, EpicPinkPenguin/procgen 16게임 train 34파일(278.91 GB), p-doom/coinrun-dataset train 및 메타데이터 3,858파일(39.99 GB), Small Worlds 434파일(0.98 GB), GitHub ZIP 17개. CoinRun은 무작위 정책 기록으로 전문가 시연과 구별한다. GitHub 중 p-doom/jasmine은 포맷 로더 참고 코드다. 공식 대회 원본 데이터는 별도로 다운로드하지 않았다.

상한 400 GB, 최소 여유 80 GB, 동시 4파일. 소스 설정 fingerprint가 달라지면 고정 리비전 파일 목록에서 추가 선택한다. 완료 파일을 재다운로드하거나 최신 리비전으로 바꾸지 않는다. 확대 전 DB 백업은 `data/state/backups/before_expansion_20261207_133528/`에 보관했다. 기존 완료 기록 480개 해시 유지 검증 완료.

중단 상태는 `data/state/STOP`. 사용자가 중단했다면 임의로 삭제하지 않는다. 재개 지시를 받으면 `scripts/Start-Collector.ps1 -Resume`. Windows 로그인 시 자동 재개 바로가기를 설치했다. Codex가 닫혀도 Python 백그라운드 프로세스는 별도로 실행된다. 전원이 꺼져 있는 동안은 실행되지 않는다.

수집 종료 후 필요한 후속 작업: 완료/실패 수 확인, NPZ/Parquet 내용 검증과 정확한 에피소드·프레임 통계, 게임 환경 실행 검증, 대회 동작 스키마에 맞춘 변환. 게임 ZIP을 전문가 시연으로 잘못 집계하지 말 것. 검증/test 데이터의 학습 혼합 금지. 라이선스/출처/리비전은 `data/provenance/`에서 유지한다.

검증 완료: 로컬 HTTP 복구 테스트 5개 통과. 실제 수집 프로세스를 강제 종료한 후 동일 시작 스크립트로 재실행, Atari Alien 샤드를 HTTP 206으로 33,554,432바이트부터 이어받아 430,902,882바이트 완성 및 원본 SHA256 일치 확인. 증거 `data/state/restart_test.json`.

확대 이후 검증 총 10개 통과. 기존 Python의 GitHub codeload 인증서 체인 오류를 해결하기 위해 GitHub ZIP에 한해 Windows Schannel curl을 사용한다. TLS 검증 유지. 완성된 ZIP `.part`가 있으면 CRC를 검증해 네트워크 요청 없이 완료 처리한다. HF는 기존 urllib + SHA256 경로 유지.

확대 요청 마무리 시점: GitHub 17개 저장소 전부 완료. 새 CoinRun metadata/README/첫 ArrayRecord 샤드 완료 및 SHA 검증. Procgen 대형 샤드 4개 동시 다운로드 중. 최소 샤드도 약 3.19 GB여서 완료 파일 수가 한동안 그대로일 수 있으므로 `downloaded_bytes`와 각 active.bytes도 확인할 것. Procgen miner 두 번째 train shard의 원격 Parquet footer를 범위 요청으로 읽어 1,800,000행과 관측/행동/보상/종료 필드 확인; 이는 전체 샤드 내용·해시 검증 완료를 뜻하지 않는다. `data/state/procgen_footer_validation.json` 참고. 해당 샤드가 완료되면 `.venv/Scripts/python.exe scripts/inspect_samples.py`로 8행 실제 내용 표본 검증 가능.

환경 인덱스는 후보 소스 742개/중복 제거 소스 해시 638개. 프레임워크·미니 작업과 변형도 포함되며 638개 서로 다른 검증 완료 게임을 의미하지 않는다. 자동 로그인 재개 바로가기 유지. 수집은 약 380.395 GB까지 백그라운드로 계속 진행한다.

샘플 내용 검증: Small Worlds 첫 train shard 200에피소드/13,962프레임. Atari Breakout shard 32에피소드/430,710개 행동·보상 step. `data/state/sample_validation.json` 참고. 이는 전체 데이터 통계가 아니다. `.venv`에 numpy 2.0.2, pyarrow 21.0.0 설치됨: `.venv/Scripts/python.exe scripts/inspect_samples.py`로 재검증 가능. 다운로드 수집기는 시스템 Python 표준 라이브러리만 사용한다.

수집 중 상태로 사용자에게 인계했다. 마지막 숫자 대신 반드시 상태 파일의 최신 수치를 조회할 것. 시작 프로그램 바로가기 확인 완료. 전원 복구 후 LG 로그인 시 재개하며, 사용자에게 추가 로그인/승인/토큰을 요청할 필요는 없다.
