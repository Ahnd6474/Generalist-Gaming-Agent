# 전체 게임 생성·학습·실플레이 분석

최신 데이터는 [UI 교정·독립 게임 성공 시연](ui_expansion_round.md)의 `.tools/ui-expansion-training-v1.zip`이다. `kaggle/ui_expansion_learning.ipynb`에서 ZIP 또는 펼친 폴더를 연결하면 실행38종·학습37종·SFT2,940행·검증772행의 확장 설정을 사용한다. `find_ui` 교정, Painter v3 전체 화면, Tower 준비 대기와 Diegeist·Phaser 판독기·성공 시연이 포함돼 있다. 실제 Qwen3-VL-4B-Thinking/정책1110에서 시작한 두 GPU 실행의 SFT·전후 평가를 완료했다.

후속 [Kaggle 배포·실행](ui_expansion_kaggle.md)은 각각SFT556step와 전후76판 평가를 완료했다. 일부 점수 개선과 시작 성공률 퇴행이 함께 있어, 비교 결과로 정책1110을 선택한 [분기 교정 SFT](branch_sft_round.md)를 연결했다. 새 학습 시드의 후보4~6개 비교·기존 성공 시연 복습·새 평가 시드의38게임 전후 비교를 사용하며 PPO는 실행하지 않는다.

[모델 후보·도구 행동열 교정](model_tool_branch_sft.md)은 규칙 후보 풀 대신 같은 모델이 기능별 대안을 생성하고, 직접 입력 기준안과 두 대응 시드로 비교한다. 관찰→실험→검증→기억→실제 입력 확인까지 연결된 자료를 추가 품질 조건으로 요구한다. 수집 전용 순서 안내는 SFT 입력과 실제 평가에서 제거하며,8종 집중 수집·37종 복습·38종 평가를 사용한다. 새 Qwen 수집·학습·성능 개선은 GPU 실행 결과로 구분해 보고한다.

현재는 [기록별 재생 예산 교정](model_tool_replay_repair.md) 실행이다. 이전 모델 수집131행을 보존하고, 빈 목록 조회1행을 제외한130행과 사실 궤적32판을 재사용한다. 공개 remaining_s가85초인 기록은 원래85초로 재생해 새105초 설정과의 불일치를 해결한다. 최신 상태는 `.tools/model-tool-replay-v1/round-state.json`을 확인한다.

이전 데이터는 [성공 시연·장르 확장](genre_collection_round.md)의 `.tools/genre-training-v1.zip`이다. 시연이 없던10개와 추가6개에서 native 검증 자료를 수집하고, 기존 자료와 합쳐35종SFT2,682행·검증577행을 준비했다. 실행 환경은36개이며 Cavebots는 평가 전용이다. 이 확장 묶음에는 별도35종 설정 템플릿을 사용한다.

[게임 다양성 확장](data_diversity.md): 별도 묶음에서 실행 환경14개를 추가하고, 새4종의 native 검증 시연140행·검증32행을 수집했다. 기존 시연과 합친 SFT는19종1,854행이다. 기본 노트북의15종 설정은 그대로이며, 확장 데이터에는 통합 묶음의 별도 설정을 적용해야 한다. GPU 학습은 시작하지 않았다.

[수집 최적화·기록 재사용](collection_reuse.md)은 과거 학습 기록에서 SFT284개·검증85개·우열81쌍을 준비한다. 공개 교사 SFT 수집의 조기 선별·검증 결과 캐시·후속 시연 보존과 Dataset SHA 기반 수집 생략을 지원한다. 새 GPU 학습은 실행하지 않았다.

[공개 객체 기반 교정 SFT+PPO](grounded_learning.md)는 고유 학습282개·검증85개로 SFT166단계, 새 PPO18응답/6optimizer step, 실제32판 비교를 완료했다. SFT는 기존 그룹 PPO보다 Memory·Maze·2048에서 개선됐지만 Target 시작 성공은1/2로 퇴행했다. 추가 PPO의 이득은 없어서 정책1110(SFT)을 권장하며 정책1111(PPO)도 보존한다. 주간 GPU 잔여량에 맞춘 `kaggle/grounded_budget_pipeline.ipynb`는 기존 자료·비교군을 재사용해 약66분 만에 종료했고 두 체크포인트 SHA 검증을 통과했다.

[분기 학습 파일럿](branch_learning.md)은 별도 `kaggle/branch_learning_pipeline.ipynb`에서 실행한다. 실제 정책944를 초기화하고 reference258·KL 제어를 유지하며, 실제 궤적의 후보4~6개 비교·Monte Carlo advantage PPO·강제 대안 교정 SFT를 분리한다. [첫24판 비교](branch_learning_results.md)는 개선이 없었고, 유효 PPO 응답1개·2step 및 교정 정답0개로 학습 신호 부족을 확인했다. 기존 전체 게임 workflow와 원본 checkpoint는 유지한다.

앞선 고정 평가: 정책944 가중치를 고정한 [Memory·Target 교정 비교](context_trace_results.md)를 완료했다. 문맥·형식 오류는 최종4판 모두0회였지만 Memory0·0점이 남았다. 이 평가에서는 학습하지 않았으며, 이후의 짧은 분기 학습은 위 별도 파일럿에서 진행한다. 아래는 전체 workflow의 기능 설명이다.

주 실행 파일은 `kaggle/game_learning_pipeline.ipynb`다. 기본 모델 설정은 로컬 Qwen3.5-4B이며 인터넷 OFF·RTX Pro6000을 사용한다. 기존 Kaggle `GGA V1`은 실제로 Qwen3-VL-4B-Thinking을 학습했으므로, 정책258 재평가에는 동일 모델을 유지한다. [실제 배포 기록](kaggle_gga_v1.md). 사용자가 준비한 Python 환경을 사용하며 노트북에서 패키지·모델·브라우저를 다운로드하지 않는다.

현재 Kaggle 버전4의 [11시간 SFT+PPO 구성](long_training.md)은 실제 정책258에서 초기화한다. v4는 JSON 제약 생성의 확률을 old/current/reference에서 같은 마스크로 재계산하며, SFT와 실제 플레이 PPO·고정 reference258·주기 평가·체크포인트 보존을 연결했다. 이전 v3의 평가 전용 제약과 구분한다.

모델용 실행 환경은 [게임 에이전트 하네스](agent_harness.md)다. 역할·응답 계약·현재 사용 가능한 도구의 타입/용도를 프롬프트로 제공하고, 입력과 보조 도구 모두 tool/name/args로 요청한다. help와 실제 이미지 crop, 기억·입력·추적·관측 도구, 하위 에이전트 호출/복귀를 같은 실행 루프로 제공한다. SFT의 검증된 기존 정답도 같은 프롬프트·호출 문법으로 변환하며 원본 manifest는 유지한다.

현재 기본 경로는 wheel 직접 연결이다. `python -m scripts.prepare_kaggle_bnb_wheel`로 검증된 Linux x86-64 파일을 `.tools/kaggle-offline-wheels/`에 준비한다. `bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl`(50,225,216바이트)을 Kaggle Dataset으로 올려 Input에 연결한다. 노트북의 `INSTALL_BNB_WHEEL_FROM_INPUT=True`는 해당 파일을 자동 탐색하고, 고정 SHA256과 기존 Torch·NumPy·packaging 조건을 확인한 뒤 현재 Python에 `--no-index --no-deps`로 이 wheel만 설치한다. 동일 버전이 이미 설치돼 있으면 건너뛴다. 기존 bitsandbytes를 import한 상태라면 교체 전에 커널을 재시작한다. 인터넷 다운로드나 다른 패키지의 변경은 없다. 이 설치 파일에는 모델·Chromium·다른 Python 패키지를 포함하지 않는다. 파일 검증을 완료했지만 실제 Linux GPU에서 설치·NF4 실행은 아직 검증하지 않았다.

의존성 검사는 현재 커널의 Python 경로·버전과 누락 패키지 전체를 표시한다. `bitsandbytes` 등이 없으면 Linux wheel Dataset을 연결하고 `INSTALL_MISSING_DEPENDENCIES=True`로 실행할 수 있다. `WHEEL_DIRS=[]`는 `/kaggle/input` 아래 wheel 폴더를 자동 탐색한다. 설치는 현재 커널의 `sys.executable -m pip --no-index --only-binary=:all:`로만 실행하며 기존 torch/torchvision/torchaudio 버전을 제약 파일에 고정한다. 패키지의 하위 의존성도 로컬에 있어야 한다. 설치가 끝나면 커널을 재시작하고 처음부터 실행한다. Python 3.13에서는 호환 Linux wheel을 준비해야 하며, wheel 미발견은 곧 Python 비호환을 뜻하지 않는다.

Kaggle Dependency Manager를 사용한다면 별도 wheel Dataset은 필수가 아니다. Dependency installation code에 `pip install bitsandbytes==0.51.0`을 포함하고 의존성 생성·설치 로그를 확인한다. 이 버전은 PyTorch 2.6 이상을 요구한다. 기존 0.49.2 고정값은 최신 Transformers의 Params4bit 추가 인자 처리와 맞추기 위해 갱신했다. 이 변경은 설치 누락의 원인이 확정됐다는 뜻이 아니며, 실제 Kaggle NF4 로드·학습 호환성은 아직 검증하지 않았다.

## Playwright 직접 연결

Kaggle 업로드 후 내부 chrome-headless-shell-linux64.zip이 사라지고 폴더로 풀릴 수 있어 원본 ZIP의 존재만 요구하지 않는다. 새 노트북은 기존 Input을 유지한 채 브라우저 실행 파일과 모든 리소스(Chromium287개, FFmpeg2개)를 고정된 파일별 크기·SHA로 검사한다. 추가 디렉터리 또는 공통 최상위 디렉터리가 제거된 구조도 지원한다. 검증된 자료만 working의 정규 캐시 구조로 복사하고 원본 Input은 변경하지 않는다. 실제 ZIP 손상·리소스 누락·해시 불일치는 상세 경로와 함께 중단한다. 검사 생략으로 해결하지 않는다. 노트북 교체 후에는 이전 playwright_offline 모듈이 남지 않도록 커널을 재시작한다.

새로 업로드할 경우 scripts.prepare_kaggle_playwright가 만드는 playwright-offline-flat.zip을 사용한다. 이 파일은 바깥 ZIP 안에 브라우저 ZIP을 중첩하지 않고 브라우저 파일을 직접 포함한다. 이전189MB ZIP도 새 로더에서 지원하므로 이미 올린 자료를 교체할 필요는 없다.

`playwright`도 설치되지 않은 Kaggle Python3.13 환경을 위해 `.tools/kaggle-playwright-offline/playwright-offline.zip`을 추가로 준비했다. `python -m scripts.prepare_kaggle_playwright`로 같은 고정 파일을 다시 준비할 수 있다. Playwright1.65.3 Linux wheel, greenlet3.5.0 CPython3.13 Linux wheel, Chromium Headless Shell1255, FFmpeg1013을 포함하며 CUDA/Torch 패키지는 포함하지 않는다. ZIP 또는 풀린 폴더를 Input에 연결하면 `PREPARE_PLAYWRIGHT_FROM_INPUT=True`가 SHA 검증, 필요한 두 Python 패키지의 --no-index --no-deps 설치, 브라우저 압축 해제와 실행 권한 복원, PLAYWRIGHT_BROWSERS_PATH 설정을 수행한다. 이미 호환되는 greenlet은 유지한다. 복수 입력이면 PLAYWRIGHT_INPUT으로 경로를 지정한다.

GPU 모델 로드 전에 ldd로 시스템 라이브러리 누락을 검사하고 별도 Python 프로세스에서 실제 Chromium 실행·PNG 캡처를 검사한다. Windows 로컬에서는 Linux 실행 파일의 구조·해시·ZIP·압축 해제만 검증했으며 Linux 실행 성공을 주장하지 않는다. Linux 시스템 공유 라이브러리는 별도로 필요하며 묶음에 없고, 자동 apt 다운로드는 수행하지 않는다. 기존 브라우저 환경을 직접 사용하려면 PREPARE_PLAYWRIGHT_FROM_INPUT=False와 BROWSER_DIR을 설정한다.

## 실행 파일

추가 네이티브 라이브러리 묶음은 `.tools/kaggle-chromium-system-libs/chromium-system-libs.zip`이다. `python -m scripts.prepare_chromium_system_libs`로 고정 Debian12 amd64 패키지에서 재생성한다. libatk-1.0.so.0, libatk-bridge-2.0.so.0, libatspi.so.0, libXcomposite.so.1과 추가 누락될 수 있는 libXi.so.6/libXfixes.so.3을 포함한다. 원본 패키지 SHA, ELF 구조, 재배포 라이선스·AT-SPI 소스를 함께 보존한다. 실제 ldd에서 누락된 라이브러리만 working의 전용 경로에 복사하며 시스템·glibc·GLib·CUDA·Torch를 교체하지 않는다. 기존 LD_LIBRARY_PATH를 유지하면서 해당 경로를 브라우저·학습 자식 프로세스에 전달한다. 하위 의존성을 반복 검사하고 ABI 버전 오류나 묶음에 없는 라이브러리가 발견되면 중단한다. apt·관리자 권한·인터넷 다운로드는 사용하지 않는다. CHROMIUM_LIBS_INPUT=None이면 Input의 ZIP/폴더를 자동 탐색한다. 이 자료의 파일·제어 흐름은 로컬에서 검증하지만 Kaggle Linux의 ABI 적합성은 실제 브라우저 검사 셀에서 확인해야 한다.

- 기존 GGA data bundle: 초기 SFT용 시연·이미지. 기존 업로드를 그대로 사용한다.
- `.tools/game-pipeline-v1/game-runtime.zip`: 실행 코드, 게임 HTML/JS/WASM·이미지·점수 판독기. 추가 Dataset으로 연결한다. 폴더로 풀려 있어도 자동 탐색한다.
- 로컬 Qwen 모델 Dataset: `MODEL_DIR`로 지정하거나 자동 탐색한다.
- Playwright Chromium: 위 오프라인 묶음 또는 사전 설치된 브라우저 캐시를 사용한다. 게임 ZIP 자체에는 Linux 브라우저나 모델 가중치를 포함하지 않는다.

게임 자산은 기존 수집 manifest에 고정된 두 아카이브(100-games1,536,749바이트,2048 335,637바이트)를 복구하고 이전 SHA와 대조해 등록했다. 대규모 수집기를 재시작하지 않았다. 공식4게임과 외부12게임을 패키지에 포함한다. 모든 실행 파일은 runtime-manifest의 SHA로 고정한다. 누락·변조가 있으면 GPU 모델 로드 전에 중단한다.

학습 대상15종: Pong, Breakout, Invaders, Gravity, Maze, Laser, Memory, Target, Dive, Tower, 2048, Mines, off_line, Asteroid, Blarglike. Cavebots는 평가 전용이다. 현재 bundle의 SFT 정답은7게임이며, 실행 자산만 있는8게임은 아직 지도학습되지 않는다. 추가 정답 bundle은 DATA_INPUTS에 합쳐 넣을 수 있다. 선택적인 PPO 단계는15게임 모두 직접 플레이해 경험을 생성한다.

현재 정책712의 UI·추적·검증 학습은 [별도 고정 실험 구성](tool_learning.md)을 사용한다. 기존 자동 제어기를 유지한 동일 실행기로 학습 전·SFT 후·PPO 후를 비교하며, 실제 고정 reference는 정책258이다. 아래 내용은 기본 노트북 템플릿의 설정이다.

## 노트북의 세 단계

```mermaid
flowchart LR
    A[실행 자산·환경 검사] --> B[모든 시연을 섞어 SFT 2epoch]
    B --> C[주기 저장·SFT 최종 저장]
    C --> G[16게임 실제 플레이 평가]
    G --> H[점수·행동·화면·도구·지연 분석]
    G -->|선택적 PPO| D[고정 정책으로 15게임 × 4후보 생성]
    D --> E[모든 게임 경험을 섞어 공용 PPO]
    E --> F[체크포인트 저장]
    F -->|다음 cycle| D
    F --> I[동일 평가 시드로 재플레이·PPO 효과 비교]
```

기본 `TRAINING_STAGE='sft_eval'`은 지도학습부터 시작하고, 저장 후 평가한다. 긴 학습 전 모델 평가는 생략한다. 하나의 LoRA가 정답에 포함된 main/coach/critic/perceive/skill·도구 호출·반환 후 행동을 함께 학습한다. `sft-data.json`은 실제 게임별·역할별 정답 수와 누락 게임을 표시한다. 게임별 최대 정답 수에 맞춰 작은 게임을 복습 표집하고, 모든 정답을 매 epoch 방문한다. assistant 정답 JSON과 종료 token에만 온도1의 CE를 적용한다. SFT에는 PPO KL penalty·target KL 종료·old/reference 추가 forward를 적용하지 않는다. PPO를 선택하면 기존 KL 제어를 그대로 사용한다.

기본은 SFT 2epoch 후16게임×2시드=32판 평가다. 콘솔의 `SFT_PROGRESS`에서 누적 optimizer step·epoch·CE loss를 확인한다. `evaluation.json`, `analysis.md`, `analysis.html`과 episode별 transitions에 점수·시작·유효 행동·비-skip·fallback 횟수/오류·도구·지연·화면을 남긴다. 학습 전 비교 없이 개선량을 만들지 않으며 공식 Kaggle 점수가 아니다. 예산에 도달하면 완료로 표시하지 않고 저장·일시정지한다.

선택 모드는 `sft_ppo`(SFT→PPO 직전 평가→PPO→평가), `ppo`(복구 모델→평가→PPO→평가)다. 모드 변경은 `INITIAL_CHECKPOINT`로 SFT 최종 체크포인트를 지정하고 새로운 `OUTPUT`을 사용한다. SFT→PPO는 가중치를 가져오되 optimizer는 새로 초기화한다. 같은 모드의 중간 재개만 `RESUME_CHECKPOINT`를 사용한다. PPO 전후 비교는 PPO 효과다. 1cycle은15게임×4후보=60판 생성, 전후 평가64판이다. 각 cycle에서15게임을 빠짐없이 수집한 뒤 혼합 PPO를 실행한다. 같은 게임·같은 시드의 후보를 비교하며 게임 사이의 원점수를 직접 비교하지 않는다. 직접 행동도 유효하며 도구 사용 자체에 보상을 주지 않는다. Maze 수집240초, Pong/Tower120초, 다른 게임60초, 평가는 Maze/Pong/Tower120초, 나머지60초다.

선택적 PPO의 수집·업데이트·비교는 다음과 같다.

1. **모델로 데이터 생성:** 실제 공개 화면→main/sub-agent 실행→게임 입력→native 점수/부분 보상. 모델이 생성한 token ID와 실제 sampling log-probability, 실행 경계, 도구 귀속, 원본 화면을 모두 보존한다. 학습용 비공개 판독값은 모델 프롬프트에 넣지 않는다.
2. **공동 학습:** 선택적 초기 SFT 뒤, 전체 게임의 유효 경험을 섞어 token PPO-Clip(.2/2epochs)을 적용한다. KL beta .02, old-policy target KL .02. 고정 reference는 실제 policy71 가중치가 있으면71, 없으면 명시적인 frozen Qwen base다. 원격1474를 복구했다고 주장하지 않는다. Tower는 처치 점수, Gravity는 idle floor66을 넘는 성과를 전역 목표로 사용한다. 검증된6게임에는 기존 보상 귀속·국소 delta advantage를 적용하고, 나머지는 게임별 전체 성과로 학습한다. 동률·국소 이벤트 없음이면 비용 차이만으로 학습하지 않는다.
3. **실제 플레이 평가:** 학습 전후 동일 평가 게임·시드·예산·실행기로 비교한다. 원점수·정규화 성과·시작 시간·목숨/진행·반복 입력·거부 입력·도구/하위 에이전트 사용량·평균/p95 추론 지연·원본 관측 화면을 출력한다. `analysis.html`, `analysis.md`, `comparison.json`, episode별 transitions가 결과다. 공식 Kaggle 벤치마크 점수나 통계적 개선 확정으로 표현하지 않는다.

학습 없이 기존 가중치와 새 하네스만 평가하려면 `TRAINING_STAGE='evaluate'`로 실행한다. 실제 `INITIAL_CHECKPOINT`를 요구하며 SFT/PPO 업데이트를 수행하지 않는다. `evaluation_subset`으로 평가 게임을 좁혀도 원래 전체 평가 순서의 게임별 sampling seed를 보존한다. 원본 체크포인트를 유지하고 별도의 `OUTPUT`을 지정한다.

## 업데이트 메모리·무결성

PEFT0.22.0은 긴 target_modules 목록을 q_proj/up_proj 같은 최소 접미사로 축약한다. 설정 문자열에 language_model.layers가 있는지만 검사하던 초기 로더는 정상적인 모델도 거부했다. 현재는 PEFT 주입 전 실제 언어 디코더의 선형 모듈을 등록하고, 주입 후 실제 LoRA 위치·rank8·학습 파라미터 ID가 등록한 A/B 텐서와 일치하는지 확인한다. 비전 어댑터나 풀린 원본 가중치는 거부한다. old-policy anchor는 실제 default 어댑터 위치의 정확한 정규식으로 생성한다. 초기화 실패에도 이 실행이 만든 분산 그룹을 정리하며, 다른 실행이 먼저 만든 그룹은 제거하지 않는다. 작은 실제 Qwen3.5 모델과 Transformers5.24.0·PEFT0.22.0으로 설정 축약 오류를 재현하고 CPU 역전파·저장/로드·anchor 배치·동결을 검증했다. 전체4B NF4 GPU 학습 검증을 대신하지 않는다.

분포 전체를 모든 샘플에 대해 CPU/디스크에 저장하지 않는다. SFT는 current 분포만, PPO는 각 minibatch에서 old/reference/current 분포를 계산한다. 생성된 전체 경험은 보존하되 기본 PPO 역전파는 trajectory당 최대16응답을 역할별로 표집하며, 포함확률 역수를 가중치에 반영한다. 모든 관측 역할을 포함하고 게임·trajectory·응답 token 기준으로 가중한다. 역할/도구를 실제로 호출하지 않은 경우 샘플을 만들어내지 않는다.

실제 생성 확률과 old policy 재계산 확률이 허용 오차를 넘거나 gradient/보상이 무효이면 해당 공동 업데이트를 적용하지 않는다. 업데이트 중 오류나 시간 제한이 발생하면 가중치·optimizer·RNG·정책 버전을 업데이트 전으로 되돌린다. target KL은 조기 종료 기준이며 hard post-step bound가 아니다. 두 GPU는 gradient SUM 뒤 rank0에서 clip하고 다시 broadcast해 동일한 공용 가중치를 유지한다.

## 저장·재개

초기 모델, SFT 10optimizer step마다, 각 epoch 끝, SFT 완료와 각 PPO 공동 업데이트 후에 atomic checkpoint를 저장한다. SFT는 epoch·batch 위치를 기록하며 중단된 현재 step만 rollback하고 앞서 완료한 step은 유지한다. 미완료 PPO cycle을 일부 게임만으로 커밋하지 않는다. `latest.json`은 완전한 adapter/optimizer/RNG/progress/SHA가 있는 checkpoint만 가리킨다.

부분 수집이 중단되면 완료된 후보의 입력 tensor와 sampling 확률을 재사용할 수 있다. 같은 출력 전체를 이어받아야 하며 checkpoint만 가져오면 완료된 후보 파일이 없어서 재수집한다. 모델 가중치·runtime·시드·라이브러리 버전·설정·코드·SFT manifest가 달라지면 정확한 재개를 거부한다. 모델 가중치 없이 정책 번호/로그만으로 재개하지 않는다.

Save Version으로 기본 출력 `gga-sft-results` 전체와 콘솔 로그를 보존한다. 다음 세션에 출력 Dataset을 연결하고 checkpoint 경로를 `RESUME_CHECKPOINT`에 지정한다. 기존 실행 셀을 중단하고 새 노트북으로 교체한 뒤 커널을 재시작한다. 기존 Input 자료는 그대로 사용한다. 세션 종료·GPU OOM의 마지막 순간에 새 checkpoint 저장이 성공한다고 가정하지 않는다. 항상 마지막 완전한 checkpoint를 사용한다.

## 검증 범위

로컬 Chromium에서16게임 모두 초기 화면·유한 점수 판독을 확인했다. Tower/Maze/Memory/Asteroid에서는 fixture backend로 실제 실시간 실행·sampling 기록·보상 원장 경로도 검증했다. fixture는 모델이 아니며 이 테스트 자료는 학습·패키지에 포함하지 않는다. CPU 소형 모델로 실제 PPO optimizer, 다중 게임 혼합, clipping, reference 유지, 중간 업데이트 rollback, 확률 불일치 거부를 검사했다. SFT는 온도1 CE 일치·old/reference forward 미사용·KL 제한 미적용, 중단 재개 후 연속 실행과 가중치/optimizer 완전 일치를 검증했다. 실제 Qwen4B NF4 GPU SFT·게임 성능 개선은 로컬에서 실행하지 않았다.

이전 HANDOFF와 실험 문서는 `archive/2026-12-22`로 이동했다. 현재 상태는 이 문서·README·각 실행의 status.json을 기준으로 한다.
