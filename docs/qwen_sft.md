# Qwen3.5-4B 행동 SFT

첫 단계는 사전학습된 Qwen3.5-4B에 대한 **GUI 행동 모방 SFT + LoRA**다. 새 foundation model 사전학습이나 기존 CNN/IQL 학습기를 의미하지 않는다.

## 실제 생성된 데이터

서버: /home/kasm-user/Generalist-Gaming-Agent/data/qwen_sft/miniwob-v1

- 원본: 검증된 MiniWoB 화면·행동 후보 38,028쌍.
- 학습: 29,369건 / 검증: 8,659건 / JPEG: 3,597개.
- 원본 기록·JPEG의 SHA256과 이미지 디코딩, 공식 행동 validator를 다시 검사했다.
- 과제 변형을 계열로 묶어 분리하고, 검증 이미지와 겹치는 학습 행은 제외한다. 현재 결과의 계열·에피소드·정확 이미지 중복은 0이다.
- 목표 validation 비율은 대략 10%지만 계열 단위로 선택하므로 실제 행 비율은 달라진다. 현재는 약 22.8%다.
- 원래 source_defined split은 provenance에 보존한다. 새 분할은 우리가 만든 내부 평가 분할이며 공식 Kaggle split이 아니다.
- 학습 데이터 행동은 click 29,111 / move 245 / press_key 13이다. 일반 게임 조작이나 키 유지·타이밍 학습을 대체하지 않는다.

자료마다 원래 행동 공간이 달라서 Atari/Procgen/CoinRun을 GGA 키·마우스 행동으로 임의 변환하지 않았다. 각 소스의 native-action adapter는 training/native_data.py에 구현했고 별도 native-v2 세트로 변환했다. GameplayCaptions의 원래 validation 등 기존 평가 자료는 이 SFT에 넣지 않는다.

## 파일 형식

ms-swift의 messages + images 형식을 사용한다. user 메시지의 <image>는 대응하는 JPEG 한 장을 가리킨다. 목표와 원래 viewport 크기를 제공하고, assistant는 공식 tool/params JSON만 정답으로 갖는다. 좌표는 원래 화면의 픽셀 단위다.

- train.jsonl / validation.jsonl: 학습용 대화.
- train.provenance.jsonl / validation.provenance.jsonl: 행별 원본 에피소드·단계·split·이미지·출처.
- images/: 원본 정제 JPEG를 독립 복사한 이미지.
- manifest.json: 데이터/이미지 해시, 모델 revision, 라이선스, split 통계와 한계.
- excluded.jsonl: 제외된 행과 사유.

이미지 경로는 서버의 절대 경로다. bundle을 다른 위치로 옮기면 이 경로를 다시 생성해야 한다. verify는 이동된 bundle을 훈련용으로 그대로 쓰지 못하게 거절한다.

## 생성·검증

저장소 루트에서 Pillow와 기존 GGA 하네스가 사용 가능한 Python으로 실행한다.

```bash
python -m training.qwen_data convert --output data/qwen_sft/miniwob-v1
python -m training.qwen_data verify data/qwen_sft/miniwob-v1
```

출력이 이미 있으면 덮어쓰지 않는다. 새 버전을 다른 폴더에 만든다. 원본 collection READY/검증 해시를 확인하고, 임시 폴더에서 결과를 검증한 뒤 완성된 디렉터리만 게시한다.

## 학습 방식

목표는 화면·지시문에서 다음 행동 JSON을 예측하는 cross-entropy 행동 모방이다.

- 베이스: Qwen/Qwen3.5-4B, revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a.
- 백엔드: ms-swift 4.6.2.
- 언어 모델의 linear 모듈에 LoRA rank 16 / alpha 32. 시각 인코더와 aligner는 동결.
- BF16, micro batch 1, gradient accumulation 16, learning rate 1e-4, 우선 1 epoch.
- system/user/이미지 토큰은 정답 loss에서 제외한다. loss_scale=default+ignore_empty_think와 add_non_thinking_prefix를 사용한다.
- 검증 JSONL을 명시하고 내부 random split은 끈다.
- max_length=4096, truncation_strategy=delete로 과도한 샘플을 통째로 제외한다. 모델 템플릿 전처리 때 실제 포함/제외 행 수를 확인해야 한다. 이미지 토큰을 잘라서 학습하지 않는다.
- 전용 환경 설치와 실제 Qwen 템플릿 처리, A6000의 7-step forward/backward 및 LoRA 저장을 검증했다. 전체 학습과 실제 게임 성공률 측정은 아직 하지 않았다.

설정은 config/qwen35_gui_lora.json, 실행기는 training/qwen_sft.py다.

기존 GUI 변환 테스트 11개와 native 변환 테스트 17개가 서버에서 통과했다. 공식 게임 자산 62개도 고정 해시로 복원해 최종 서버 회귀 검사 126개가 오류 없이 끝났으며, 실행 조건이 없는 15개는 skip했다. 실제 A6000에서 7-step 학습·검증, 유한한 loss/gradient, 시각부를 제외한 LoRA 496개 tensor와 B 가중치 업데이트를 확인했다. 작은 smoke adapter는 본 학습 모델로 사용하지 않는다.

```bash
# 기본은 계획 확인만 수행한다. 모델을 받거나 학습하지 않는다.
python -m training.qwen_sft --data data/qwen_sft/miniwob-v1 --output runs/qwen35-gui-lora

# 전용 CUDA 환경: pip install -r requirements-qwen.txt -c requirements-qwen.lock.txt
# 아래 --run을 명시해야 모델 다운로드/로딩과 학습이 시작된다.
python -m training.qwen_sft --data data/qwen_sft/miniwob-v1 --output runs/qwen35-gui-lora --run
# --resume runs/qwen35-gui-lora/.../checkpoint-N 으로 이어갈 수 있다.
```

기본 한 GPU(CUDA_VISIBLE_DEVICES=0, NPROC_PER_NODE=1)이며, 이미 지정된 환경 변수는 보존한다. 모델 카드/런타임 버전에 맞는 학습 환경을 별도로 구성해야 한다. collector 환경에 CUDA/대형 학습 패키지를 무작정 설치하지 않는다.

## Thinking과 호출 그래프는 어떻게 학습하나

현재 자료에는 관측된 thinking, 계획, 비평, 그래프 선택 정답이 없다. 따라서 이번 변환은 행동 출력 node의 single-frame SFT 자료만 만든다. 사고 과정·보상·지속시간·held state를 임의 생성하지 않는다.

호출 경로 selector는 기존 --learn-graph-router 경로에서 실제 게임 결과와 비용으로 학습한다. 계획/비평 node의 모델 가중치 학습은 실행 결과로 검증한 별도 rollout·시연을 모은 뒤 진행한다. 이 GUI SFT만으로 thinking이나 전체 그래프가 학습됐다고 주장하지 않는다.

검증에서는 token loss만 보지 말고 공식 행동 파싱/유효성, 좌표 오차, 행동별 정확도, 게임 성공률, 실제 지연을 비교한다. 특히 클릭 편중이 심하므로 총 정확도만으로 조작 능력을 평가하지 않는다.

참고:
- [ms-swift 멀티모달 데이터 형식](https://swift.readthedocs.io/en/v4.6/Customization/Custom-dataset.html)
- [LoRA·loss·분할 옵션](https://swift.readthedocs.io/en/v4.6/Instruction/Command-line-parameters.html)
- [Qwen3.5 학습 가이드](https://swift.readthedocs.io/en/v4.1/BestPractices/Qwen3_5-Best-Practice.html)

외부 게임과 단계별 adapter 이어 학습은 [native_training.md](native_training.md)를 참고한다. 실행 묶음은 .tools/qwen-train-job에 준비하며 본 학습은 별도 명시적 실행이 필요하다.
