# RTX A6000 노트북에서 Tower・Asteroid SFT

이 실행기는 학교 서버의 절대 경로·전용 Python·FLA 커널·브라우저에 의존하지 않는다. 검증된640개 시연의 실제 main/sub-agent 입력을 미리 변환하고, Qwen3.5-4B의 언어 LoRA에만 정답 JSON을 지도한다. 이미지·도구·반환 문맥을 유지하며 프롬프트와 이미지 토큰에는 CE loss를 주지 않는다. 좌표 head/vision은 이 SFT의 학습 대상이 아니다. 실제 게임 점수 평가는 별도이며, 여기서 저장하는 loss를 게임 성능으로 해석하지 않는다.

## 현재 복구 가능 범위

로컬에는 시연640개·이미지·설정·3라운드/55 Adam step 보고서만 있다. 정책1474의 가중치가 없으므로 **보고서만으로 학습을 이어갈 수 없다**. [확인 결과](tower_hold_sft_results.md).

| 시작 방법 | 필요한 가중치 | 이어지는 상태 |
|---|---|---|
| `--resume` | 이 Kaggle 실행기가 저장한 전체 checkpoint | adapter·optimizer·GradScaler·round/batch·old-round anchor·rank별 RNG |
| `--initial-checkpoint` | 복구한1471/1474 등의 `adapter/` 실제 파일 | 가중치만 사용, optimizer와 SFT 표집 위치는 새로 시작 |
| `--fresh` | Qwen3.5-4B 원본 + 정책71 adapter | 새 LoRA, 정책71 reference/KL 유지. 정책1474 재개가 아님 |
| `--fresh --base-reference` | Qwen3.5-4B 원본 | 새 LoRA와 frozen Qwen base reference. **정책71이 아니며 기존 실험과 다른 조건** |

정책71이 없는 경우 기본 실행은 오류로 중단한다. `--base-reference`를 명시한 새 학습에서만 Qwen base를 reference로 사용할 수 있다. 노트북은 현재 로컬 가중치 누락 상황을 반영해 **fresh/base**를 명시한 예제다. 복구된 가중치가 있다면 시작 셀의 MODE·REFERENCE_KIND·경로를 바꾼다. 기본 설정에는1474로 이어간다는 거짓 표기를 넣지 않았다.

## 업로드할 묶음 만들기

프로젝트 루트에서 다음을 실행한다. 기존 source manifest의 모든 SHA와 native 성공 검증을 확인한 뒤, 실제 학교 SFT와 동일한 `request_for`로 프롬프트를 구성한다. 대상이나 private teacher 상태를 프롬프트에 추가하지 않는다. 각 이미지는 해시로 고정한다.

```powershell
.venv/Scripts/python.exe -m scripts.prepare_kaggle_sft
```

결과는 `.tools/kaggle-sft-v1/bundle.zip`이다. 스크립트·노트북·640행·이미지·설정·해시 목록만 포함한다. **Qwen 원본/정책71/1474/좌표 head 가중치는 포함하지 않는다.** 출력 폴더가 이미 있으면 새 `--out .tools/kaggle-sft-v2/bundle`을 지정한다. 기존 자료를 덮어쓰지 않는다.

ZIP 내용을 Kaggle의 **private Dataset**으로 올려 노트북에 연결하고, `kaggle/tower_sft_a6000.ipynb`를 Notebook으로 가져온다. 데이터셋의 실제 mount 경로에 맞춰 첫 설정 셀의 DATA_DIR를 바꾼다. **실행 환경에 RTX A6000이 있어야 하며**, GPU 옵션만 선택하면 A6000이 배정된다는 뜻은 아니다. 노트북이 실제 GPU 이름을 확인해 다른 장치이면 중단한다. 의존성이나 모델을 받으려면 인터넷이 필요하며, 인터넷을 끄려면 같은 버전의 wheel과 Qwen 모델 스냅샷을 별도로 연결한다. 자동 업로드나 공개 배포는 하지 않는다.

## 노트북 실행

노트북 안에 전체 학습 코드를 포함하며 `/kaggle/working/gga-code`에 실행기를 쓴다. 따라서 외부 저장소 clone 없이 `data/`만 연결해도 된다. 입력 데이터의 manifest와 이미지 SHA를 검사한다. Kaggle이 제공하는 torch/torchvision을 바꾸지 않고 최소 의존성만 설치한다. 모델 경로는 Hugging Face ID 또는 연결한 로컬 모델 폴더로 지정할 수 있다. 모델 revision은 이전 실험과 같은 `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`다.

`--check`는 데이터·입력 checkpoint·reference 파일을 검사하며 모델이나 GPU를 로드하지 않는다. 따라서 이 검사가 통과했다고 CUDA 실행/VRAM 여유까지 검증된 것은 아니다. 노트북은 이 검사를 거친 뒤 torchrun으로 실행한다.

A6000이2장이면 모델을 한 장씩 복제해 동기 학습하고,1장이면 같은 실행기를 단일 프로세스로 사용한다. **A6000/BF16**을 기본으로 고정하고 NF4·batch1 forward·gradient checkpointing·global batch32를 사용한다. 실행기에는 별도 환경을 위한 FP16 지원도 있지만 이 노트북은 A6000 전용 설정이다. 프롬프트/정답이 길이 한도를 넘으면 잘라 학습하지 않고 중단한다. 메모리 부족이 나면 마지막 저장에서 복구하거나 `max_pixels`/길이 한도를 조정한 새 조건으로 시작한다. 실제 Kaggle/A6000 GPU에서는 아직 시험하지 않았으며, VRAM 사용량이나 속도를 실측한 결과는 없다.

설치 버전은 프로젝트에서 쓰던 Transformers5.24.0/PEFT0.22.0과 공개 배포된 bitsandbytes0.49.2를 고정했다. PyTorch CUDA 버전은 Kaggle 런타임의 것을 사용한다. Qwen 지원과 양자화 동작은 [모델 안내](https://huggingface.co/Qwen/Qwen3.5-4B), [bitsandbytes 문서](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes), [PEFT adapter 문서](https://huggingface.co/docs/peft/en/package_reference/peft_model)를 참고했다. 학교 전용 FLA 커널을 설치하거나 강제로 주입하지 않는다.

## KL·저장·다음 세션 재개

SFT 목적함수는 response token CE +0.02×KL(current||reference)다. logits temperature는 기존과 같은0.6이다. epoch 시작 adapter를 별도로 고정해 old||current KL이0.02를 넘으면 해당 round를 조기 종료한다. 이 값은 hard post-step bound가 아니다. 학습률1e-6, 최대4rounds다. 배치 내 응답 token 수로 정규화하므로 학교 실행기의 전체640행 token denominator와 수치적으로 동일한 optimizer 경로라고 주장하지 않는다.

이전 CPU full-vocabulary 분포를 전체640개에 캐시하던 방식 대신 매 배치에서 reference·old 분포를 계산한다. 계산량과 메모리 사용의 교환이며 GPU 실측 속도 개선 수치는 없다. GPU2장에서는 두 rank의 gradient를 SUM하며 global token denominator를 공유한다. reference와 old adapter에는 gradient를 적용하지 않는다.

업데이트5회마다, round 경계마다, 시간 제한/종료 신호를 처리할 수 있는 경계에서 checkpoint를 저장한다. `.partial`에 전부 쓴 뒤 파일 해시 인증서와 디렉터리를 확정하고 `latest.json`을 갱신한다. 최신2개 이상의 완전한 checkpoint를 유지한다. 저장 내용:

- `adapter/`: 학습 가중치
- `training.pt`: optimizer·GradScaler·cursor·rank별 RNG
- `old_round.safetensors`: 중단된 round의 KL 기준
- `frozen/policy71/`: 원본 바이트를 보존한 정책71, 또는 base reference 명시 파일
- `processor/`, `metadata.json`, `checkpoint.json`: 전처리·조건·SHA

출력은 `/kaggle/working/gga-sft`이며 **노트북의 Save Version에서 출력 파일이 보존되도록 실행·저장해야 한다**. 세션의 임시 `/kaggle/working`만 믿지 않는다. 강제 종료 시 마지막 수 회 업데이트가 손실될 수 있으며 GPU OOM 중 새 저장이 성공한다고 가정하지 않는다. `latest.json`이 가리키는 완전한 checkpoint를 다음 노트북의 입력으로 연결한다.

```bash
python kaggle/train_sft.py --config config/kaggle_tower_sft.json \
  --resume /kaggle/input/previous-output/gga-sft/checkpoint-00000005-e0-b5 \
  --output-dir /kaggle/working/gga-sft-resumed
```

base reference로 시작했던 학습이면 위 명령에 `--base-reference`도 넣는다. Notebook MODE=`resume`, RESUME_CHECKPOINT 경로로도 실행할 수 있다. 데이터/코드/모델 경로·revision/정밀도/GPU 수/학습 조건이 달라지면 엄밀한 cursor 재개를 거부한다. 다른 GPU 수나 조건으로 adapter만 이어 쓰려면 새 조건으로 weights-only 초기화해야 하며 optimizer 재개라고 표현하지 않는다. 기존 학교 `learner.pt`를 이 실행기의 optimizer 상태로 무작정 로드하지 않는다.

중단해 복구한 학교 모델에는 기존 frozen1080 좌표 head를 나중의 실게임 평가용으로 함께 보존한다. 이 실행기는 해당 head를 재학습하거나 대체하지 않는다. 실제 Tower 배치/처치·Asteroid 발사/목숨·Memory 퇴행은 학습 후 같은 조건에서 별도로 검증해야 한다.
