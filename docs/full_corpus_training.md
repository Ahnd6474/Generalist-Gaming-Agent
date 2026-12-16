# 전체 수집 코퍼스 스트리밍 학습

2026-12-09 사용자가 전체 수집 자료를 변환해 학습하도록 지시했다. 서버 작업 루트는 /home/kasm-user/Generalist-Gaming-Agent다.

## 범위와 현재 방식

data/qwen_sft/full-v1/manifest.json이 기존 수집 5,284개 파일을 source_disposition.jsonl에 전부 기록한다. 게임당 1,024개 등의 이전 샘플 상한은 없다. 원본을 읽을 때 레코드를 messages/images로 변환하며, PNG는 메모리에서 전달한다. 이미지 수억 장을 디스크에 복제하지 않는다. 따라서 상태 ready_for_streaming_conversion은 전량 파일 등록/감사 증명 확인 완료를 뜻하며, 모든 프레임의 오프라인 변환 완료를 뜻하지 않는다.

- JAT Atari/BabyAI와 Procgen: 전체 수집 train shard의 전체 에피소드/프레임을 native 정책 SFT로 읽는다. 기존 12개 검증 게임은 보존한다.
- Small Worlds: 기존 전이 마스크를 검사한다. scripted는 정책+역동역학, 나머지는 역동역학으로 구분한다.
- CoinRun: 전체 수집 ArrayRecord를 읽는 역동역학이다. 기존 chunk당16개 제한을 없앴고 마지막 위험한 쌍과 chunk 경계를 잇지 않는다. 무작위 행동을 전문가 정책으로 취급하지 않는다.
- MiniWoB: 기존 검증된 GUI 학습29,369/검증8,659 전체를 사용한다. GUI 학습 행은 source shard에 분산해 정확히1회 순회한다.
- BrowserGym DOM/action, 게임 분류, 보드게임 legal action, symbolic transition, walkthrough textual QA, Playable의 실제 messages 정답을 각 원래 목적의 보조 SFT로 변환한다. 영상이 없는 QA를 영상 입력으로 꾸미지 않는다.
- 게임 ZIP의 텍스트 소스: 실제 존재하는 코드를 JSON source_fragment 이어쓰기 대상으로 읽는다. 코드는 실행하지 않고 압축 해제도 하지 않는다. 이는 코드 보조 학습이며, 새 게임의 성공 플레이 시연을 생성했다는 뜻이 아니다.
- GameplayCaptions 원래 validation, test/probe, 메타데이터, 정답 없는 바이너리와 미지원 자료는 source_disposition에 사유를 남긴다. 모든 바이트에 행동 라벨을 만드는 방식이 아니다.

데이터셋 원래 split을 보존하고, source_defined 자료는 에피소드/동영상/저장소 단위로 파생 분할한다. 기존 native/GUI 검증 이미지·상징 관측 fingerprint와 겹치는 학습 샘플을 거절한다. 아직 관측하지 않은 전체 heldout source 프레임까지 전역 exact dedup을 완료했다고 주장하지 않는다. 소비하는 파일은 각 프로세스에서 처음 읽기 전 SHA256을 확인한다. 복구 ZIP은 원본 감사와 archive_repairs의 corrected SHA256을 연결한다.

긴 텍스트는 응답 continuation 또는 전체 JSON transcript continuation으로 분할한다. 후자는 행동 의사결정 정답이 아니라 보조 텍스트 목표다. 코드 안의 literal 미디어 표시는 JSON escape해 멀티모달 입력으로 오인되지 않게 한다.

## 학습 실행과 재개

현재 기본 모델은 기존 pin Qwen3.5-4B, 시작 LoRA는 이전 완료 커리큘럼 checkpoint-1836이다. 새 smoke 가중치는 본 학습 초기값으로 사용하지 않는다. 언어부 LoRA만 갱신하고 시각부는 동결한다. 2-GPU DDP, microbatch1×GPU2×누적8=전체배치16, LR2e-5, warmup100, constant_with_warmup을 쓴다. 좌표 MSE head는 이번 변경에 포함하지 않았다.

    python -m training.full_corpus prepare --data data/qwen_sft/full-v1
    python -m training.full_corpus probe --data data/qwen_sft/full-v1 --samples 2

이미 manifest가 있으면 prepare는 덮어쓰지 않는다. 아래는 새 출력 경로에만 실행한다.

    python -m training.full_sft --data data/qwen_sft/full-v1 --output runs/NEW-RUN/full-sft --init-adapter runs/qwen35-curriculum-2gpu-v1/03-gga-gui/v0-20261209-173519/checkpoint-1836 --run

중단 후에는 같은 출력과 완전한 checkpoint를 --resume으로 지정한다. Trainer가 같은 결정적 스트림의 이전 batch를 재생/건너뛰므로 큰 체크포인트에서는 재개 준비 시간이 길 수 있다. source 파일/manifest/변환 코드를 바꾼 채 재개하지 않는다.

    python -m training.full_sft --data data/qwen_sft/full-v1 --output runs/NEW-RUN/full-sft --init-adapter runs/qwen35-curriculum-2gpu-v1/03-gga-gui/v0-20261209-173519/checkpoint-1836 --resume runs/NEW-RUN/full-sft/VERSION/checkpoint-N --run

수집량 상한인 약2.56억 raw 행동 후보는 실제 학습 행 수와 다르다. 검증/전이 필터와 보조 텍스트 분할이 반영된 최종 수는 소비하면서 집계한다. --max_steps=2147483647은 길이를 미리 알 수 없는 IterableDataset의 스케줄러용 sentinel이다. 그만큼의 업데이트를 목표로 하지 않으며 gga_full_pass 콜백이 유한 데이터1회 순회 종료 시 저장하고 멈춘다. 기본 Trainer의 거대한 분모/ETA를 완료 예상치로 해석하지 않는다.

## 운영 상태

- 현재 감독기: .tools/qwen_full_supervisor.py, 배타적 data/state/qwen_training.lock.
- primary 상태: data/state/qwen_training.json, 상세 data/state/qwen_full_training.json.
- 출력: runs/qwen35-full-corpus-v1/full-sft/VERSION/.
- 전체 로그: data/state/qwen_full_training.log.
- 레코드 지연 변환 진행: data/qwen_sft/full-v1/progress/PID.jsonl. run_id로 smoke와 본 학습을 구분한다. 읽기/전처리한 수는 optimizer에 반영된 수와 같지 않다.
- 첫10step 저장 후100step마다 저장하고 최근3개 유지. 검증은1000step마다 고정 heldout probe1024건. 전체 heldout 데이터의 전수 평가를 매번 하지 않는다.
- 감독기는 최종 source 버전의 실제 12-step DDP 학습/검증/저장을 통과하고 유한 가중치 및 부모 대비 업데이트를 검사한 뒤 본 학습을 시작한다. .tools/full-corpus-smoke-result.json을 따른다.
- 설치된 패키지를 직접 수정하지 않고 training/qwen_compat.py에서 이 작업 프로세스에 한정해 누락된 mm_token_type_ids를 보충한다. 텍스트0/이미지1/영상2로 만든다.
- 기존 GPU0 프로세스나 기존 학습 체크포인트는 종료/삭제하지 않는다. 새 수집이나 원본 재다운로드는 시작하지 않는다.

검증은 tests/test_full_corpus.py 10개 및 기존 native17/GUI11/런처5개, 총43개를 실행했다. 신규 source 파일의 Ruff 검사도 통과했다. 전체 원본의 새 전수 감사를 반복한 것은 아니며 기존 완료 감사와 소비 시 재해시를 사용한다.
