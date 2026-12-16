# 실제 플레이에서 그래프 학습으로

현재 72시간 행동 SFT와 분리된 후속 파이프라인이다. Qwen의 가중치 학습과
그래프 라우터 학습을 서로 다른 산출물로 관리한다. 실행 도중인 본학습의
데이터·코드·optimizer·deadline을 수정하지 않는다.

## 데이터 흐름

1. 완전히 저장된 adapter를 별도 폴더에 복사하고 SHA256 및 base revision을 고정한다.
2. 공개 4개 게임을 실제 시간으로 실행한다. 원본과 현재 adapter는 동일 NF4,
   시드, GPU, 프롬프트, 게임 시간에서 비교한다. 화면·요청·응답·실행 수락 여부·
   지연·점수·실패 후보를 남긴다.
3. 공개 게임의 실패는 평가 자료로 격리한다. 반복 행동은 실패 후보이며 그 자체로
   잘못된 정답이라고 판정하지 않는다.
4. 등록된 train 외부 게임에서 학생 실패와 복구 행동을 수집한다.
5. 관측/계획/검토/행동 노드별로 실제 실행기와 동일한 request builder를 사용해
   SFT 예제를 만든다. 실제 브라우저 검증을 통과한 교사 전이만 채택한다.
6. 별도의 라우터는 게임 중 탐색하고, 한 에피소드 동안 고정한 정책의 측정 보상으로
   에피소드 종료 후 한 번 업데이트한다. 평가에서는 탐색과 업데이트를 끈다.

## 초기 외부 게임과 교사의 범위

기존 수집물의 gabrielecirulli/2048 commit
478b6ec346e3787f589e4af751378d06ded4cbbc (MIT)를 external_2048_v2,
family=cirulli_2048, split=train으로 등록한다. 새 게임 다운로드는 필요 없다.
초기 v1의 준비 조건은 타일 렌더링보다 먼저 통과했으므로 사용하지 않는다.
v2 reader는 실제 타일이 생긴 뒤 ready가 된다. 원본 archive와 assets는 보존한다.

교사는 화면에 렌더링된 타일 DOM을 읽어 합치기 점수와 빈칸 수를 고려하는
작은 휴리스틱이다. 원시 DOM·점수 판독기·다음 상태는 학생 입력에 넣지 않는다.
교사 행동을 실행한 뒤 예상한 이동/합치기, 새 타일 하나, 측정된 점수 증가가
모두 일치할 때만 정답으로 채택한다. 이것은 유효한 국소 복구 행동을 검증하며,
최적 전략이나 장기 점수 향상을 보증하지 않는다.

helper의 uncertainty=0.5는 중립적인 인터페이스 값이다. 보정된 성공확률 정답이 아니다.
새 관측별 perceive/plan/review 정답과 여러 upstream 문맥의 action 정답을 저장한다.
미래 관측은 검증/provenance에만 있고 request에는 없다.

## 실행

프로젝트 root의 준비된 Python 환경에서:

    python -m training.register_graph_games

    python -m training.graph_workflow \
      --adapter <고정한 adapter 폴더> \
      --model <로컬 base snapshot 또는 HF 모델 이름> \
      --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
      --output runs/graph-curriculum-new-version --phase all

phase=evaluate/router/corrections로 단계를 따로 실행할 수 있다. 출력은 새 버전을
사용한다. 라우터는 --train-games로 지정한 등록 게임이 모두 train인지 확인한다.
초기 recovery teacher는 2048만 지원한다. 다른 게임의 교사를 임의로 생성하지 않는다.
--no-quantize는 충분한 별도 GPU에서 BF16 평가할 때 사용한다.

게임 평가와 라우터 학습은 원래 하네스의 실제 시간/입력 타이밍을 사용한다.
교정 수집은 같은 입력 의미를 가진 fixed-step 환경을 사용하므로 점수 비교에
섞지 않는다. 외부 게임은 official Game의 드라이버 상태를 초기화한 뒤,
페이지가 로드되기 전에 spec/reader/browser를 교체한다. 공식 하네스 파일은 바꾸지 않는다.

## 라우터의 목적과 체크포인트

기본 후보는 direct, perceive→action, plan→action, plan→review→action이다.
노드들은 현재 순차 실행한다. 비동기 Actor–Coach 실행을 구현했다고 주장하지 않는다.
phase router는 게임 화면과 공개 관측으로 선택하고, 판독기 보상은 학습 피드백에만 쓴다.

raw reward를 게임 reference-floor로 나눈 뒤 호출·출력 토큰·실측 지연 비용을 뺀다.
duration에 따라 할인한 이후 return을 앞선 선택에도 전파한다. 결측 보상은 0으로
만들지 않고 return 구간을 끊는다. replay로 stale 확률을 반복 업데이트하지 않는다.
transition에는 라우터 특징, 선택 확률, revision도 저장한다.

router.json은 기존 GraphAgent가 읽을 수 있는 체크포인트다. 같은 폴더의
router-config.json은 explore=false이며 학습된 config signature와 일치한다.

    export GGA_GRAPH_CONFIG=<결과>/router-config.json
    export GGA_GRAPH_ROUTER_PATH=<결과>/router.json

LLM 백엔드도 평가에 사용한 같은 base/adapter를 제공해야 한다. 모델 가중치를
후속 SFT로 바꾸면 라우터를 다시 평가/학습해야 한다. 초기 실험은 한 게임과
미사용 시드에서의 검증이며, 새로운 게임으로 일반화가 입증된 것은 아니다.

## 노드별 SFT 준비

GPU 결과를 가져온 다음 portable node-data를 검증하고 로컬 경로로 다시 만든다.
worker의 절대 경로가 담긴 node-prepared 파일을 그대로 학습하지 않는다.

    python -m training.graph_nodes \
      --data <결과>/node-data --output data/graph_curriculum/v1/prepared

    python -m training.graph_node_sft \
      --data data/graph_curriculum/v1/prepared \
      --validation data/qwen_sft/budget-v2/validation.jsonl \
      --adapter <고정한 adapter 폴더> \
      --output runs/qwen35-graph-node-v1

기본은 명령 준비만 하며 --run일 때만 별도 SFT를 시작한다. 검증된 기존
ms-swift 레시피(비전/aligner 동결, non-thinking prefix, LoRA)를 사용하고,
새 stage의 LR=1e-5, 1 epoch으로 설정한다. 검증 파일은 별도로 유지한다.
기존 validation은 행동 능력 회귀 확인용이며, 노드별 새 게임 검증을 대체하지 않는다.

graph_nodes는 train/실행 검증 provenance, JSON 계약, 이미지 SHA256,
이미지 토큰 정합성, 비공개 피드백 유입, 중복을 검사한다.
현재 데이터는 작은 약한 교사 pilot이므로 장기 본학습을 대체하지 않는다.

## 독립 GPU와 재현

scripts/prepare_graph_job.py는 adapter, 코드, 공개 하네스, 등록된 train 게임,
브라우저, 작은 의존성 wheel만 .tools 아래 작업 폴더에 복사한다.
원본 수집 코퍼스와 Torch/CUDA는 보내거나 재설치하지 않는다.
base 모델은 필요한 worker에서 동일한 고정 revision을 받는다.
scripts/graph_job_bootstrap.py는 준비된 system Torch를 공유하는 작업 전용 venv를 쓴다.

    python scripts/prepare_graph_job.py \
      --adapter <고정한 adapter 폴더> \
      --wheelhouse <평가 wheel 폴더> \
      --output .tools/graph-job-new-version

    naru-job submit --json --no-venv --dir "$PWD/.tools/graph-job-new-version" \
      --gpu medium --time 90 --out out -- python bootstrap.py all

요청한 작업의 상태는 data/state/graph_curriculum.json, 측정 결과는 runs 아래에 둔다.
NF4/소형 별도 GPU의 응답 지연은 본학습 GPU나 Kaggle 제출 GPU의 지연과 구분한다.
45초 지역 평가 수치는 공식 10분 Kaggle 점수가 아니다.


## 응답 종료와 데이터 정제 보완

직접 Transformers로 평가할 때 정상 행동 JSON 뒤에 대화가 계속 생성되어
128토큰 제한에 걸리는 실제 실패를 확인했다. submission/json_boundary.py는
문자열/중첩/선행 thinking/닫힌 코드 블록을 구분해 JSON 객체가 완성될 때 생성을
종료한다. 원본과 adapter 모두 같은 경계를 사용하며, 임의의 불완전 응답에서
행동을 추출하지 않는다. 이 수정은 실행 계약에 관한 것으로 가중치 개선과 구분한다.

8GB worker의 초기 393216픽셀/NF4 진단에서 OOM도 관찰했다. 최종 비교는 양쪽 모두
196608픽셀, 같은 JSON 경계, 같은 backend 프로필을 사용한다. 선택적인 FLA는
별도 프로세스에서만 적용하고, 사전 추론에 실패하면 게임 시계를 시작하기 전에
참조 구현으로 돌린다. 실제 선택과 최대 예약 메모리는 report.backend에 기록한다.
별도 GPU의 지연을 A6000 본학습 또는 Kaggle 제출 GPU의 지연이라고 해석하지 않는다.

worker의 원본 교사 기록은 그대로 보존한다. 서버의 causal-review-v2 정제는
입력에 없는 과거 실패 단정을 review 정답과 upstream review 설명에서 제거한다.
이후 관측을 입력에 넣어 정답을 쉽게 만드는 방식은 사용하지 않는다.

    python scripts/import_graph_results.py       --results <받아온 out 폴더>       --bundle <같은 작업의 .tools bundle> --name v1

반입기는 실제 HF 모델 backend/revision, adapter SHA, 정상 종료,
실제 보상으로 바뀐 라우터, 검증된 교정 데이터가 있는지 확인한다.
진단용 mock backend 산출물은 반입을 거부한다. 새 data/graph_curriculum 버전으로
다시 검증·경로 변환하고, 실행하지 않은 별도 SFT 계획을 저장한다.

## 완료된 첫 실제 모델 실행

naru job 1181bbf4d1(exit0), server-13 RTX3070 8GB에서 checkpoint-2500을 고정하여
원본 Qwen3.5-4B와 NF4로 비교했다. 각 게임은 2시드, 각 episode는 45초다.
아래 값은 두 시드에서 같았다. 원본/현재의 가중치 이외 실행 조건은 동일하다.

| 게임 | 원본 | 현재 checkpoint-2500 |
|---|---|---|
| OffLine | 시작, 46점 | 시작, 46점 |
| Asteroid Capitalist | 시작 실패 | 시작 실패 |
| Blarglike | 시작, raw1/normalized0 | 시작 실패 |
| CaveBots | 시작 실패 | 시작, 41초 생존 |

공식 Kaggle 점수가 아닌 짧은 로컬 평가이며 게임별 개선/퇴행이 섞여 있다.
BF16 본학습 가중치를 NF4로 실행했으므로 정확한 BF16 배포 성능을 대변하지 않는다.
최종 실행의 CUDA/runtime 오류는 없었고 peak reserved는 4.072GiB였다.
complete-json-object-v1 종료 조건 및 FLA chunk/recurrent kernel을 사용했다.

외부 2048에서 에피소드 측정 보상과 호출/토큰/지연 비용을 사용해 라우터를 6회
실제 업데이트했다. 미사용 2시드 평가 점수는 전/후 모두 0점이다.
학생은 방향키 대신 보드 클릭을 주로 출력했다. 가중치 변경은 확인했지만 성능 향상은 없다.
이 라우터는 direct/perceived/planned/reviewed의 4개 DAG 후보를 선택한다.

교사 전이72/72개를 실제 브라우저에서 검증한 뒤 총552개의 SFT 대화를 만들었다.
역할별 perceive72, plan72, review96, action312행이며 고유 관측은72개다.
실제 학생 실패 뒤 검증된 actor 교정22행은 corrections.train.jsonl에 따로 저장했다.
이 파일은 train.jsonl의 부분집합이므로 병합하여 중복 학습하지 않는다.
합성 invalid plan24개에서 파생된 review/action48행은 실제 실행 실패가 아니다.
invalid plan은 관측 보드에서 변화 없는 방향키로 구성하며 provenance에 not_executed를 기록한다.
causal-review-v2는 노드 입력에 없는 과거 실패를 정답이 아는 것처럼 서술하지 않도록 정규화한다.
약한 휴리스틱 교사의 단일 외부 게임 pilot이다. 노드별 heldout 게임 검증은 아직 없다.

서버 root 기준 산출물:
- runs/graph-curriculum-v1/evaluation/assessment.json: 실제 평가 집계
- runs/graph-curriculum-v1/evaluation/router.json, router-config.json: 학습 가중치/평가 설정
- runs/graph-curriculum-v1/model/adapter, model/proof.json: 평가 모델 고정본/증명
- data/graph_curriculum/v1/prepared/: 역할별 데이터, 교정 subset, manifest/provenance
- runs/graph-curriculum-v1/node-sft-plan.json: 준비한 별도 노드 SFT 실행 명령
- data/state/graph_curriculum.json: status=complete, router_updates=6, node_sft_started=false

노드 SFT 명령은 준비했으나 실행하지 않았다. 실행 중인 72h 본학습은 유지했다.
본학습 코드/manifest 불변 증명은 .tools/graph-main-training-unchanged-proof.json이다.
관련 unit tests33개 및 Ruff, 실제 browser 교사 전이 검증과 진단 backend 통합 검사를 통과했다.
실제 모델 결과와 diagnostic/mock 산출물은 분리했다.


## 후속 노드 SFT와 재평가 실행

사용자 요청으로 준비 단계 다음의 SFT를 별도 실행한다.
상태는 data/state/graph_node_sft.json, 결과는 runs/graph-node-sft-v1이다.
training.graph_sft_followup가 기존 checkpoint-2500 고정 adapter를 시작점으로
552행(교정22행이 이미 포함됨)을 1epoch, LR1e-5, LoRA16/alpha32로 학습한다.
본학습 source/manifest SHA를 시작/종료 때 비교하고 기존 72h 학습은 유지한다.
별도 프로세스만 GPU1의 메모리21GiB로 제한하며 기본 Torch/CUDA를 재설치하지 않는다.
시각 token 상한은 실제 평가와 맞춘196608픽셀, max_length8192, batch1/accum8이다.
학습 데이터552개 및 기존 회귀 검증1024개를 모두 로드하는지 로그로 확인한다.
회귀 검증은 epoch 종료에 실행하고 새 adapter는 별도 경로에 저장한다.

학습 후 training.graph_sft_reevaluate가 자동으로 다음을 실행한다:
1. 같은 GPU/NF4로 학습 전후 공개4게임×2시드×45초 직접 행동 비교.
2. 공개4게임 각각1시드에서 기존 frozen router를 사용한 그래프 실행 비교.
3. 외부2048의 별도 검증2시드에서 학습 전후 기존 frozen router 비교.
4. 학습 후 모델+초기 router 비교와, 기존 router를6train episode 더 학습한 뒤 비교.
총38episode(평가32+라우터학습6)이며 라우터 평가에서는 탐색/업데이트를 끈다.
학습시드20261700~20261705와 라우터 검증20261600/20261601은 분리한다.
공개 실패는 진단에만 쓰고 이 SFT/라우터 학습의 정답으로 쓰지 않는다.
실제 결과는 runs/graph-node-sft-v1/evaluation/report.json 및 assessment.json을 읽는다.
이 명령은 실행 중인 본학습과 독립적이며 중복 실행/기존 출력 덮어쓰기를 거절한다.


실행 중 평가 환경의 bitsandbytes 부재를 발견해 별도 .tools/graph-node-eval-env를 구성했다.
기존 offline 평가 wheelhouse를 --no-deps로 설치하고 준비된 Torch/CUDA를 공유했다.
qwen-env 및 실행 중 본학습 runtime은 변경하지 않았다.
초기 runs/graph-node-sft-v1/evaluation은 게임0회 초기화 실패 진단이며,
복구된 실제 평가 출력은 runs/graph-node-sft-v1/evaluation-v2,
로그는 reevaluation-v2.log이다. .tools/graph_node_reeval_resume.py가 감독한다.
향후 graph_sft_followup는 SFT 전에 평가 전용 runtime 의존성을 확인한다.
SFT는 재실행하지 않았고 checkpoint-69를 그대로 평가한다.


## 후속 실행 완료

69updates SFT와 총38episode의 재평가/라우터추가학습을 완료했다.
최종 결과와 한계는 [교정·노드 SFT 결과](graph_node_sft_results.md)를 읽는다.
통합집계 runs/graph-node-sft-v1/summary.json, 최종평가 evaluation-v2이다.
