# 자동 제어기를 보존한 도구 시연 SFT와 PPO

최신 상태는 [동일 정책944의 문맥·입력 교정 결과](context_trace_results.md)를 따른다. PPO는 계속 보류한다. 최종4판의 문맥·형식 오류는0회였지만 Memory의 행동 선택 문제가 남았고, 다음 학습에는 정보가 충분할 때 바로 행동하는 판단과 실험 후 행동 전환을 지도할 필요가 있다. 새 SFT/PPO는 이번 진단 중 실행하지 않았다.

비공개 [Kaggle 실행](https://www.kaggle.com/code/dannyahn/gga-hybrid-tool-sft-ppo-policy712)은 정책712에서 시작한 RTX Pro6000·Internet OFF 실험이다. SFT232step·정책944와 학습 전후 각32판 평가를 완료했다. Memory·Target 퇴행 및 문맥 초과가 나타났고, PPO 후보 수집 중 사용자가 중단했다. `CANCEL_ACKNOWLEDGED`와 SFT 최종 certificate를 검증했다. PPO 업데이트는 확인되지 않았으며 [문맥·조회 교정 후 평가](context_budget.md)로 진행한다. 아래 학습 설정은 중단한 버전1의 계획이다.

기존 VisualMotor·`track_paddle`·`navigate_maze`와 pointer grounding을 유지한다. 모델은 기존 입력과 새 UI 판독·객체 추적·결과 검증 도구를 함께 선택한다. 명시적인 `run_skill` 요청은 이전 제어기의 입력을 해제하고 해당 요청의 제한된 실행으로 전환한다. 이전64판 비교에서 자동 제어기를 함께 제거했던 조건과 다르다.

## 실제로 만든 학습 자료

실제 Chromium에서15게임×8시드=120개 에피소드를 수집했다. 공개 화면·조작 설명·실제 도구 반환값으로 scripted teacher를 실행했으며 수집 오류는0건이다. 모델이 생성한 전문가 플레이나 게임 승리 시연이라고 주장하지 않는다. 고정 시간 환경에서 도구의 사용 순서를 가르치는 자료다.

- 새 정답606개에서 불필요한 입력 해제와 조회·해제만 한 실패 에피소드138개 정답을 제외했다.
- 최종 새 도구 정답468개와 기존 실제 입력 검증 복습1,246개, 합계1,714개다. 새 정답의 loss 가중치는2, 복습은1이다.
- 새 정답: `scene_snapshot`140, `find_ui`54, `track_objects`110, `verify_transition`30, 실제 입력·기존 제어134개다.
- 새 도구 자료는11게임이다. Laser·Asteroid·off_line·Blarglike에는 이번 수집에서 검증한 새 입력 시연이 없어 복습만 사용한다. 특히 off_line·Blarglike는 각각 시작 정답1개뿐이며 대량 복습하지 않는다.
- 전체 역할은 main1,300·coach101·critic119·skill97·perceive97이다. Cavebots 정답은 없다.

UI 문구는 실제 OCR 반환 문자열을 사용하고, 좌표는 조회 결과에서 얻는다. 객체는 종류와 화면 기하로 선택하며 첫 객체를 무조건 고르지 않는다. 관측한 track ID로 입력 전후의 이동/상태를 검증한다. 카드의 기억된 face 정보만 달라진 것은 현재 화면 상태 변화로 세지 않는다. 검증 도구 호출30개 중 실제 좁은 화면 조건 관측은14회다. 이 플래그는 native 승리·득점·인과 관계의 증거가 아니다.

실제 inference의 messages·도구 반환·동적 JSON schema를 그대로 저장해 SFT에도 사용한다. private native 판독은 별도 수집 감사 파일에만 저장하고 모델 prompt에 넣지 않는다. 해시로 검증한 정제 데이터는 비공개 [학습 Dataset](https://www.kaggle.com/datasets/dannyahn/gga-tool-learning-v1) 버전1에 있다.

## 비교와 학습

동일한 hybrid 실행기와 독립적인 순차 게임 실행을 모든 조건에서 유지한다.

1. 정책712로16게임×새 시드2개를 먼저 평가한다.
2. 전체15게임의 자료를 섞어 SFT 2epoch를 실행한다. 학습률3e-6, 배치16call, 언어 LoRA만 학습하며 action·coordinate·memory 등의 CE를 구분한다.
3. 같은32판을 SFT 후 평가해 `sft-comparison`에 비교를 저장한다.
4. 15게임×후보4개×2cycle=120판을 수집해 PPO-Clip을 실행한다. PPO 학습률5e-7, clip.2, 2epochs, KL beta.02, target old KL.02다.
5. 같은32판을 PPO 후 평가한다. 게임별 native 원점수·시작·반복 skip·fallback·추론 지연과 도구 조회 후 실제 입력을 함께 확인한다.

실제 복구된 고정 KL reference는 정책258이다. 사용할 수 없는 과거 정책71을 사용했다고 표시하지 않는다. 평가 시드1955001·1955002는 새 시연 및 PPO 학습 시드와 분리했다. 같은 게임의 새 시드 평가이며 미지 게임 전반의 일반화나 공식 Kaggle 점수가 아니다.

11시간 세션 예산과 종료 전 저장을 설정했다. SFT10step마다·epoch 끝·SFT 종료·PPO cycle 끝에 adapter/optimizer/RNG/진행 위치를 저장한다. 예산 부족 시 미완료 단계를 완료로 표시하지 않는다. 최신3개 및 초기·SFT 최종·bootstrap·평가 best 체크포인트를 보존한다.

## 호출별 보상 귀속

현재 main/sub-agent는 역할별 문맥으로 같은 LoRA 정책을 사용한다. 게임별 후보4개의 전체 성과 차이로 공통 advantage를 구하고, 검증된6게임에서는 실제 제어 구간에 귀속된 국소 delta와 호출 비용을 추가한다. 국소 보상은 해당 호출 체인에 나누되 총량을 보존한다. 도구 선택 자체, `completed`, 시각 predicate 플래그에는 별도 성공 보상을 주지 않는다.

`run_skill`의 준비·해제는 제어 권한을 획득하지 않는다. 실제 primitive가 실행되면 원래 모델 sample ID와 부모 호출 체인을 통해 그 구간의 효과를 귀속한다. 취소·입력 거부·고아 ID를 검증하고, 후속 다른 제어기의 보상을 이전 요청으로 넘기지 않는다. 실제 샘플링 확률과 PPO의 old/current/reference schema mask를 사전 검사한다.

이는 실행 경계 기반 귀속이다. 각 sub-agent 응답의 인과적 기여를 추정하는 counterfactual critic이나 노드 하나씩 교체한 비교는 아직 구현하지 않았다. trajectory 전체에 대한 후보 비교를 노드별 기여도 측정과 혼동하지 않는다.

## 재현 파일

```text
python -m scripts.collect_interaction_demonstrations --seeds 8
python -m scripts.curate_interaction_demonstrations
python -m scripts.prepare_tool_learning
```

프로젝트 루트에서 실행한다. 실제 수집에는 Playwright/Chromium과 별도 OCR 환경이 필요하다. 생성 디렉터리는 `.tools/interaction-teachers-v1`, `.tools/interaction-teachers-curated-v1`, `.tools/tool-learning-v1`이다. 게시본 source는 마지막 디렉터리의 `published-source`와 비교 검증했으며 `published.json` 이후 재생성으로 덮어쓰지 않는다. 배포 노트북은 `deploy/tool-learning.ipynb`다.

실제 CPU 모델의 forward/backward/PPO 회귀를 포함한 관련79개 검사가 통과했다. 기존 패들 제어 유지, 정확한 시연 schema, 중립 해제·실패 요청 귀속, 국소 보상 총량, 평가용 추론과 PPO 학습 텐서의 분리를 검사했다. GPU 전체 학습과 성능 향상의 검증은 위 Kaggle 실행의 실제 결과를 기다려야 한다.
