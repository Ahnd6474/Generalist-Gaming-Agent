# 실험과 검증 기록

각 실험의 구성·게시본·실제 결과를 모아 둔다. 기본 실행 방법은 [전체 게임 파이프라인](game_pipeline.md)을 따른다. 아래 기록의 정책 번호와 게시 버전은 개별 실험 기준이며, 현재 실행 중인 프로세스를 뜻하지 않는다.

[공개 객체 기반 교정 SFT+PPO](grounded_learning.md)를 추가했다. 현재 공개 객체·실제 UI 문구·조작 설명에 맞는 후보와 실패 지점을 사용한다. 고유 교정/시연64개 이상과 별도 시드 검증 문턱을 통과한 뒤 SFT하고, 새 정책으로 다시 수집해 PPO한다. [새 노트북](../kaggle/grounded_learning_pipeline.ipynb)은 RTX Pro6000·Internet OFF로 제출했으며 실제 학습/32판 비교 결과는 아직 미확정이다.

[실제 궤적 분기 학습](branch_learning.md)을 추가했다. 후보4~6개를 한 번씩 비교해 정책 표본으로 Monte Carlo 기여도를 추정하고, 강제 대안은 교정 SFT로 분리한다. [전용 노트북](../kaggle/branch_learning_pipeline.ipynb)의 [첫24판 결과](branch_learning_results.md)는 기존 그룹 PPO 대비 개선이 없었다. 분기군은 유효 PPO 응답1개·2step만 학습했고 교정 정답이0개라 SFT는 실행하지 않았다. 이전 장기 PPO와 원본944는 유지한다.

[자동 제어기를 보존한 도구 학습](tool_learning.md)은 SFT232step·정책944를 저장했다. 이전 장기 PPO는 재개하지 않으며 위의 분기 파일럿만 별도 실행한다. [문맥·입력 교정](context_budget.md) 후 동일 가중치의 최종4판을 완료했다. Memory 문맥 초과는0회지만 점수0·0, Target은1652·0점으로 일관된 성능 회복은 확인하지 못했다. [실제 trace와 학습 과제](context_trace_results.md)에 원인·132개 테스트·counterfactual/COMA 적용 판단을 기록했다.

[범용 상호작용 하네스 후보](interaction_harness.md)의 [실제64판 결과](interaction_harness_results.md): run_skill48호출 중43회가 실제 입력으로 접수됐지만, 시작28/32→24/32·fallback0→8로 전체 퇴행했다. UI 판독·객체 추적 등은 선택되지 않았고 시각 목표 확인도0회다. 기존 자동 제어기 제거를 함께 바꾼 비교이므로 범용 도구 추가만의 효과로 단정하지 않으며 기본 하네스를 유지한다.

[11시간 SFT+PPO 구성](long_training.md)의 [버전4 실제 결과](kaggle_longtrain_v4_results.md): SFT454step·정책712, PPO 첫 cycle27step·정책713을 저장했다. 약4시간31분 후 두 번째 cycle의 확률 일치 검사 오류로 중단됐으며 현재 실행 중이 아니다. SFT 평가에서는2048 등이 개선됐지만 Memory·Tower는 퇴행했다. PPO 후 전체 평가는 없다. off_line·Blarglike의 지도 자료는 시작 동작만이다.

[고정 검증 loss 실측](policy_loss_comparison_results.md):15게임·106입력에서 정책258·712·713의 행동 선택·좌표·memory CE와 정책별128회 skip 선택을 비교했다. SFT의 조건부 CE는 개선됐고 PPO 한 cycle 후에는 거의 같았다. [조회 후 skip 정답 교정](policy_loss_comparison.md)으로5,410개 학습 자료를 별도 준비했다.

[정책712 실제 문맥 제거 실험](context_skip_diagnosis_results.md): Tower·Memory32판과 동일 입력256회에서 행동 피드백 채널 제거 시 반복 skip이 줄었다. Memory 점수는 개선됐으나 Tower 타워 설치·처치점수는 여전히0이다. 후속 압축 수정안은 아래64판에서 따로 비교했고 기본 하네스는 유지한다.

[피드백 압축 실제64판 결과](context_feedback_comparison_results.md): 시작23/32→27/32, model skip713→12. 양쪽 원점수가 있는23쌍은 개선13·동일6·퇴행4이며 Tower·Cavebots의 시작 실패와 Gravity·Target·off_line 퇴행이 남았다. 기본 하네스는 유지하고 압축 후보를 별도 평가 옵션으로 둔다.

[평가 병목·게임 병렬 실행](evaluation_throughput.md)의 [실제128판 결과](evaluation_throughput_results.md): 기존1환경52.9→최적화4환경175.5게임/시간, 요청 p95 3.09→8.29초였다. 시작23/32→22/32와 게임별 퇴행이 있어 실시간 플레이는 독립 실행을 기본으로 유지한다.

[Kaggle 하네스 v3 실제32판 결과](kaggle_harness_v3_results.md): 정책258을 유지하고 Tower 시작0/2→2/2, 원문 JSON1150/1150 완결을 확인했다. Tower의 득점은0·0이며 호출 예산 소진과 Mines의 v2 대비 퇴행이 남아 있다. 전체 게임 점수·시작·실패 원인을 함께 기록했다.

[제공된 Mines trace 분석](mines_skip_analysis.md):45개 결정 중42개가 반복 vision에 따른 host skip,3개가 관측 JSON 복사/잘림이었다. 이어서 Kaggle 원본32판을 복구해 분석했으며, 실행된 결정 중 반복 조회1244회, fallback123회, 명시적 모델 skip0회를 확인했다. v2에서 반복 조회·자동 vision lease·응답 계약을 교정했다. 원인 분석은 학습 노트북 앞부분의 CPU 전용 셀로 실행할 수 있다. 모델 성능 검증은 별도의 실제 플레이 평가로 구분한다.
