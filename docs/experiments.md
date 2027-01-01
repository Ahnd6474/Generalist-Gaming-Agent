# 실험과 검증 기록

[정책200422 PPO 퇴행 감사](outcome_ppo_failure_audit.md): 148판의 저장된 보상을 완전히 재현하고 Tower·Target의 호출별 advantage·실행 trace·replay 계획을 대조했다. 총보상 누락보다 성공 자료 부족, 미시작 역유인, value 오차와 seed 우선순위의 문제를 확인했으며 추가 학습은 실행하지 않았다.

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

## UI 확장과 분기 SFT 배포 기록

아래는 2026-12-26까지 로컬 문서에 남은 배포·실행 기록이다. 서로 다른 버전의 상태가 함께 있으므로 현재 실행 중이라는 의미로 읽지 않는다. 각 보고서의 시각·계정·버전·실행 ID와 최신 상태 파일을 함께 확인한다.

기존 교사 방식 버전2는 API로 중단했고 플레이 기록30개를 보존했다. [현재 모델 직접 후속 수집·SFT](branch_recovery_sft.md)의 새 버전1을 RTX Pro6000으로 접수했다. 실제 GPU 배정·새 정답·SFT 단계는 `.tools/branch-sft-recovery-v1/round-state.json`에서 확인한다.

[분기 수집 교정·기록 재사용 SFT](branch_recovery_sft.md): 후보 이후에도 같은 동결 모델이 직접 플레이한 결과로 정답을 고른다. 과거 교사 기반 분기 정답은 새 정답 수에서 제외하고 사실 궤적·기준 평가를 재사용한다. 검증 상한·후보 보완·검증된 학습용 가속을 적용하며, 새 교정 수집→SFT→전체 게임 비교로 이어간다. 실제 실행 단계는 `.tools/branch-sft-recovery-v1/`에 기록한다.

[분기 교정 SFT 후속 실행](branch_sft_round.md)은 두 완료 결과에서 정책1110을 선택해 버전2를 실행 중이다. RTX Pro6000·38게임 환경 검사·모델 로딩과 새 기준 플레이 시작을 확인했다. 기준 평가→새 시드의 실패 지점 후보4~6개 비교→검증된 교정+기존 성공 시연 SFT→새38게임76판 재평가를 수행한다. PPO는 보류하며 실제 실행 단계는 `.tools/branch-sft-round-v1/round-state.json`에 기록한다.

새 `flowkite` 계정용 [전체 게임 SFT 노트북](../kaggle/ui_expansion_flowkite.ipynb)과 독립 비공개 입력을 업로드했다. 정책1110 →38게임×2시드 학습 전 평가 →37게임 SFT →동일76판 재평가 구성이다. 실제 GPU·모델 로딩·SFT step은 각각 로그로 확인한다. [새 계정 실행 이력·상태 확인](ui_expansion_flowkite.md).

최신 준비 자료는 [UI 교정·전체 게임 SFT 노트북](../kaggle/ui_expansion_learning.ipynb)과 `.tools/ui-expansion-training-v1.zip`이다. 실행38종·학습37종·SFT2,940행·검증772행을 함께 사용한다. Internet OFF / RTX Pro6000, 로컬 **Qwen3-VL-4B-Thinking**을 사용한다. [자료 구성·CPU 검증](ui_expansion_round.md) · [현재 Kaggle 실행 상태](ui_expansion_kaggle.md).

[전체 게임 SFT·전후 평가](ui_expansion_kaggle.md)를 두 실행에서 완료했다. 각각2epoch·556step·학습 전76판·후76판이다. 유효 점수31게임 기준 첫 실행은9개 개선/6개 퇴행, 두 번째는6개 개선/8개 퇴행이었고 시작 성공률은 둘 다 내려갔다. 파일 SHA를 검증하고 시작 성공·공통 점수·반복 행동을 비교해 후속 분기 SFT의 시작 모델로 정책1110을 선택했다. [후속 구성·현재 단계](branch_sft_round.md).

## 사람 자료 정제·SFT·PPO 누적 실행 기록

이 절은 정리 전 README와 파이프라인 안내에 누적된 기록을 보존한다. “현재”, “접수”, “실행 중”, “PPO 보류”는 각 보고서의 당시 시각·계정·버전을 가리킨다. 새 실행의 실제 단계는 해당 영수증·로그·status 파일을 확인한다.

[정책200420 전체 게임 PPO·potential·replay](outcome_cost_ppo.md): PBRS와 PLR식 seed replay를 켠37게임×2판×2라운드 PPO다. 버전1은Target기준3판89·118·0점후Tower패치중복덮어쓰기때문에초기화에서중단됐다(수집·update0). 패치를합치고102개검사·실제unpaused Tower/Maze검사를통과했다. 체크포인트11파일·기준3판을보존·재사용하는최신수정실행의접수/실제GPU단계는 `.tools/outcome-cost-ppo-v2/` 영수증과로그가근거다. 아래 PPO 보류문구는이전이력이다.

[성과·진행도·행동 비용 보상 조사](reward_design_research.md): 정책200420의12판493호출을 감사하고 PBRS·RUDDER·비용 제약·NGU·PLR의 적용 조건을 비교했다. Tower1배속 고정과 기계적 배치/강화 검증, 완결 웨이브 구성을 로컬에 추가해68개 검사·실제 브라우저 검사를 통과했다. 기존Tower22행은 격리하고 원본을 보존했다. 새 PPO는 아직 시작하지 않았으며, 실제 성과를 기준으로 비용·진행도 shaping을 분리한 대조 실험을 제안한다.

[Tower2072점·정책200420 실제 플레이 감사](tower_200420_audit.md): SFT120단계와 사후12판 완료. Target 명중0→3회를 확인했다. Tower2072점 판은 실제3배속이어서160점과 직접 비교할 수 없음을 원본 화면으로 확인했다. 동시에 타워3개 배치14→56초·첫 웨이브22→69초의 지연과 선택키 반복이 남았고, 수집 Tower22행 중21행이 실제 배치 없이 처치 시점에 겹친 입력이었다. 배속 조건과 학습 귀속 문제를 나눠 분석하며 새 학습은 시작하지 않았다.

[재생 복구·자료 재사용 SFT](chain_replay_repair.md): 이전 수집은 진행36행·검증20행·분기 정답0개로 끝나 SFT를 하지 않았다. 초기 로딩·raster·PNG와 엄격한 prefix 재구성을 보강했고, 유망 후보는 총4시드의 비퇴행·2회 개선으로 확인한다. 기존 기록·12판 기준 평가를 재사용해 추가 수집→정책200300에서 SFT120단계→4게임×3시드 평가를 수행할 dannyahn 새 버전1을2026-12-30 16:01 UTC에 접수했다.62개 검사·1,340행 사전 검사·실제 브라우저 검사를 통과했으며 실제 단계는 `.tools/chain-replay-repair-v2/`에서 확인한다. PPO는 보류한다.

[게임 균형·main 사슬·모델 분기 교정 SFT](balanced_chain_sft.md): 기존 장기 학습을 중단하고 정책201500/200900의22파일과 기록178개를 검증해 보존했다. 완료된 실제 평가로 정책200300을 골랐고 main 진행778행·37게임 복습401행을 재구성했다. 모델 후보4개×2회 실제 후속 플레이로 교정 자료를 검증해40/40/20 혼합 SFT250단계와 새3시드4게임 전후 비교를 수행하도록 dannyahn 버전1을12:53 UTC에 접수했다.56개 검사·1,284행 사전 검사·실제 Chromium3게임 재생 검사를 통과했다. 현재 수집/SFT의 실제 시작 여부는 `.tools/balanced-chain-sft-v1/` 로그로 확인하며 PPO는 보류한다.

[동일 방식 SFT 장기 재개 접수](novel_skill_long_sft.md): 정책200300과 optimizer/RNG에서 추가2,400단계를 이어가도록 dannyahn 버전1을2026-12-30 09:50 UTC에 접수했다. 새 과제5/8·37게임 복습3/8·학습률1e-6·PPO 보류를 유지한다.200단계마다 저장하고600단계마다4게임×3시드를 평가한다.42개 검사·625행 사전 검사를 통과했으며 실제 GPU/optimizer 진행은 `.tools/novel-skill-long-v1/`에서 확인한다.

[새 능력 중심 SFT 완료](novel_skill_sft.md): 정책200180→200300·120단계와 전후24판을 완료했다. 고정 CE0.353741→0.269905지만 Target 도구 사용0회·점수78/0/0으로 같았다. Asteroid 시작1/3→3/3·점수실패/0/실패→760/0/110이며 Tower 실제 처치 합234→216, Memory 합1짝으로 전체 개선은 미확정이다. 최종 체크포인트11파일 SHA와 감사ZIP CRC를 검증했고 PPO·자동 모델 승격은 보류한다.

[사람 시연 교정 SFT 대조 완료](human_repair_sft_results.md): 두 arm180단계씩과36판 평가를 완료하고 체크포인트22파일을 검증했다. Native 대조는 Tower 최대 타워3/7/3·실제 처치126/234/0, 사람 혼합은 Tower 시작0/3이었다. 혼합 Memory는 최고2/0/1짝이지만 재시작과 조회 도구0회가 남았다. 전체 개선과 기본 모델 승격은 보류하며 PPO는 실행하지 않았다.

[보상 복구·교정 SFT·2라운드 PPO 완료](repair_learning_results.md): 정책1227에서 SFT34+312단계와37게임×2판×2라운드 PPO1,210단계를 완료해 정책1577을 보존했다. 고정 CE는 감소했지만 실제 게임 개선은 확인되지 않았으며 Tower 배치·처치0/3,Target 명중0,Memory 퇴행이 남았다. 사후 평가·원본 trace·체크포인트11개 파일 검증 결과를 제공한다.

[loss 감소와 실제 행동 퇴행 원인](repair_learning_failure_audit.md): Tower·Memory가 빠진 검증 panel, 실제 학습 화면과 맞지 않는 양성 클릭, Escape 편향과 무성과 행동의 양의 advantage를 원본으로 확인했다. 사람 시연은 조작·결과·기억 사용 사슬로 넣도록 제안했으며 현재 코드와 추가 학습은 변경하지 않았다.

[12라운드 플레이 기록 감사](sequential_ppo_round_play_audit.md): 444판의 수집 로그와185판의 상세 지표를 대조했다. Target은 수집12판 모두0점, 관찰 도구66→9회·반복 비율20.0%→47.1%이며14게임은12라운드 내내 return0이었다. Tower 원점수의 웨이브 보너스와 실제 처치를 구분한 표·그래프·37게임CSV를 제공한다.

[게임별 사람 시연 활용 감사](human_demonstration_game_audit.md): 모델 소유 행동 trace130판과 사람10게임 학습585·검증151행을 대조했다. 게임별 조작·기억·실패 복구의 학습 우선순위를 정리했으며, 과거 자동 제어기가 플레이한 점수는 사람 SFT 효과 판단에서 제외한다. 현재 실행 중인 학습은 변경하지 않았다.

[추가12라운드 PPO 완료·4게임 비교](sequential_ppo_12_rounds_results.md): 정책1215→1227·3,592회 업데이트를 완료하고 최종 체크포인트11개 파일을 검증했다. 고정1판 비교에서 Target0→35·Asteroid90→350, Memory1→0이며 Tower는 시작 실패했다. 전체 개선은 확인되지 않았다.

[정책1224 저장 공간 복구](sequential_ppo_storage_recovery.md): 버전6이9/12라운드·2,687단계 후10라운드30번째 tensor 저장 중 디스크 소진으로 중단됐다. 정책1224와29판·유효955호출을 검증해 보존했다. 완료 버퍼의 검증된 무손실gzip 보관과1GiB 여유 공간 사전 검사를 추가해87개 사전 검사를 통과했다. PPO 수식과12라운드 목표를 유지한 새 배포/실제 재개 상태는 `.tools/sequential-ppo-dannyahn-v7/`에서 확인한다.

[수집/학습 확률 분리 PPO 복구](sequential_ppo_parity_recovery.md): 동일 가중치·동일 원본 기록에서 생성과 학습 경로의 최대 logp 차이0.503을 재현했다. 원래 수집 확률을 보존하고 동결 trainer-old 확률과 token importance weight를 분리하는 버전6을 준비했다. 목표12라운드·정책1216·완료289단계와 둘째37판은 유지한다.82개 사전 검사 후 실제 GPU 재개 여부는 `.tools/sequential-ppo-dannyahn-v6/` 로그로 확인한다.

[12라운드 PPO 확률 검사 복구](sequential_ppo_parity_recovery.md): 버전4가 정책1216·첫 라운드289단계 후 둘째37게임을 수집하고, 업데이트 전 행동 확률 일치 검사에서 중단됐다. 체크포인트·둘째 라운드 유효1,216호출을 원본 SHA로 회수했다. 검증 기준을 유지한 채 실패 호출/토큰·default/anchor 차이를 기록하고 안전하게 paused 저장하는 버전5를 준비했다.76개 사전 검사를 통과했으며 실제 검사 통과·학습 재개는 `.tools/sequential-ppo-dannyahn-v5/`의 로그로 확인한다.

[정책1215에서 추가12라운드 PPO](sequential_ppo_12_rounds.md)를 dannyahn 노트북 버전4로 접수해 모델 로딩·실제 수집 시작을 확인했다. 기존 모델·optimizer·RNG를 유지하고 새37게임 시드를12회 수집(444판)해 라운드마다 전체 유효 호출2epoch로 PPO한다. 정책1215의 기존4게임 평가는 기준선으로 재사용하며74개 사전 검사·입력/계약 검증을 통과했다. 최신 배포·실제 실행 상태는 `.tools/sequential-ppo-dannyahn-v4/`에서 접수/모델 로딩/수집/optimizer 단계를 구분해 확인한다.

[무신호 판 재수집·Pixel Hop 판독 교정](sequential_dannyahn.md): 정책1212의 수집17판535호출(유효517개)과 기준4판을 보존하고, 유효 호출 없는 판은 다른 게임/표집 시드로 최대3회 재시도한다. Pixel Hop의 재개 가능한 사망·레벨 전환이 terminal에 고정되어 Enter까지 막히던 판독식을 serve-time에 교정했다. 게임별 자동 제어기를 추가하지 않으며74개 사전 검사와 실제 JS 입력 guard 검사를 통과했다. 최신 노트북은 [sequential_mc_ppo.ipynb](../kaggle/sequential_mc_ppo.ipynb), 배포/실행 증거는 `.tools/sequential-ppo-dannyahn-v3/`다. 아래 버전1·2와 hyeonsoo15 기록은 과거 실행이다.

[dannyahn 계정 순차 PPO 재개](sequential_dannyahn.md): 사용자 요청으로 다른 토큰을 사용해 [새 노트북 버전1](https://www.kaggle.com/code/dannyahn/gga-sequential-all-game-mc-ppo)을2026-12-29 01:34 KST에 접수했다. 정책1212·수집2판·기준4판과37게임 전체 수집 후 전체 호출 PPO를 유지한다. 시작 단계 기록·90초 CUDA probe를 추가하고68개 사전 검사를 통과했다. 실제 시작·학습 여부는 `.tools/sequential-ppo-dannyahn-v1/`의 로그로 확인하며 hyeonsoo15 실행은 취소 상태로 보존한다.

[버전3 중단·회수 결과](sequential_session_recovery.md): 사용자 지시로 실행389515393을 취소했고 전체 Output은22바이트짜리 빈 ZIP·로그0개였다. GPU 누적 사용량은 시작 전 값으로 되돌아와 최종 증가0초다. 새 수집/PPO의 실행 흔적은 없으며 Kaggle worker/GPU 시작 준비 단계의 문제와 일치하지만 플랫폼 내부 원인은 확인되지 않았다. 기존 정책1212·수집2판·기준4판은 해시 검증해 보존했고 새 실행은 시작하지 않았다.

[전체 게임 순차 MC PPO](sequential_mc_ppo.md)는 hyeonsoo15 계정의 [노트북](https://www.kaggle.com/code/hyeonsoo15/gga-sequential-all-game-mc-ppo)에서 정책1212로 진행한다. 버전1의 지뢰찾기 재시작을 이전 delta 검증과 잘못 연결한 문제를 수정했고, 기준4판·수집2판의 입력/토큰/확률/return을 검증해 재사용한다. Kaggle의 내부ZIP 자동 해제도 파일별SHA 검사로 지원해68개 사전 검사 후 버전3을 접수했다. 37게임 전체 수집 → 전체 유효 호출2epoch PPO를3라운드 수행하고 고정4게임만 전후 평가한다. [로컬 노트북](../kaggle/sequential_mc_ppo.ipynb)과 `.tools/sequential-ppo-v3/`의 실제 상태를 구분하며 이전 버전은 보존한다.

[모델이 행동을 선택하는 하네스](model_owned_actions.md): 일반 OCR·객체 추적·메모·모델 작성 프로그램은 유지하고, 카드 짝 선택·자동 조준·패들 제어·미로 풀이·좌표 교체·사격 연장을 실행 경로에서 제거했다. 모델 요청과 실행 행동의 일치 및 호출 출처를 감사하며50개 검사를 통과했다. 기존 보조 제어기 포함 학습은 정책1212를 검증·보존한 뒤 중단했다. 새 조건의 기준 평가·MC PPO·사후 평가를 버전4로 접수했고 `.tools/policy-owned-ppo-v1/`에서 상태를 확인한다. 과거 점수는 새 조건의 모델 단독 능력으로 해석하지 않는다.

[호출별 critic·장기 PPO-Clip](critic_clip_ppo.md)을 구현했다. MC 본 PPO22단계가 실행됐으나 선택적 분기 감사의 `cost_cap` 누락으로 중단됐다. 정책1201에 저장된 본 PPO16단계·optimizer·RNG·critic과 최선1195를 검증해 보존하고, 오류 수정·26개 검사 후 버전3으로 재접수했다. 마지막 원본 평가에서 Target1366·Asteroid50은 기준과 같았고, Tower는 실제5개 배치·처치점수60을 확인했다(첫 배치87.2초). 최신 상태는 `.tools/critic-ppo-hyeonsoo15-v3/`, 이전 trace와 근거는 `v2/`에 보존한다. RTX Pro6000·대회 연결·Internet OFF·clip0.1·KL 벌점/target-KL 중단 OFF를 유지하며, 새 세션은 남은 예산3시간30분 중75분을 최종 평가에 남긴다.

[critic·기회비용 선행연구](critic_related_work.md): TRL의 공유 value head, RAGEN의 환경별 critic 효과, VinePPO의 가치 추정 실패, Option-Critic·Agent Lightning의 호출/시간 추상화, PopArt의 다게임 규모 보정을 원문과 비교했다. 역할·시간 조건부 MLP는 아직 이 프로젝트의 실험 가설이며 선형 head·MLP·critic-free 기준선의 짧은 A/B를 제안한다. 새 critic 구현이나 PPO 실행 결과는 아니다.

[문맥 복구 구현·1194 재평가](context_recovery_results.md)를 완료했다. 목표·메모리·미완료 child 스택 보존과 유한한 복구 실패 처리를 구현하고41개 검사를 통과했다. GPU11판에서 자연 문맥 초과1건을 새 관측으로 복구해 main→coach→main→실제 click·추가3명중으로 이어갔다. 기존 Target 반복 문맥 fallback18회→0회, Target6판 평균1105.8→1299.3이지만 Memory5→4·Asteroid200→90으로 전체 개선은 미확정이다. 가중치는 동일하며 SFT·PPO는 실행하지 않았다. 실제 비어 있지 않은 memory·기존 pending child의 보존은 별도 단위 검사 근거다.

[공식 게임 성능 구분](official_game_performance.md): Kaggle 공식 공개 registry는 Asteroid Capitalist·Blarglike·Cavebots·Off Line4종이다. Target·Tower 등은 외부 훈련 게임이다. 공식 제출 점수는 정책1247의0.030이며 최신1194는 미제출이다. 이번 SFT의 공식 게임 자료는14/671행이었고, 공식4종 로컬 비교와 PPO 전 점검 사항을 따로 정리했다.

[실시간 SFT/MSE 재개 결과](realtime_repair_sft_results.md): 75단계 체크포인트에서9단계만 이어가 정책1194·MSE head와 사후48판을 완료했다. 기존 사전48판을 재사용했다. 유효29게임 평균0.16344→0.15173, Target 평균1626→1105.8로 퇴행했다. Tower 시작은3/6→6/6이지만 실제 처치0/6은 해결되지 않았고150점은 웨이브 보너스였다. 도구 조회 증가·문맥 초과18회를 확인했으며 기본 모델 자동 교체와 PPO는 보류한다. 기록은 `.tools/realtime-repair-resume-v2/`에 보존한다.

[실시간 입력 교정·native 좌표 MSE](realtime_repair_sft.md)는 Tower·Target28판을 수집하고 SFT671행·Target 좌표 정답2,234행을 준비해 별도 Kaggle 실행을 접수했다. 정책1110에서 시작하며 PPO는 보류한다. 최신 완료 모델1247은 사용자 요청으로 [dannyahn 공식 제출 절차](policy1247_submission.md)를 별도로 진행한다. GPU 사전 검사와 실제 공식 접수·채점은 각각의 receipt/state로 구분한다.

[Tower 처치 성공·Target UI 좌표 연결 교정 SFT](goal_chain_sft.md)는 정책1110에서137단계·전후96판을 완료해 정책1247을 보존했다. [원본 trace 점검](goal_chain_sft_audit.md): Tower 배치2/6→5/6·실제 처치0/6→1/6, Target START 좌표의 모델/실행 일치5/6→6/6을 확인했다. 다만 Target 평균 점수1430.7→1264.5, 유효30게임 정규화 평균0.2236→0.1804로 내려가 기본 정책 승격은 보류한다. 전체 시연·체크포인트·검증 결과는 `.tools/goal-chain-sft-v1/`에 보존하며 PPO는 실행하지 않았다.

[Loss·실제 행동 차이 분석](goal_chain_sft_failure_analysis.md)은 Tower 배치 정답 CE가0.541→0.541로 거의 그대로인 점, Escape 입력 상태·웨이브 전환 실패, Target의 짧은 교사 시연과30초 실전의 차이, 자동 추적 연결 실패21→36회를 확인했다. 이번 경로는 좌표 head/MSE가 복원되지 않은 JSON CE 학습이다. 저장된24판·776개 Tower 결정·357발 Target 사격을 재현 분석했으며 추가 학습·PPO는 시작하지 않았다.

[조작·결과 자료 혼합 SFT](game_outcome_sft.md)는 정책1110에서 새 사람585개·기존37게임 시연2,940개로882단계와 전후168판을 완료해 정책1992를 저장했다. [완료 결과·원본 trace 점검](game_outcome_sft_audit.md): 사람 고정 CE0.5061→0.3136, 유효33게임6개 개선·9개 퇴행·18개 동일이다. Tower 실제 배치3/6→4/6이지만 처치0/6으로 미해결이고, Target은 유효5쌍 평균 점수가 올랐으나 시작6/6→5/6으로 줄었다. 반복 행동도 증가해 기본 모델 자동 교체는 보류하며 PPO는 실행하지 않았다.

[게임별 조작·결과 정제 자료](game_outcome_data.md)는 사람 녹화10게임에서 학습585개·검증151개를 만들었다. Target 실제 명중·Memory 짝 완성·Mines 칸 공개·Pong 반사·각 게임의 점수/이동 진행을 화면으로 확인하고, 누름·해제 순서와 이전 상태를 보존했다. `human_play/sft/game-outcomes-v4.zip`은 기존 사람 actor 정답의 교체용이며 게임별 검증·전후 화면·보류 근거·가중치 로더를 포함한다. Tower 외에는 같은 녹화의 시도/시간 분리라 독립적인 새 정책 벤치마크는 아니다. 후속 혼합 SFT 버전1은2026-12-27 05:36 UTC에 별도 Kaggle 노트북으로 제출했다.

이전 [사람 기록 의미 정제](human_data_curation.md)의 `human_play/sft/curated-learning-v3/`과 [입력·화면 변환 묶음](human_mined_learning.md)은 분석 원본으로 보존한다. OCR·상대방 보조 자료는 사람 actor 교체와 별도로 관리한다.

[Tower 조작 구간 재구성](tower_burst_data.md)은 원본 클릭 피크·2.5초 조작 공백에서79구간을 나누고, 완결된 누름·이동·해제와 이전 상태를 유지해 학습22행·검증28행을 만들었다. 별도 해제 정답은0개이며, 배치 지속 관측·웨이브 증가를 선별 근거로 사용했다. `human_play/sft/tower-bursts-v7/`는 기존 사람 Tower55/70행의 교체용이다. 실제 원본 대조·미래 문맥/분할/토큰 검사와29개 관련 검사가 통과했으며 새 SFT는 시작하지 않았다.

[정제 사람·상대 움직임 후속 SFT](curated_followup_sft.md)는 정책1110에서621단계·전후168판을 완료해 정책1731을 저장했다. [완료 결과와 Tower 원인 분석](curated_followup_results.md): 고정 검증 CE0.9754→0.3507, 유효33게임 중6개 개선·8개 퇴행·19개 동일이다. 대응 정규화 평균은0.1536→0.1643이지만 반복 행동과 Tower 배치 실패가 증가해 안정적인 전반 개선은 확인하지 못했다. 원본·검증된 체크포인트는 `.tools/curated-followup-bootstrap-fix-v3/output/`에 보존하며 PPO는 보류한다.

후속 [입력 상태 교정·추적 복습 SFT](human_input_repair.md)는 관측된 키/버튼 해제와 상태 전환을 복원한 사람1,175행·실제 모델 추적41행·기존37게임 시연을 섞는다. 정책1110에서 새 시드의38게임 전후 비교를 수행하며 실제 단계는 `.tools/human-input-repair-v1/round-state.json`으로 확인한다.

모델 생성 후보의 최신 구성은 [수집 효율화·검증 시연 우선 SFT](collection_efficiency.md)다. 이전 [분기 재생 교정](model_tool_replay_repair.md) 실행을 보존·중단하고, 모델 시연954행·사실 궤적32판을 재사용한다. 후보4개·대응 비교 조기 선별·완료 시연 즉시 저장을 적용하고, 별도 시드의 검증 시연을 먼저 확보한다. 강한 분기 정답2개와 실제 진행 시연은 구분한다.8종 집중 교정·37종 복습·38종 자율 평가를 연결하며, 실제 실행·SFT 단계는 `.tools/efficient-model-sft-v1/round-state.json`의 기록 시각·버전을 기준으로 확인한다.

### 파이프라인 안내에 남아 있던 이전 설계·실행 기록

### 현재 전체 게임 PPO

최신 작업은 [정책200420의 PBRS·seed replay·전체 게임 PPO](outcome_cost_ppo.md)다.37게임×2판을 모두 수집한 뒤 유효 호출 전체를2epoch 사용하고, 각 optimizer step에서도37게임의 gradient를 누적한다. 첫 라운드는potential predictor 준비, 다음 라운드부터 학습된potential을 사용한다. Replay는 현재 정책의 새 플레이이며 과거 PPO 행동 재사용이 아니다. Tower는1배속, 평가4게임은동일3시드다. 버전1은Tower초기화패치충돌로update0단계에서멈췄다.102개검사·실제unpaused검사후수정실행과Target기준3판재사용의실제접수/실행단계는 `.tools/outcome-cost-ppo-v2/` 기준이다.

### 이전 SFT 및 보상 조사 이력

최신 요청은 [실제 성과의 지속 개선을 위한 보상 조사](reward_design_research.md)다. 정책200420 행동 감사, Tower1배속·자동 처치 동시 입력 격리·웨이브 단위 감독을 로컬에서 검증했다. 새 PPO 보상이나 학습은 아직 배포하지 않았다. 아래는 완료된 이전 실행과 당시 설계다.

현재 실행은 [재생 복구·기존 자료 재사용 SFT](chain_replay_repair.md)다. 이전 분기 수집은 진행36행·검증20행·비교 정답0개로 종료해 SFT를 하지 않았다. 엄격한 전체 화면 검증과 bounded prefix 복구,4시드 추가 확인, 후보별 cache/heartbeat를 보강하고 새 dannyahn 노트북 버전1을16:01 UTC에 접수했다. 기존 기록과 기준12판을 재사용해 정책200300에서 추가 수집·SFT120단계·사후4게임×3시드 평가를 수행한다. 실제 상태는 `.tools/chain-replay-repair-v2/` 기준이며 PPO는 계속 보류한다. 아래는 과거 설계와 이력이다.

현재 요청은 [게임 균형·main 실행 사슬·모델 후보 교정](balanced_chain_sft.md)이다. 이전 장기 학습은 중단·회수했고, 정책200300에서 main 진행778행·37게임 복습401행과 새 모델 후보4개×2회 실제 검증 교정을40/40/20으로 섞어 SFT250단계 후 새로운3시드의4게임을 비교한다.56개 검사·1,284행 검사·실제 Chromium3게임 재생 확인 후 dannyahn 버전1을2026-12-30 12:53 UTC에 접수했다. `.tools/balanced-chain-sft-v1/`의 영수증·로그를 현재 상태 기준으로 사용하며 PPO는 보류한다. 아래 장기 실행은 중단된 이전 이력이다.

최신 요청은 [동일 방식의 장기 재개](novel_skill_long_sft.md)다. 정책200300의 가중치·optimizer·RNG를 이어 추가2,400단계 SFT를 수행하고200단계마다 저장·600단계마다4게임×3시드를 평가한다. 새 과제5/8·37게임 복습3/8·학습률1e-6·PPO 보류는 유지한다.42개 검사·625행 검사 후2026-12-30 09:50 UTC에 dannyahn 버전1을 접수했으며 실제 현재 상태는 `.tools/novel-skill-long-v1/` 영수증과 로그를 기준으로 판단한다. 아래120단계 실행은 완료 이력이다.

[novel_skill_sft.md](novel_skill_sft.md)는 정책200180에서 Target 영역 선택과 실제 predictor 출력 사용을 새 과제로 학습한다. 배치5/8은 신규 과제,3/8은37게임 성공 복습이며 PPO는 보류한다. 고정 검증105행·전후4게임×3시드와 실패/도구 사용 trace를 비교한다.40개 검사·625행 사전 검사 후 dannyahn 버전1을 접수했고, 실제 실행 상태는 `.tools/novel-skill-sft-v1/`의 영수증·최신 상태·원본 로그를 기준으로 판단한다. 아래 이전 실험은 당시 기록이다.

이 실행은 정책200300·120단계와24판을 완료했다. 고정 CE는 낮아졌지만 Target 도구 선택은0회로 실제 새 능력 습득은 확인되지 않았다. Asteroid 시작 개선과 Tower 처치/Memory 유지의 혼재 결과, 최종 체크포인트11파일 검증은 위 완료 보고서에 기록했다. 새 PPO나 자동 모델 승격은 수행하지 않는다.

### 이전 PPO-Clip·SFT 경로

이전 [기존 사람 자료 기반 교정 SFT 대조](human_repair_sft.md)는 완료됐다. 정책1227에서 동일 update·게임 노출의 native-only와 human/recall SFT를 비교한 결과는 [완료 보고서](human_repair_sft_results.md)에 있다. 앞선 자동 제어기 점수는 비교 근거로 쓰지 않는다. 원본은 `.tools/human-repair-sft-v2/`에 보존하며 아래 PPO 실행도 완료 이력이다.

새 요청 경로는 [보상 복구·분기/도구 SFT·Target MSE 실험](repair_learning_experiment.md)이다. 정책1215/1227 동일12판 비교→선택 모델 SFT/MSE→37게임×2판×2라운드 PPO와 별도 성공 시연 CE 복습→동일12판 평가를 연결한다. 기존12라운드 실행·원본 입력은 보존하고, 새 실행 상태는 `.tools/repair-learning-v1/`의 실제 receipt/log에서 확인한다.

최신 복구는 [정책1224 저장 공간 관리](sequential_ppo_storage_recovery.md)다. 버전6의 디스크 소진에서 모델·9개 완료 라운드·2,687단계·10라운드29판을 보존했고, 버전7은 완료 버퍼를 무손실gzip으로 보관하고1GiB 여유 공간을 사전 검사한다. PPO/보상/시드는 바꾸지 않았다.87개 사전 검사를 통과했으며 실제 재개 여부는 `.tools/sequential-ppo-dannyahn-v7/`를 확인한다. 아래 버전6 진행 기록은 그 당시 상태다.

현재 후속 경로는 [확률 일치 검사 진단·복구](sequential_ppo_parity_recovery.md)다.12라운드 버전4는 첫 라운드289단계·정책1216 후 둘째37게임을 수집했지만 다음 업데이트 전 parity 검사에서 중단됐다. 동일 체크포인트·유효1,216호출을 보존하고 검사 기준을 낮추지 않은 진단/안전 저장 버전5를 준비했다. 아래 버전4의 실행 중 기록은 그 시점의 상태다.

사용자 지시로 [정책1215에서 추가12라운드 PPO](sequential_ppo_12_rounds.md)를 준비했다. 새37게임 수집→전체 유효 호출2epoch PPO를12회 수행한다. 기존 모델·optimizer·RNG·동결 head, 새 시드 재시도·Pixel Hop 판독 교정을 유지하고 기존1215의4게임 평가를 기준선으로 재사용한다. 최신 증거는 `.tools/sequential-ppo-dannyahn-v4/`이며 아래3라운드 실행과 구분한다.

최신 준비 버전은 [무신호 재수집·Pixel Hop 판독 교정](sequential_dannyahn.md)이다. 기존17판535호출·기준4판을 재사용하고 실패 판은 새 게임/표집 시드로 최대3회 재시도해 실제 유효 호출을 확보한다. Pixel Hop의 일시적 사망·레벨 완료를 완전 종료로 오인해 입력 가드가 Enter를 막던 판독식도 원본 SHA를 검증해 serve-time 교정한다. 자동 입력 제어기는 추가하지 않는다.74개 사전 검사·JS 입력 guard 검사를 통과했고 최신 증거 경로는 `.tools/sequential-ppo-dannyahn-v3/`다. 접수·GPU 배정·실제 수집/PPO 단계는 각각 receipt와 로그로 구분한다.

사용자 요청으로 [dannyahn 계정 재개](sequential_dannyahn.md) 노트북 버전1을2026-12-29 01:34 KST에 접수했다. 기존1212·수집2판·기준4판과 전체37게임 순차 PPO를 유지하고 초기화 로그·90초 GPU probe를 추가했다. 실제 현재 실행 상태는 `.tools/sequential-ppo-dannyahn-v1/`에서 확인한다. 아래 hyeonsoo15 중단 기록과 구분한다.

최신 상태는 [버전3 중단·회수 결과](sequential_session_recovery.md)다. 사용자 지시로 취소 완료했고 회수한 전체 Output은 빈 ZIP·로그0개였다. 최종 GPU 사용량 증가0초, 기존1212·수집2판·기준4판 보존을 확인했다. 새 수집·PPO 성과는 확인되지 않았고 새 GPU 실행은 접수하지 않았다. 아래 버전3 접수 기록과 구분한다.

사용자 지시에 따른 새 경로는 [전체 게임 순차 MC PPO](sequential_mc_ppo.md)다. 학습37게임 전체 수집 → 전체 유효 호출로 혼합 PPO → 저장 → 다음 라운드 → 고정4게임 평가 순서이며, 단계·라운드 소진으로 완료를 판단한다. 미완료 수집에서는 업데이트하지 않고 세션 시간 경계에서는 paused로 보존·재개한다. 63개 사전 검사 후 hyeonsoo15/gga-sequential-all-game-mc-ppo 버전1을2026-12-28 13:44 UTC에 접수했으며 실제 진행은 `.tools/sequential-ppo-v1/`에서 확인한다. 아래의 버전4·이전 실험 설정은 그 실행 당시의 기록이다.

후속 버전3은 native MC 보상 검증과 이전 delta 검증을 분리하고 Kaggle의 감사ZIP 자동 해제를 지원한다. 정책1212·기준4판·수집2판의 원본 입력/토큰/old 확률과 return을 감사해 재사용하며68개 사전 검사를 통과했다. 최신 receipt·GPU/수집 상태는 `.tools/sequential-ppo-v3/`를 확인한다. 버전1은 수집2/37에서 paused였고 버전2는 Input 경로 검사에서 중단됐으며, 둘 다 새 PPO 업데이트는0이다.

최신 동작 원칙은 [일반 도구·모델 행동 소유권](model_owned_actions.md)이다. 자동 게임 제어기를 제거하고 일반 관찰/명시적 프로그램 도구를 유지한다. 과거 보조 포함 버전3은 정책1212 보존 후 중단했으며 새 조건의 준비·실행은 `.tools/policy-owned-ppo-v1/`을 기준으로 확인한다. 아래 이전 실험의 점수와 새 조건을 섞지 않는다.

[critic_clip_ppo.md](critic_clip_ppo.md)의 별도 노트북은37게임 MC PPO-Clip과38게임 평가를 연결한다. 사용자 지시로 KL 벌점·target-KL 중단은 끄며, 성공 시연 CE를 소량 병행한다. hyeonsoo15 버전2의 분기 감사 설정 오류를 고치고 저장된 정책1201에서 버전3을 접수했다. 감사 전 actor 저장으로 완료 update의 유실을 막는다. 대회 연결·Internet OFF·RTX Pro6000을 유지하며 최신 상태는 `.tools/critic-ppo-hyeonsoo15-v3/` receipt/status로 판단한다. 아래의 과거 실험 기록과 구분한다.

### 전체 게임 생성·학습·실플레이 분석

[문맥 복구 구현·11판 평가](context_recovery_results.md)를 완료했다. 초과를 일반 skip과 분리하고 목표·메모리·미완료 하위 작업을 보존해 다음 정상 관측에서 재개하며 실패는 유한하게 종료한다.41개 검사·원본 checkpoint 대조를 통과했다. 정책1194의 자연 초과1건은 main→coach→main→click·추가3명중으로 이어졌고 반복 문맥 fallback은0이다. Target 평균은 높았으나 Memory·Asteroid가 낮아 전체 점수 개선은 미확정이다. 가중치는 동일하며 PPO는 계속 보류한다.

[75단계 재개 완료](realtime_repair_sft_results.md): 정책1185에서9단계만 이어가 정책1194와 두 MSE head를 보존하고 사후48판을 완료했다. 정책1110의 기존48판·고정 loss를 재사용했다. 유효29게임 평균과 Target 실제 점수는 퇴행했고, Tower는 시작만 개선됐으며 실제 처치0/6이다. 조회 후 문맥 초과18회를 확인해 모델 승격과 PPO를 보류했다. 검증된 체크포인트·원본 trace는 `.tools/realtime-repair-resume-v2/`에 있다.

[실시간 입력 교정·Target 실제 정답 MSE](realtime_repair_sft.md)는 정책1110에서 새 SFT/MSE와96판 전후 비교를 수행하는 별도 실행이다. 새 자료28판·언어 학습671행·Target 좌표 학습2,234행을 준비했고, 검증 화면 중복8행은 제외했다. 완료 정책1247의 [dannyahn 공식 제출](policy1247_submission.md)은 이 새 학습과 분리한다. PPO는 계속 보류한다.

새 [처치·UI 결과 연결 교정 SFT](goal_chain_sft.md)는 정책1110에서137단계·전후96판을 완료해 정책1247을 보존했다. [원본 근거와 완료 분석](goal_chain_sft_audit.md): Tower 배치2/6→5/6·실제 처치0/6→1/6, Target START 좌표 일치5/6→6/6이다. 전체 유효 점수와 Target 평균 점수는 퇴행해 기본 정책 승격은 보류한다. 실행 기록·검증된 checkpoint는 `.tools/goal-chain-sft-v1/`에 따로 보존하며 PPO는 실행하지 않았다.

[후속 실패 원인 분석](goal_chain_sft_failure_analysis.md)은 전체 CE의 구문 개선과 실제 배치 정답·좌표의 개선을 분리했다. Tower의 해제 누락·Escape 반복·웨이브 전환 실패, fixed-step 시연과 실시간 입력의 차이, Target의 속도 연결 실패 증가를 원본24판에서 확인했다. Target 추가 snapshot은 모두 시작 전이며 실제 사격 중 추론 시간은 전후 거의 같다. 현재 경로에 좌표 head/MSE가 복원되지 않은 점과 초반6~7초에 치우친 교사 시연의 한계도 기록했다. 분석 도구는 저장된 자료만 읽으며 새 GPU 작업을 시작하지 않는다.

사용자가 요청한 [조작·결과 자료 혼합 SFT](game_outcome_sft.md)는 정책1110 + 새 사람585개 + 기존37게임2,940개로2epoch·882step와 전후168판을 완료했다. [고정 loss·실제 점수·Tower 원본 점검](game_outcome_sft_audit.md): 정책1992는 고정 CE가 감소했지만 유효33게임6개 개선·9개 퇴행, Tower 처치0/6과 반복 증가가 남았다. 기본 모델 자동 교체와 PPO는 보류한다. worker는 `kaggle/game_outcome_cycle.py`, 완료 영수증·검증된 출력은 `.tools/game-outcome-sft-v2/`에 보존한다.

사람 자료의 최신 교체용은 [게임별 조작·결과 SFT](game_outcome_data.md)의 `human_play/sft/game-outcomes-v4.zip`이다. 10게임 학습585개·게임별 검증151개이며, 실제 down/up·유지 입력·이전 상태를 보존하고 화면의 명중·짝 완성·안전한 공개·반사·점수/이동 진행을 선별 근거로 사용한다. `game_unit_data.load_game_units`의 `source_weight`를 실제 행별 CE에 반영해야 한다. 기존 사람 actor 전체를 교체하고 native 37게임·OCR/상대방 보조 자료는 별도로 유지한다. 검증의 독립성 한계·파일 경로·재검사 명령은 해당 문서에 기록했다. 자료 재구성 후 위 후속 혼합 SFT를 별도 제출했다.

사람 Tower의 최신 교체 자료는 [조작 구간 재구성](tower_burst_data.md)이다. `tower-bursts-v7` 학습22행·검증28행은 기존 사람 Tower 정답55/70행을 대체하며, 원본 다른 게임·native 시연과 별도 관리한다. 전용 로더가 제공하는 관찰 대기0.25/조작1.0 가중치를 실제 CE에 반영해야 한다. 새 학습은 시작하지 않았다.

최신 데이터는 [UI 교정·독립 게임 성공 시연](ui_expansion_round.md)의 `.tools/ui-expansion-training-v1.zip`이다. `kaggle/ui_expansion_learning.ipynb`에서 ZIP 또는 펼친 폴더를 연결하면 실행38종·학습37종·SFT2,940행·검증772행의 확장 설정을 사용한다. `find_ui` 교정, Painter v3 전체 화면, Tower 준비 대기와 Diegeist·Phaser 판독기·성공 시연이 포함돼 있다. 실제 Qwen3-VL-4B-Thinking/정책1110에서 시작한 두 GPU 실행의 SFT·전후 평가를 완료했다.

후속 [Kaggle 배포·실행](ui_expansion_kaggle.md)은 각각SFT556step와 전후76판 평가를 완료했다. 일부 점수 개선과 시작 성공률 퇴행이 함께 있어, 비교 결과로 정책1110을 선택한 [분기 교정 SFT](branch_sft_round.md)를 연결했다. 새 학습 시드의 후보4~6개 비교·기존 성공 시연 복습·새 평가 시드의38게임 전후 비교를 사용하며 PPO는 실행하지 않는다.

[모델 후보·도구 행동열 교정](model_tool_branch_sft.md)은 규칙 후보 풀 대신 같은 모델이 기능별 대안을 생성하고, 직접 입력 기준안과 두 대응 시드로 비교한다. 관찰→실험→검증→기억→실제 입력 확인까지 연결된 자료를 추가 품질 조건으로 요구한다. 수집 전용 순서 안내는 SFT 입력과 실제 평가에서 제거하며,8종 집중 수집·37종 복습·38종 평가를 사용한다. 새 Qwen 수집·학습·성능 개선은 GPU 실행 결과로 구분해 보고한다.

현재 모델 후보 실험은 [수집 효율화·검증 시연 우선 SFT](collection_efficiency.md)로 이어간다. 이전 [재생 예산 교정](model_tool_replay_repair.md)의 원래85초 예산 복원은 유지하고, 후속 실행에서 보존한954행·사실 궤적32판을 재사용한다. 후보4개·첫 비교 탈락 시 두 번째 생략·완료 시연 즉시 저장을 지원한다. 별도 시드의 검증 시연을 먼저 모으고, 강한 분기 교정 정답2개와 진행 시연을 구분해 SFT한다. 실제 단계는 `.tools/efficient-model-sft-v1/round-state.json`을 확인한다. PPO는 보류한다.

이전 데이터는 [성공 시연·장르 확장](genre_collection_round.md)의 `.tools/genre-training-v1.zip`이다. 시연이 없던10개와 추가6개에서 native 검증 자료를 수집하고, 기존 자료와 합쳐35종SFT2,682행·검증577행을 준비했다. 실행 환경은36개이며 Cavebots는 평가 전용이다. 이 확장 묶음에는 별도35종 설정 템플릿을 사용한다.

[게임 다양성 확장](data_diversity.md): 별도 묶음에서 실행 환경14개를 추가하고, 새4종의 native 검증 시연140행·검증32행을 수집했다. 기존 시연과 합친 SFT는19종1,854행이다. 기본 노트북의15종 설정은 그대로이며, 확장 데이터에는 통합 묶음의 별도 설정을 적용해야 한다. GPU 학습은 시작하지 않았다.

[수집 최적화·기록 재사용](collection_reuse.md)은 과거 학습 기록에서 SFT284개·검증85개·우열81쌍을 준비한다. 공개 교사 SFT 수집의 조기 선별·검증 결과 캐시·후속 시연 보존과 Dataset SHA 기반 수집 생략을 지원한다. 새 GPU 학습은 실행하지 않았다.

[공개 객체 기반 교정 SFT+PPO](grounded_learning.md)는 고유 학습282개·검증85개로 SFT166단계, 새 PPO18응답/6optimizer step, 실제32판 비교를 완료했다. SFT는 기존 그룹 PPO보다 Memory·Maze·2048에서 개선됐지만 Target 시작 성공은1/2로 퇴행했다. 추가 PPO의 이득은 없어서 정책1110(SFT)을 권장하며 정책1111(PPO)도 보존한다. 주간 GPU 잔여량에 맞춘 `kaggle/grounded_budget_pipeline.ipynb`는 기존 자료·비교군을 재사용해 약66분 만에 종료했고 두 체크포인트 SHA 검증을 통과했다.

[분기 학습 파일럿](branch_learning.md)은 별도 `kaggle/branch_learning_pipeline.ipynb`에서 실행한다. 실제 정책944를 초기화하고 reference258·KL 제어를 유지하며, 실제 궤적의 후보4~6개 비교·Monte Carlo advantage PPO·강제 대안 교정 SFT를 분리한다. [첫24판 비교](branch_learning_results.md)는 개선이 없었고, 유효 PPO 응답1개·2step 및 교정 정답0개로 학습 신호 부족을 확인했다. 기존 전체 게임 workflow와 원본 checkpoint는 유지한다.

앞선 고정 평가: 정책944 가중치를 고정한 [Memory·Target 교정 비교](context_trace_results.md)를 완료했다. 문맥·형식 오류는 최종4판 모두0회였지만 Memory0·0점이 남았다. 이 평가에서는 학습하지 않았으며, 이후의 짧은 분기 학습은 위 별도 파일럿에서 진행한다. 아래는 전체 workflow의 기능 설명이다.

## 전체 배치·신호 안정화·조회 귀속·연속 PPO 기록

아래는 정리 전 README와 파이프라인 안내의 단계별 기록이다. 준비·대기·완료·보류 문구는 각 모델·계정·시각의 상태이며 현재 실행으로 일반화하지 않는다. 실제 단계는 해당 세션 영수증·상태 파일·원본 로그를 확인한다.

현재 요청은 [정책230601 추가3라운드 PPO](credit_long_ppo.md)다. hyeonsoo15의2라운드 이후 flowkite의1라운드로 이어가며 매 업데이트37게임·98판·전체 유효 호출을 유지한다. 각 업데이트 체크포인트와 학습 상태를 보존하고, 기존3개·새3개 시드의4게임24판으로 비교한다. 실제 실행 상태는 `.tools/credit-long-ppo-v1/continuation-status.json` 및 각 세션의 영수증·로그가 근거다.

최신 [조회 귀속·Memory 교정 결과](verified_call_credit.md#완료-결과)는 정책230601·98개 계획·전체 배치1회·사후12판 평가까지 완료됐다. 이번 gradient SNR3.477·분할cosine0.714이며 Memory가 직전0·0·0에서2·1·0으로 회복했다.12쌍 평균은0.045588로 직전220501보다 높지만 시작200420보다5.3% 낮아 전체 개선으로 판정하지 않는다. 체크포인트11파일 SHA·감사ZIP CRC를 확인했고 자동 추가 학습·승격은 하지 않는다. 아래 준비·실행 중 문구는 이전 진행 기록이다.

최신 작업은 [조회 귀속·Memory turn 교정 PPO](verified_call_credit.md)다. 조회의 미래 team return을 제거하고 검증된 클릭 연결에만 제한된 credit을 주며, Memory의 실제 pair·틀린 짝·무효 반복 입력을 분리한다. 기존99개 trace에서 조회84개 중25개가 받던 양의 미래 보상을 근거 없는 credit으로 유지하지 않았고, Memory pair 보상0.125는 보존했다. 같은200420·98개 계획·1step 조건의 노트북을 준비하며 실제 접수·학습·평가 근거는 `.tools/verified-credit-ppo-v1/`에 둔다. 인과적 COMA나 성능 개선을 구현 완료만으로 주장하지 않는다.

최신 [저비용 신호 안정화의 실제 결과](low_compute_signal_quality.md#후속-완료-결과)는 정책220501·98판·전체 배치1회·사후12판 평가까지 완료됐다. loss−0.02109, gradient norm0.0672이나 추정SNR0.198·분할cosine0.121로 안정성이 충분하지 않았고, 실제 평균 점수는 시작200420 대비65.4% 하락했다. Memory는0·0·0으로 퇴행했다. 체크포인트11파일 SHA·감사ZIP CRC를 검증했으며 후속 정책을 개선 모델로 승격하지 않는다. 아래의 준비·대기 문구는 해당 실험의 이전 진행 기록이다.

최신 변경은 [저비용 PPO 신호 안정화](low_compute_signal_quality.md)다. 과거 scale 고정·확대 상한4배·검증된 공개-state CPU baseline·게임 간 gradient 진단·실제 업데이트 이동량 검사를 연결했다. CPU 시드 분리 실험에서 advantage95백분위3.604→0.7256, 절댓값3초과365→22호출이며 추가 모델 호출은0회였다. baseline은 모두 검증 미달로 아직 적용하지 않는다. 현재 전체 배치 PPO의 평가를 보존하고 완료·회수 후98판 예산의 후속1라운드를 준비·접수하도록 구성한다. CPU 수치와 실제 게임 성능 개선을 구분하며 최신 증거는 `.tools/signal-quality-ppo-v1/`에 둔다.

최신 변경은 [성공 개수 제한 제거와 전체 배치 PPO](ppo_batch_stability.md)다. 기존98판·37게임의4,033유효 호출을 한 optimizer step에 누적하고, 시드별 실제 gradient 분산·두 시드 묶음의 방향 일치도·ESS를 추가 측정한다. 성공 수는 관찰 지표이며 업데이트를 막지 않는다. 정책200420과 원래 보상·행동 확률을 유지한다.120개 검사와 독립 startup을 통과했으며 최신 접수·실행 상태는 `.tools/full-buffer-ppo-v1/` 기준이다. 아래 성공 문턱과 추가 Target 수집은 대체된 이전 실행 기록이다.

최신 요청은 [보상·critic·potential·replay를 수정한 짧은 PPO](guarded_outcome_ppo.md)다. 정책200420에서 시작해 매 라운드37게임 기본74판과 Tower18판·Target6판을 추가 수집한다. 검증된 성공 시드가 두 게임 각각2개 이상이어야 전체37게임을 포함한 업데이트를 수행하며, 실패 판도 보존한다.114개 검사·실제 브라우저 검사를 통과했고 실제 접수/진행 상태는 `.tools/guarded-outcome-ppo-v1/`의 영수증과 로그에서 확인한다. 아래200422 완료 결과는 이전 실행이다.

첫98판은 Tower성공4시드·Target성공1시드로 끝나 PPO0회에서 정상 보류했다.98개tensor 버퍼·체크포인트를 검증하고 재사용하면서 Target24판만 추가하는 [후속 실행](https://www.kaggle.com/code/hyeonsoo15/gga-guarded-target-continuation)을 2026-12-31 09:37:09 UTC에 접수했다. 성공 문턱·37게임/업데이트·동일3시드 비교를 유지하며, 최신 상태는 `.tools/guarded-target-continuation-v1/`의 영수증과 로그가 근거다.

최근 [전체 게임 PPO의 완료 결과](outcome_cost_ppo_results.md)는 정책200420→200422,148판 수집·PPO12회·동일3시드 사후12판 평가다. Target·Tower·Asteroid 점수는 낮아졌고 Memory는 같아 전체 개선은 확인되지 않았다. 실제 Tower 배치2→1·처치점수34→20을 trace로 확인했고, 최종 체크포인트11파일 SHA와 감사ZIP CRC를 검증했다. 현재 추가 학습이나 기본 모델 교체는 하지 않았다. [당시 설정과 수정 이력](outcome_cost_ppo.md), 원본 기록은 `.tools/outcome-cost-ppo-v2/`에 보존한다.

[PPO 퇴행 원인 감사](outcome_ppo_failure_audit.md): 148판의 보상·advantage를 재계산해 총보상 누락은 없음을 확인했다. Tower의 미시작 역유인·처치 성공 자료0판, Target의 두 번째 라운드40호출 전부 음의 advantage, 부정확한 critic과 replay 초기 우선순위 문제를 원본 trace로 분석했다. Potential의 보존식은 맞지만 baseline 버전 정합성과 품질 검증이 부족했다. 새 학습은 시작하지 않았다.

### 파이프라인에 기록된 앞선 구성

현재 요청은 [정책230601의 추가3라운드](credit_long_ppo.md)다.37게임·98판을 매 업데이트에 포함하고, 두 계정의 GPU 잔여 시간을 이용해2+1라운드로 순차 재개한다. 기존·새3시드씩 총24판의4게임 평가를 수행한다. 체크포인트·optimizer·critic·신호 통계·replay를 검증해 이어가며 최신 접수·학습 상태는 `.tools/credit-long-ppo-v1/`의 기록을 따른다.

최신 작업은 [조회 귀속과 Memory 입력 결과 교정](verified_call_credit.md)이다. 과거 trace 검증 뒤 정책200420에서37게임·98개 계획의 짧은 PPO를 준비한다. 실제 상태는 `.tools/verified-credit-ppo-v1/`의 영수증·실행 로그·같은3시드 평가로 판단한다. 아래 완료·대기 문구는 앞선 실험 기록이다.

최신 작업은 [저비용 신호 안정화 후속 실험](low_compute_signal_quality.md)이다. 실행 중인 전체 배치 PPO는 그대로 끝내고, 회수된 같은 시드 평가로 시작 모델을 고른다. 고정 historical scale·검증형 CPU baseline·gradient 충돌/업데이트 진단을 적용한98판1라운드 노트북은 `.tools/signal-quality-ppo-v1/`에서 관리한다. 초안 준비와 실제 GPU 접수는 receipt로 구분한다.

최신 실행은 [성공 개수 제한 없는 전체 배치 PPO](ppo_batch_stability.md)다. 정책200420의 기존98판·4,033유효 호출 전체를 한 step에 사용하고 독립 시드별 gradient 안정성을 측정한다. 첫 업데이트 전에 성공 수집을 추가 요구하지 않는다. 실제 상태는 `.tools/full-buffer-ppo-v1/`에서 확인하며 아래 성공 문턱·Target 추가 실행은 이전 기록이다.

최신 작업은 [수정한 짧은 PPO](guarded_outcome_ppo.md)다. 정책200420·게임별 critic 품질 gate·동기화한Φ/baseline·게임별 비용 예산·분리된 replay pool·모델 직접 성공 수집을 연결한다. 첫98판은 Tower 성공4시드·Target 성공1시드로 PPO0회에서 보류했다. 자료를 재사용해 Target24판을 추가하는 후속 실행을 접수했으며, 최신 상태는 `.tools/guarded-target-continuation-v1/`에서 확인한다. 실패도 유지하며 각 optimizer step에37게임을 포함하고 같은3시드에서4게임 전후를 비교한다. 아래는 이전 실험 이력이다.

최근 [전체 게임 PPO 실행](outcome_cost_ppo_results.md)은 정책200422·optimizer12회·사후12판 평가까지 완료됐다. Target·Tower·Asteroid 점수는 낮아졌고 Memory는 같았다. 최종 체크포인트11파일과 감사ZIP 검증을 마쳤으며, 현재 추가 학습이나 자동 모델 승격은 하지 않는다.

[퇴행 원인 감사](outcome_ppo_failure_audit.md)에서 보상 합계·potential·on-policy replay의 실제 연결과 호출별 advantage를 재현했다. 보상 순서·critic 품질·성공 자료 부족·replay 우선순위의 문제를 분리했으며, 감사 도구는 `scripts/audit_outcome_ppo_failure.py`다. 이번 조사는 학습 설정 변경이나 새 GPU 실행을 포함하지 않는다.
