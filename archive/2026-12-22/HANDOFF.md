# 2026-12-22 最新: Internet OFF / 모든 가용 게임·도구 노트북

사용자: data ZIP/폴더 위치로 읽기, Internet OFF(설치는 사용자가 설정), Tower 전용 대신 전게임+여러tool. 사용자가 기존 bundle폴더 전체를 Kaggle GGA data Dataset에 업로드한 스크린샷 제공. 실경로미확인이라 /kaggle/input에서 gga-rendered-sft-v1/v2 manifest 자동탐색, 폴더/ZIP둘다지원. 새 주파일 kaggle/multigame_tools_offline_rtx_pro_6000.ipynb(16cells/232350bytes). 기존 bundle 재업로드 불필요, 새 nb만 교체. GPU는 직전 사용자 승인 RTX PRO6000 / BF16. 브라우저조작/upload/실학습이번턴없음.

새 독립 kaggle/train_multigame.py + multigame_data.py, config/kaggle_multigame_sft.json, 재생성 scripts/build_kaggle_multigame.py. nb에코드/기존공개도구5모듈/gga protocol inputs lockstep 포함. 기본pip실행안함, 선택시로컬wheel --no-index --find-links만; HF/PIP/WANDB offline 강제, from_pretrained local_files_only True, 실제localMODEL_DIR만허용. model없으면실패,HubID다운로드안함. 기존학교가중치없어 MODE fresh/base명시유지.

기존640행을공개request+target내용으로dedup624native행, 실제tool재생성434행합쳐1058행. 전게임7종(Tower293/Ast226/Memory188/Target92/Maze96/Pong94/Breakout69). host10종(vision/effect/input_program/wait_change/notes/object_action/track_paddle/navigate_maze/hold_pointer/release_inputs)모두정답포함. main993/coach22/critic24/skill16/perceive3;act451/tool479/call63/return65. 리플레이 native_event_verified=False + public_tool_replay/source_native_event_verified/tool_call_verified증빙, native새성공이나PPO리워드아님. tasks명시,실제publictools호출/현재ID선택/잘못된ID회복/중복조회양보/notes읽고값사용/순수픽셀변화; 미래프레임조작없음.

game_balanced schedule은각게임모든행포함후작은게임반복→293*7=2051라벨/65batch round.8192token상한/global32/LR1e-6/KLbeta.02 oldtarget.02/5stepatomic저장/조건일치resume. 기존7게임자료만있으므로 '전체15게임학습'주장금지. Invaders/Gravity/Laser/Dive/Mines/2048/off_line/Blarglike8종누락. Cavebotsheldout유지. coverage.json항상누락표시;REQUIRE_ALL_15_TRAIN_GAMES=True면전부있어야실행. 추가호환정답폴더ZIP연결시병합가능. 원본게임코드를정답으로간주안함.

로컬실제bundle변환/공개도구재생검증1058행Passed; tests.test_kaggle_multigame7 + 기존kaggle_sft9 총16Passed, Ruff/compile. .tools/kaggle-multigame-v1/data-v3 및 verification.json증거. failed data/data-verified부분빌드폴더는보존,학습용은data-v3만. GPU/모델로드/실게임평가안함. docs/kaggle_multigame_offline.md 및README최신링크. 아래A6000/인터넷설치안내는이전버전.

# 2026-12-22 준비 완료: RTX A6000 노트북 SFT

사용자 지시: Kaggle 학습 준비 → notebook으로, RTX A6000 기준. 주 실행물 kaggle/tower_sft_a6000.ipynb(15cells/코드내장), config/kaggle_tower_sft.json(A6000 이름검사/BF16/NF4/globalbatch32/LR1e-6/4round), kaggle/train_sft.py 독립실행기(legacy training 소스 수정없음). RTX A6000 1/2장 manual SUM gradient, 동일global response-token denominator. full640분포CPU캐시 대신 batch별 reference/old 계산. 실제GPU실측없음.

로컬원격가중치없음 유지. notebook 기본 MODE=fresh/REFERENCE_KIND=base 명시: Qwen3.5-4B에서 새학습, 기존1474/정책71실험재개가아님. --initial-checkpoint는 복구한학교가중치+policy71(정해진SHA) weights-only/newAdam/curriculum; --resume은새Kagglecheckpoint optimizer/scaler/cursor/rankRNG/old-anchor/data+code+dtype+world identity검사. ref71없으면 기본오류, --fresh --base-reference를명시한경로만 basefrozen을사용. KLbeta.02/oldtarget.02 responseCE. 기존 좌표head/vision학습안함, 게임평가없음.

5optimizer업데이트/round경계/정상budget·signal에서 atomic checkpoint, 최신2개이상보존. frozen71 원본바이트포함(또는base표기), adapter/training.pt/old_round/processor/metadata/SHA. /kaggle/working/gga-sft 출력을 Save Version으로 보존해야 다음세션재개가능; 강제kill은최근주기저장까지만. 학교 learner.pt를 새optimizer로묵시로드금지.

scripts/prepare_kaggle_sft.py가기존640행manifest/SHA검사→학교동일request_for로실제프롬프트재구성→publicimage/JSON만export. .tools/kaggle-sft-v1/bundle.zip **21,617,203bytes**,517pinnedfiles/640rows. 데이터 SHA 81dd1901c32d9b1fafa42e8f03823e71ecd49e3020d75cf18165ca1a27057b6e. 코드/nb/config/docs+data만포함,원본Qwen/ref71/1474가중치미포함. 기존bundle출력존재하면새--out사용. Notebook DATA_DIR mount수정후실행;코드가nb안에있어clone불필요.

CPU tests/test_kaggle_sft.py **9검사통과**: data SHA/경로·split·검증·정답누출,2rank표집/cursor,partial save/보존2/변조,ref71SHA/재개identity,이미지/EOS/길이무절단,serial/shard CE+KL gradient1e-12등가,nb코드일치·셀syntax. Ruff/py_compile/실제bundle --fresh --base-reference --check/ZIP CRC+전체SHA통과. .tools/kaggle-sft-v1/verification.json 증거. 실제A6000/Kaggle학습/모델다운로드/upload/commit/push는하지않음. docs/kaggle_sft.md/README갱신.

# 2026-12-22 조회: 원격 인증 실패, 로컬 SFT3라운드 기록 보존

최신 runs/tower-hold-sft-v3의 실제 현재 상태는 미확인이다. GitSSH/Node로 기존 dshs-7e5eb360 재접속 시 exit255 Permission denied(publickey). 세션 종료/데이터 삭제를 단정하지 말 것. 아래 running 서술은12/18 과거 상태. 학습 재시작/모델변경 없음.

로컬 .tools/tower-hold-v3/local-latest.json 마지막 heartbeat 2026-12-18 17:07:35KST. SFT3라운드 reports(15+20+20=55Adam step), policy1472/1473/1474, loss.5320309/.4613641/.4060908. 첫round oldKL.0227747>target.02 조기종료라3full epochs 아님. reports weights_changedTrue/ref71unchangedTrue. before16/after0, 실게임개선미확인. 로컬에 trained .pt/.safetensors 없음; 정책번호/SHA만으로 복구불가. 원격final/success-warmup checkpoint존재는접속복구후조회. docs/tower_hold_sft_results.md 및 .tools/tower-hold-v3/recovery-audit-20261222.json 증거. 기존시연640/images/config/source/baseline/json은C:보존.

# 현재 실행: Tower・Asteroid hold SFT (2026-12-18)

현재 로컬 C:\Users\HOME\Documents\GitHub\Generalist-Gaming-Agent, 서버 dshs-7e5eb360:/home/kasm-user/Generalist-Gaming-Agent. 최신 run은 **runs/tower-hold-sft-v3**, owner1712491/worker1712494. PID와 상태는 재조회. source590개/preserved100개 pin 중이므로 소스·설정·데이터 편집/중복 실행 금지. 기존 Memory PPO는4그룹/40 Adam step, 정책1471/final 저장·정상종료, source75/model100 SHA보존True. Memory [1,0,1,0] 회복없음. docs/memory_ppo_v1_results.md 최종 갱신.

새 hold_pointer는100..5000ms native sequence+명시적 빈 입력 해제, release_inputs 중단; native click100ms 유지. 공개 조작설명 기반 contextual 도구목록. Tower selectBuild 토글 교사수정(Escape→1→배치증가검증).12Tower시연 전부6towers/2waves/kill150/lives20, viewport4종 고정맵;16Ast새시드 검증성공+새Memory4/Target4+기존Pong/Maze/Breakout복습.640행 Tower240(실행192),Ast160(hold112/start16/taskrelease8),Memory128,Target32,Pong32,Maze32,Breakout16. main574. 실제processor전체검사Passed maxprompt3771/target73. .tools/tower-hold-v2/data는 현재v3가pin한 데이터이므로 편집금지.

config/tower_hold_sft_v3.json supervised_only, groups=[] **SFT만**, freshAdam LR1e-6 CE4회, ref71beta.02/targetoldKL.02/frozen1080, GPU2. parent1471 weights bcef7a2f0d48fa4d771c139e0d0552f714804ea4f00ce016433330405bac16f8, freshAdam0/rankRNG2 확인. before16→CE→checkpoint→after16.8games2seed1665001/2,Tower/Maze/Pong120s others60.전후같은새runtime. 모델개선은 아직 평가전이며시연성공을혼동금지.

v1 표집교정 위해 사전평가중 중단(학습0);v2 사전Maze에서정책NewMaze리셋을무결성실패로검출(학습0).v2 source589/model100보존True후SFT평가에서완료무효판은정규화0/원본보존하도록수정.PPO는여전히무결성실패중단.새v3실행중.74회귀+마지막수정후관련54회귀통과.로컬66구현소스서버SHA일치,데이터/증거560파일SHA확인.원본실패폴더/스냅샷보존.

서버 .tools/tower-hold-v3/watch.py/report.py(읽기전용)가comparison.json생성; 로컬Pythonw48064 .tools/tower-hold-v3/fetch_results.py가30s마다C:docs/tower_hold_sft_results.md갱신하고완료+paired+보존검증후종료.GitSSH는Node상속환경필요,직접PowerShell실행ProxyCommand exec오류. docs/tower_hold_sft.md 설계·재현·한계.큰checkpoint는서버.현재단계는상태파일재조회.자동승격/commit/push/신규수집없음.아래 실행중 서술은 이전 이력.

# 현재 실행: 정책1467 Memory 포함 PPO (2026-12-18)

최신 사용자 지시: Memory도 PPO에 포함하고 Tower/Asteroid 정체 원인을 점검. 기존 v2를 STOP 그룹 경계 저장+사후32평가 후 정상종료 확인: 최종1467/41그룹164플레이/PPO256Adamstep. source/data285·보존99파일 SHA 검증 True를 기록한 뒤에만 새 소스를 적용했다. v2 최종 Memory[1,0,1,0] 평균.5쌍(1422시5.25, SFT후2.5), Maze4/4완료, Target평균153.75/Cavebots4판미시작. 전체8게임 .206398→.164092로 퇴행, 자동승격 없음. C: docs/local_delta_1422_results.md와 비교JSON을 최종 결과로 수동 갱신했다.

새실행 `runs/tool-memory-ppo-v1`, owner1665054/worker1665057, 두 A6000. source75·기존checkpoint100파일 pin. 부모1467 weights29ce47ab1648a282d398d00c822b50dd6d19a88c01b64e369badde49b7b47771 동일 확인. optimizer496state/maxstep256/digest85c649614cbb603b12b7ac4c0bec7fa02c1206449df895a9ddfddee4fdcec239·rankRNG2를 그대로 복구, resetFalse/추가SFT 없음. unchanged reward units/KL/LR 검증 후 continuation 허용. 첫 Memory G4 4판 완료·pair delta valid 확인 후 양 GPU PPO_BACKWARD/PPO_STEP 실제 진행을 확인했다. 그룹 원자 커밋 전의 minibatch와 완료 그룹 수를 구분하고 최신 서버를 조회할 것.

config/tool_memory_ppo_v1.json: Memory→Maze→Pong→Memory→Asteroid→Breakout→Tower ×6, 최대42G4/168플레이. Memory12그룹48판, 기존5개 각각6그룹24판. Memorytrain120s/eval60s, Maze240/Pong120/나머지60. train1641000..41/eval기존1625001..4. Memorynativepair증가만local(.125/.05=2.5units), 전체G4성과도사용. reference71 beta.02/oldtargetKL.02/clip.2/2epochs/LR5e-7/frozen1080/GPU2 유지. 8h상한·마지막평가1h예약·그룹원자저장·자동승격없음.

정책1467의 완료된 after32판을 새 before로 **명시 재사용**. weight/runtime/seed/sampling1623000/reader·actor source SHA 검증, 다른 경우 거부. 새before플레이라고 주장하지 말 것. 변경한 trainer baseline분기/준비·테스트파일만 inference비교에서 제외. 이후같은32판을새로플레이. tests/test_memory_ppo 포함68회귀+Ruff 통과. optimizer원본CPU재계산·C:source75동일SHA근거 .tools/memory-ppo-v1/{optimizer-proof,local-mirror-check}.json. 실행 중 pinned source/config/기준평가 파일 수정 금지.

Tower/Asteroid 감사: .tools/memory-ppo-v1/failure-audit.json / docs/tower_asteroid_diagnosis.md. Tower32판시작12/타워0개31/실제처치전부0/positive local0, 선택·설치·wave 순서 실패 및call반복. Ast36판track_paddle235/vision281/Space48/이동sequence3, 기본사격은left mouse hold. 피해162interval중68이시작클릭owner에계속귀속(후속idle책임누락). score localunit+56.86 대비damage−573, 과도한피해스케일/무행동귀속·도구편향의결합. 종료미실행tail제외 native입력오류0. 이 원인 교정 코드는 이번에 바꾸지 않았고 Memory포함설정·재개/검증경로만 적용. 고정step native Space vs문서화left사격/이동CPU대조는 .tools/memory-ppo-v1/control-smoke.{log,json}; Qwen평가로혼동금지.

서버 read-only watcher1665055가 .tools/memory-ppo-v1/report.py로 comparison.json 작성. C: pythonw fetcher37968(.tools/memory-ppo-v1/fetch_results.py)가30초마다JSON·docs/memory_ppo_v1_results.md 갱신(10h상한,complete+paired+보존검증 후 종료). Node상속SSH환경 필요. 새 상태질문에는 owner/run/rank상태를 서버에서 조회. docs/memory_ppo_v1_experiment.md 참고. commit/push/대량다운로드/패키지설치없음.

# 이전 실행: 정책1422 owned-local delta PPO v2 (2026-12-17)

사용자 지시로 국소 advantage·Maze 제어/시간창·도구 목록·optimizer scale 수정 후 새 실행 `runs/tool-local-delta-ppo-v2`를 시작했다. owner1517275/worker1517278, GPU2장. 실제 최신 상태는 서버 owner-state/run-state/rank state와 C: `.tools/local-delta-v2/comparison.json`, docs/local_delta_1422_results.md를 조회한다. 실행 중 pin source/config/data 편집 금지. 아래 정책1417/v3 서술은 과거 이력이다.

시작 확인: 두 A6000 모두1422 로드, initial-state weights9c747bb7f39428d432da1fda709a65962af8500685714864d6f99249c95326d7 원본 일치. rankRNG2 복원, Adam state0/maxstep0로 의도적 초기화(옛moment 파일보존). 최초 확인은 phase=before·PPO/SFT gradient0이므로 실제 gradient 진행과 구분한다. baseline32→성공 CE256행×4(LR2e-6)→after-warmup32→fresh PPO Adam→50G4(200play)→final+after32 자동 진행. 8h상한·최종평가1h예약. reference71 beta.02/old-policy targetKL.02/clip.2/2epochs/LR5e-7/frozen1080 유지. 모델 자동승격 없음.

local_delta.py: 실제 소유 구간만 합산, parent/child event 질량분할, signed 공통scale로 왕복0보존. 실패tool/fallback의 잘못된 local 귀속 제외, invalid global0+cost. 전체성과 standardizedLOO별도, 국소 .5가중. 모든 life/실점 및 Maze 누적collision 반영. navigate_maze는 publicpixels만으로 최대16tap+release, 모델이 선택한다. main/skill user도구목록과system 일치. Maze train240s/eval120s. 기존 v3 전진68건 진단 새target68양수. live sequence 벽3회 정확계측·private actor비노출. 최종64회귀+Ruff통과(server tests-final.log), CPU2rank CE/PPO 분리 검증.

성공19episode/19trainseed·5194행 원본 서버보존. 희귀 성공tool 우선표집256행(7544출력token, main162/coach35/critic20/perceive20/skill19), navigate31/track52/call35/return94/직접action44. 모든256 현재prompt/이미지processor 인코딩검증. 선택자료212파일 C: .tools/local-delta-v2/success 에복사SHA확인. source/data285파일 서버·C: 동일 pin, 기존모델99파일 보존 pin. train1621000..49 / demo1622000대 / eval1625001..4 분리. 교사/고정step 성공이지 Qwen 개선 결과가 아니다.

서버 read-only watcher1517276(.tools/local-delta-v2/watch.py)이 3단계 원점수/충돌/거리/득실점/처치/도구/지연/최종보존검증을 comparison.json에 자동작성. 로컬 pythonw fetcher27684가30초마다 C: JSON·결과문서를 자동동기화, ownercomplete+paired32/32+보존검증 후 종료(10h상한). Node에서 물려받은 SSH ProxyCommand 환경 필요, 일반PowerShell GitSSH는 exec오류. UTF8명시. 새 상태질문에는 매번 서버조회. config/tool_delta_ppo_1422_v2.json·docs/local_delta_1422_experiment.md 참고. commit/push/대량collection/패키지재설치 없음.

# 이전 실행: 정책1417 delta PPO 파일럿 (2026-12-17)

**사후감사 완료:** docs/delta_ppo_audit.md 및 C:/서버 .tools/delta-audit-v1/{audit,alignment,weights,sample-targets}.json. 실제snapshot으로20판delta/credit/전체성과/target평균std 전부재계산일치, rollout.pt20개 sampleID/token 및2rank manifest중복누락0/sourcepin오류0. 618응답중608유효,11987출력token,2epochs23974position노출,44Adamstep이나5rolloutbatch/고유game-seed5개뿐. 618응답모두main/opact,명시hosttool/subagent0.

핵심문제: owner 필드는기록하나partial은anchor부터끝까지모든delta의MC합(gamma1/valuebaseline없음)으로owner필터없음. Maze240target전부음수,즉시올바른전진68개도전부음수. train최단147칸인데120초에60단일tap(간격2초)만실행→이경로로성공불가능. Breakout4후보모두50점/Space반복, Pong4후보전부0대10, 이3게임475/608응답globalLOO0. paddle요청241모두systemtracker있지만user host_tools_available에서누락,가능상태223회인데호출0. Ast23피해eventpenalty정상이나12event소유자A양수(원점수global우세), 이동키0. Pongcap.2탓40실점중8무벌점. LoRA496tensor모두변화/상대L2 .01421%, 최종Adamv99.986%옛state감쇠분·최근gradientRMS이전4.9%추정. KLearlystop0,하드KL가훈련막은것아님. 수학적MC자체오류로단정하지말고의도한국소교정미흡+baselining/scale/탐색/시간창문제구분. 코드수정/재학습은아직안함. 결과26.8%가순수학습효과란인과확정도2seed로못함. 다음순서owner-local/nstep/value→완료가능제어/horizon→prompt/양성탐색→optimizer대조→seed확대.

**완료: tool-delta-ppo-v3 정상종료, 최종정책1422 runs/tool-delta-ppo-v3/final.** owner1487947 complete/returncode0, worker1487948 종료 확인. 5그룹20학습 모두updated=True, 추가Adam44step(4+16+6+12+6), 전후16+16평가 완료. max 그룹평균oldKL .000712142<.02, earlystop/skip없음. 기존소스65/보존모델100 SHA 전부일치, reference71/frozen1080 유지. 최종weights digest9c747bb7f39428d432da1fda709a65962af8500685714864d6f99249c95326d7.

전체8게임 평균 .177220→.224666(+26.77%)이나 학습대상5게임 .046951→.044799(−4.59%). 개선은Target1249/1233→2002/1670 및Cavebots미시작2판→56/56초에집중. Maze0/0그대로/벽충돌35,32→37,34; Pong본인0/0그대로 상대10,7→10,8; Breakout115,50동일; Asteroid790,820→770,860·남은목숨2,3→2,2; Tower원점수50,0→0,0이나실제처치전후0이라전의50은wave보너스. Towerpartial−.075→−.0125지만처치향상없음. 2seed 자체실시간평가, 일반화/인과개선확정금지. 자동승격/추가학습안함. docs/delta_ppo_1417_results.md 및 experiment.md/C: .tools/action-delta-launch-v1/comparison.json 갱신. 아래 실행중서술은이력.

최신 관측: v3 정상실행, 사전16판 완료·유효 첫 Asteroid 그룹1/5 완료·추가Adam4step·정책1418 group-0 저장 확인. 평균oldKL .000344488<.02, early_stop없음. 현재 Maze 그룹1 두번째wave 후보2/3 플레이. 사후평가0/16, 개선결론 아직없음. 자동 local fetcher PID38800(자기Pythonw)에는 Node에서 물려받은 SSH ProxyCommand 환경이 필요하다(일반 PowerShell에서 GitSSH실행 시 ProxyCommand 'exec' 오류). UTF-8 decode 명시. .tools/action-delta-launch-v1/fetch_results.py가30초마다 JSON/문서를 C: docs/delta_ppo_1417_results.md로 갱신하고, owner complete+paired16/16+weightsSHA+보존검증 모두갱신되면 종료한다. 서버 read-only watcher1488490은 report.py로최종원점수·partial·보존100/source65검증한다. 새 학습에 손대거나 다시launch하지 말고 다음상태질문시조회. user최신'지금은?'에상태응답하고백그라운드학습/자동평가계속진행.

**최신 실행은 tool-delta-ppo-v3, owner1487947.** v1(terminal뒤Breakout재시작)/v2(Target종료직전클릭경쟁)는 사전평가에서 실패, 업데이트 둘다0회. 원본1417 그대로. 종료capture가드/terminal latch/입력직전terminal gap의 이전제어귀속 및 late응답마스킹 구현, 실제Target guard_smoke 통과/서버52회귀 통과 후 v3 fresh before부터 실행 중. 현재 source65 pin되어 있으므로 수정금지. 실제상태는 서버조회. 새 config/tool_delta_ppo_1417_v3.json을 C:에 보존. 자동 read-only watcher1488490이 .tools/action-delta-launch-v1/report.py로 comparison.json 갱신. 초기 GPU학습 전 평가 중이며 개선결과 아직 없음. 아래 v2/v1 서술은 재시도 이력이다.

사용자가 기존 학습 저장·중단 후 최신 모델로 GPU2장 delta PPO와 개선 평가를 지시했다. tool-grpo-long-v1/STOP을 기록해 그룹370까지 마친 뒤 attempt-0/checkpoints/final 원자 저장·정상종료(stop_requested)를 확인했다. 최종1417, 시도371/유효238, Adam1583step·496entries·rankRNG2. old source76개·checkpoint5개 SHA 확인 후 원본을 .tools/action-delta-launch-v1/server-before에 보존하고 새 코드 적용.

현재 runs/tool-delta-ppo-v2 owner1457939/torchrun1457940, 실제프로세스상태는 재조회. v1은 사전Breakout에서 native terminal 뒤 재시작을 integrity 검사로 검출해 실패, 업데이트0회. 실패기록 보존 후 delta모드 native terminal 중단을 구현·추론중종료 회귀추가·서버38테스트 통과, 같은 부모1417에서 v2 fresh before로 재시작. initial-state.json의 weights e3aacb2b0f445afeb9dfee2c64248a9d25651a3bb6b65a818b6637497e217a4e/Adam f52d71a13d77405722fa48f618812cf23c77c9176ef01a7803347bc18edb0e0c가 원본 CPU해시와 일치. 초기 작성 시 사전평가 중. 원점수/부분점수 개선은 아직 결론없음.

실제 config/tool_delta_ppo_1417_v1.json은 train5게임G4 총20플레이 + eval8게임2seed 전후32판. seedtrain1601000..4/eval1605001/2, MazePong120s/others60. reference71/clip.2/targetKL.02/beta.02/epochs2/LR5e-7 고정. 사전검사 source65/preserved100, 서버37회귀 통과. 변경 소스는 현재 새run에 pin되어 있으므로 실행 중 편집 금지.

non-long runner의 run-state.updated_groups는0에 머물 수 있다. 실제 진행은 rank-0/group-*.json update.updated/optimizer_steps 및 정책번호로 집계할 것. .tools/action-delta-launch-v1/report.py는 전후원점수·피해/충돌/거리/partial비교를 comparison.json에 기록한다. 원본대비 partial만 좋아졌는지도 확인. docs/delta_ppo_1417_experiment.md. 큰 체크포인트는 서버에 두고 설정·증거·결과 JSON은 C:에 가져왔다. 아래의 '기존장기실행중/서버미적용'은 과거 기록이다.

# 후속 구현: 전체 성과 + 행동별 delta PPO (2026-12-17)

현재 C: 저장소에 action_delta.py/delta_telemetry.py, opt-in rollout/GRPO runner/prepare 연결, scripts.prepare_delta_ppo 및 config/tool_delta_ppo_v1.json을 구현했다. 전체 outcome leave-one-out advantage +0.25×귀속 시작 이후의 bounded MC return−own cost. gamma1/clip.2/epochs2/LR5e-7/reference71 beta.02/targetoldKL.02 유지. learned value/GAE 없음. 기본 GRPO 동작 유지.

Maze signed shortest-distance progress(키 포함 BFS)·벽 충돌, Asteroid/Breakout 목숨 손실, Pong 실점, Tower 처치·기지 피해·정지 계측. private reader serve-time hook으로 actor 관측/원본 자산에 정답을 넣지 않음. 리셋·목숨 복원·메뉴 복귀·계측 누락/단절 등 그룹격리, 비용만 다른 동률은 업데이트안함. 실제 제어 이전 조회는 이전 hold의 성과를 받지 않음. 호출/반환 체인과 deferred tool lease 귀속, 포기한 도구의 미래 성과 제외.

50테스트/Ruff 및 CPU2rank·직렬 등가 통과. 서버 .tools/action-delta-validation에 검증용 두 모듈만 staged; 저장6판 replay, 실제 Maze 왕복0/벽−.002, Tower Space pause−.025, private 비노출/자산 manifest 유지 확인. C: .tools/action-delta-validation/validation.json에 결과·SHA 보존. 모델 로딩 preflight/새 GPU 학습/점수 A/B는 아직 안함.

**서버 실행 소스에는 이 변경을 복사하지 않았다.** 현재 장기 run의 owner가 살아 있음을 확인했고 임의 중단·재시작하지 않았다. 다음 적용 시 불변 체크포인트·정책번호를 명시해 새 config/run/source pins를 준비할 것. 기본 제공 설정은 비교 기준1179에서 시작하는 5게임 G4 파일럿(20학습/전후20평가), 최신 모델 재개 설정이 아니다. 자세한 CLI·한계는 docs/hybrid_delta_ppo.md.

# 현재 컴퓨터의 작업 경로 및 코드 동기화 (2026-12-16)

사용자가 현재 컴퓨터의 기준 경로를 `C:\Users\HOME\Documents\GitHub\Generalist-Gaming-Agent`로 정정했다. 아래 이력의 D: 경로는 다른 컴퓨터에서 작성한 과거 기록이다. 앞으로 로컬 명령·읽기·편집·저장은 C: 저장소에서 수행한다. D: 연결을 기다리거나 작업을 D:로 돌리지 않는다.

서버 최신 소스·설정·문서 234개(약 2.19MB)를 이 C: 저장소에 복사하고 SHA256을 확인했다. 기존 로컬 파일은 `.tools/local-sync-C-v1/backup`에 보존했고, 전송 목록·해시·검증 결과도 같은 폴더에 기록한다. AGENTS.md·README.md·이 인계의 로컬 경로 안내는 C: 환경에 맞게 수정한 의도적 차이이다.

진행 중인 학습은 `dshs-7e5eb360:/home/kasm-user/Generalist-Gaming-Agent/runs/tool-grpo-long-v1`에 있다. 아래 학습 수치는 과거 관측 시점이므로 상태 질문에는 서버 owner-state.json/run-state.json/latest.json을 다시 조회한다. 로컬 동기화 작업은 서버의 실행 소스를 수정하거나 학습을 중복 실행하지 않았다.

# 현재 실행 중: 도구 GRPO 장기 학습 (2026-12-16)

사용자가 직전 속도 최적화 뒤 장기 학습 실행을 명시적으로 지시했다. 이전의 추가학습 금지 문구는 이 실행에 대해 새 지시로 대체된다. runs/tool-grpo-long-v1 실행 중, owner993755/torchrun993756, 실제 PID/활성 여부는 owner-state.json과 각rank state를 재조회할 것. 임의 중단/중복 실행/소스 수정 금지. 새 수집/다운로드/commit/push는 지시받지 않았다.

부모1179 runs/tool-grpo-v2/final, Adam18step·496state entries·rank RNG2개 그대로 복구했다. initial-state.json의 optimizer SHA 6aac3add1f365f9ddcb91146dd992bb4536ded61fcb102c3bf20dadf9a1805d1을 부모learner CPU digest와 직접 대조해 일치 확인했다. 초기weights SHA 5a4c8a3c6ee17b6323006171c8bd1840437205bcc9c089de4b76d40e6915858e.

config/tool_grpo_long_v1.json: 외부12게임+Asteroid13종, Target→Memory→Asteroid→Breakout… 순환, train1581000..1581779, G4 최대780시도/3120플레이. 유효업데이트300그룹 목표, 최대72h(마지막평가용1h예약), disk여유50GiB. 동률/격리/미실행 토큰 없는 그룹은 업데이트수에 포함 안함. 목표달성 보장 아님.

GPU2장 균형화·native실플레이·actual generation logp/parity.15/1·GRPO/PPO clip.2·targetoldKL.02·reference71 full-vocab beta.02·frozen1080/head 유지. 기존모델88파일 pin 보존. Gravity floor66/Tower kill_points는 private outcome만 보정; actor 입력으로 전달 안함. 소스76개 등록스냅샷 .tools/tool-grpo-long-v1/source, 실행중 편집하면 자동중단한다. HANDOFF는 pin대상이 아니므로 상태 인계만 갱신 가능.

시작 검증 완료: 첫 Target 그룹76응답(main75/critic1), eligible73, 실제Adam6step 적용. 정책1180/Adam24step 체크포인트 attempt-0/checkpoints/group-0 저장·SHA·rankRNG2개 확인. oldKL .00106028<.02, reference71 unchanged. 다음 Memory 그룹 실제플레이로 넘어갔고 owner/2rank 모두 정상실행 중. 이 숫자는 시작검증 시점값이므로 최신상태를 재조회할 것. group별 atomic checkpoint+SHA latest.json, 최대2회 실패재개, 새 attempt 폴더로 로그 보존. 원래소스/pin오류는 자동재시도 안함. 중지는 run/STOP파일로 다음 그룹 경계에서 저장 후 종료.

baseline은 기존 runs/tool-grpo-v2/after.json 정책1179 평가를 hash/추론소스/weights검증 후 재사용하며 fresh before가 아니다. 같은8게임2seed로50유효업데이트마다validation, best는seen7게임만 선택/Cavebots는모니터. 종료시val16판+새test1589001/2(모델1593000+rank)에서부모/최종각16판. 정책자동승격없음. 평가2seed 기술비교이지통계확정아님.

상태: owner-state.json/run-state.json/latest.json/worker-N.log. 실제업데이트는 PPO_STEP과 최신커밋의policyversion·Adamstep로 확인한다. long-summary의 eligible_updated_calls/output_tokens는 accepted그룹에사용가능한eligible라벨 수이며 earlystop이 있으면 실제optimizer token exposure와 구별해야한다. 정확한노출량은각 report.minibatches와 execution.assignment 및 deterministic epoch shuffle로 계산한다. target은 updated=True 그룹수이므로 정확하다.

장기예산/atomic저장/pin/부분저장실패/재개횟수/private보상/fullbatch직렬등가/KL/rollback 등24테스트와Ruff 통과. docs/tool_grpo_long.md·README·scripts.prepare_tool_grpo 업데이트. 준비검사 및 optimizer복구증거 .tools/tool-grpo-long-preflight/. D:미연결/서버만 반영.

# 최신 완료: GRPO 학습 속도 최적화 (2026-12-16)

사용자 요청은 학습 속도 개선부터. 서버에서 완료했고 추가 장기학습/평가/수집/다운로드/배포/commit/push는 자동 시작하지 않는다. D: 미연결로 서버 /home/kasm-user/Generalist-Gaming-Agent만 반영했다.

실제 저장 Memory G4, 부모1176/reference71/grounding1080, 같은72응답/1419토큰위치/2epoch/6Adamstep: 업데이트457.6789초→379.9085초(16.992% 감소,1.2047배 처리량). 모델 로딩/게임 진행/체크포인트 저장 제외. 전체 본학습 및 다른 게임 단축률로 일반화 금지.

training/tool_grpo_fast.py: 문맥+출력+512 비용으로 같은호스트 CPU rollout tensors를 긴순서 배정; 원래41/31응답·작업285800/185228→36/36·235089/235939. source_rank/source_index/sample_id manifest로 중복ID 구별. rank당1024MiB 교환상한/다른host는 원래배정 fallback. old/ref hostcache 각2048MiB/rank(두GPU 최대8GiB); spillfallback 유지.

모델 커널·정밀도·문맥·데이터·trajectory weight·LR5e-7·clip.2·epochs2 유지. 같은 audited updater의 actual probability parity(.15/1), full-vocab reference71 beta.02, oldKLtarget.02 early stop, 양rank rollback 유지. 최종 oldKL .00419686→.00407947. 2rank 최종weights/Adam 일치. minibatch 구성이 바뀌므로 최종weights/각minibatch gradient의 비트일치 주장은 금지. FP64 CPU 동일 fullbatch serial/2rank 업데이트는1e-12 일치. 실게임 점수 개선은 이번 속도 측정에서 확인하지 않았다.

config/tool_grpo_fast_v1.json opt-in engine=balanced. 기존기본설정 baseline 유지. prepare/train 연결 및 source pin 추가; --check 통과/새run/GPU장기학습 생성없음. 이 preset은 부모1176 5그룹 파일럿 재현용으로 현재1179 본학습 재개설정과 구별할 것. 현재1179 원본checkpoint는 보존.

결과 .tools/tool-grpo-speed-v3/comparison.json, 원래baseline은 speed-v1, SHA재사용 provenance/source-as-measured 보존. 최종검증 final-verification.json, docs/tool_grpo_speed.md/README 갱신. rejected실험은 .tools/tool-grpo-rejected-execution 및 각calibration 폴더에 보존. 전체checkpoint 해제/adaptive큰예산OOM은 업데이트전; fusednorm은 gradient오차로 기각. 운영커널에는 연결 안함. CUDAprofile mm38%/copy19%/mul16%, 통신원래약.29초/디스크약1초. 새모델 학습·게임 성능 개선으로 속도 결과를 오인하지 말 것.

# 최신 완료: 도구 GRPO 2GPU 단기학습·실게임 비교 (2026-12-15)

학습량평가보완: 유효12플레이/3게임/217main응답/출력4,906token(2epoch≈9,812tokenpass)/18Adamstep.
전체359응답8,399출력token을실학습으로오인금지. .tools/tool-grpo-v2/training-volume.json 참조.
이번은연결검증용파일럿,8.5%성능상승은작은예비관측이며본학습/일반화확정아님.
본학습예산예시유효200–300그룹(G4=800–1200플레이),실측단순환산26–38h+검증/격리/긴episode추가시간.
사용자는학습량부족여부를물었으며추가장기학습은아직시작안함.

현재요청 구현/학습/주평가32판/추가서브8판/검증/문서완료. 자동후속RL/평가/수집/다운로드/배포/commit/push재개금지.
사용자대조학습뜻은여러후보실행후결과비교→interactive outcomeGRPO G4 적용.
D:미연결 SSH /home/kasm-user/Generalist-Gaming-Agent 서버만반영, C:미러작업없음.

정책1176→1179 분기 runs/tool-grpo-v2/final. 이전SFT1272의후속번호가아님.
언어SHA 5a4c8a3c6ee17b6323006171c8bd1840437205bcc9c089de4b76d40e6915858e.
adapterSHA b42f3508aa64d9455a03df69b77b75d75bfa04e8ad318f1864a2d767fedb36c9.
PPOToolPolicy.restore(final)→configure_grounding(runs/runtime-sft-v2/train/final)→GroundedToolAgent.
단순추론은동일weights+FastFrozenToolPolicy로가능하나PPO재개는실제확률을캡처하는PPOToolPolicy/tool_ppo_rollout 사용.
기존runtime_rollout/FastGrounded는여전히inference-only. final의point_head파일없음은의도.

후보G4×5게임,각60초,총20native플레이. train1371000..1371004.
각그룹정책고정/같은게임seed·초기공개화면SHA/서로다른모델RNG, 두GPU각2후보.
5그룹모두초기화면일치·4개생성궤적서로다름.
G0 Pong0/0/0/0 동률→cost-only업데이트skip.
G1 Breakout60/30/10/102,rank1 sample266 logp mean.093246/max1.385270→그룹전체격리,기준완화/weights변경없음.
G2 Memory2/3/1/3쌍/G3 Target1369/1356/1325/1493/G4 Ast120/530/10/900 →각Adam6step.
총18optimizerstep/3그룹/정책version+3. 실생성359call,eligible345,실업데이트217call(main만).
perceive1call은격리그룹에있어실제sub-agent학습검증없음. shared Qwen언어LoRA만훈련.

실제generate logprob·inputs·tokens보존, teacherforcedold와parity검증(mean.15/max1),PPO분모는검증후고정teacherold(기존BF16처리).
PPO clip.2/epochs2/LR5e-7/old-policy targetKL.02/reference71 full-vocab beta.02, refhardcap없음.
oldKLafter G2 .00487175/G3 .00171206/G4 .00127334. head+LoRA1080별도freeze/기존모델파일SHA보존.
동률native결과cost만으로학습안함, 비용은native결과최소gap10%이하보조라서점수우열역전불가.
호출별비용/MC/effectowner원장; 전체궤적outcome GRPO이지도구별인과한계process reward아님.
직접행동fallback/지연객체lost·nonactionable벌점을원인call에귀속. fakehoststep모델sample없음/늦은미실행응답제외.
구형 credit.json은진단, actualadvantage는groups.jsonl.relative.advantages.

새평가1375001/2,모델RNG1373000공통(부모/후동일),8게임16판씩32판.
Pong/Maze120초/기타60초unpaused, 동일backend·runtime·coords. 과거1265결과와이어비교금지.
all8 .183503→.199030(+8.5%), collected6 .220435→.227393,official2 .072708→.113941.
rawbefore/after: Pong1·1/1·1, Breakout100·362/0·0, Memory2·2/5·4,
Target1300·1495/1500·1136, Maze0·0/0·0,Tower0·0/None·0,None정규화0포함,
Ast60·540/720·830,Cave56·56/56·56.
vision127→51,wait10→23,input_program12→23,Qwen409→364,invalid2→5.
평균상승이나회귀있어기본정책승격없음. 2seed기술비교로통계확정주장금지.

Breakout주평가after2판은playing보드진입후phase=serve/lives3/0점. playing관측은serve성공과다름.
사후진단1376001..4+모델RNGseed+100000,전후각4판30초서브검사:둘다4/4성공.
rawbefore50/20/40/42 after30/40/50/42. 주macro32판과별개8판.
특정seed/샘플링경로불안정성,일률적인서브능력상실로단정금지. 모델RNG단독ablation아님.

owner959411/torchrun959412/rank959419·959420/serveprobe975026·975027 모두종료및프로세스그룹live없음검증.
117회귀/Ruff/actualprob tensor·로그일치/모든checkpoint체인/Adam18/finite/2rankRNG/기존827·838·959·1080·1176·1272·ref71 보존통과.
oldPPO838inactive. source .tools/tool-grpo-v2/source/manifest.json 동결본.
결과 runs/tool-grpo-v2/comparison.json/md/serve-probe-comparison.json.
검증 .tools/tool-grpo-v2/final-verification.json/preflight-tests.json/final-ruff.json/completion.json.
docs/tool_grpo_pilot.md,README 최신. scripts.prepare_tool_grpo --check/--launch(명시적으로만),summarize_tool_grpo/verify_tool_grpo 제공.
prepare CLI --check 실제검사통과/새run파일생성없음/추가GPU학습시작없음.
중단v1은본학습전누락벌점발견해drain,가중치업데이트0·기록보존. 첫smoke waitcost0설정실패, v2smoke2GPU8응답통과.

# 최신 완료: 객체/조회 교정·Pong 추적 SFT 및 실게임48판 (2026-12-15)

현재 요청의 구현·SFT96회·실게임48판·보존검증·문서 갱신 완료. 첫 항목 편향 완전 해결/전반 성능 개선은 확인하지 못했다.
후속 학습/평가/다운로드/PPO/배포/commit/push를 자동 시작하지 말 것.
D:미연결, /home/kasm-user/Generalist-Gaming-Agent 서버에만 반영. C:미러 작업 없음.

정책1272 runs/object-tracking-sft-v1/train/final, 부모1176.
언어SHA cad0c38a2b02bb897f90c683fbe255777189f25d153c6d6952b75f474b7288c9.
FastFrozenToolPolicy.restore(final)→configure_grounding(runs/runtime-sft-v2/train/final)→GroundedToolAgent.
별도좌표LoRA1080/head1080 고정. final에point_head파일없음은의도. tool_runtime.json 참고.
새Adam96×8/LR1e-5/clip1/정책71고정 full-vocab KL beta.02; 언어LoRA만훈련.
런타임 inference-only/learn=True거부, PPO에 그대로연결 금지.

새 구현 submission/grounded_tools.py, training/grounded_tool_agent.py; 옵트인 grounded_tool_entrypoint.py.
불투명ID/공개목록순서섞기/카드state·selectable·face_group·cell, 현화면테두리기반격자지속,
같은관측중복vision→skip으로다음정상관측, 요청한vision5초갱신, 공개ball/paddle10초tracking.
시작/serve키는tracker가대신누르지않음. 숨은스냅샷/native actor정보없음.

.tools/object-tracking-data-v2 train847/val398 (v1초도는coverage결함 보존·제외).
공개성공snapshot 재생+실제tool교정쌍, ID/목록4변형. 평가자료학습미사용·세자료모두train/newval이미지겹침0.
Pong공개픽셀 scripted교사3개60초시드0–0/1–0/1–0은 Qwen 결과아님.
새 draw576+복습192; 기존827/838/959/1080/1176/ref71의66artifact SHA보존.

실제새1265001/1265002, Pong/Maze120초/기타60초, 8게임×2seed×3arm=48판.
A1176 NamespaceToolAgent / B같은1176 GroundedToolAgent / C1272 같은GroundedToolAgent.
all8 macro .165823/.149282/.112984 (기존대비약31.9%하락).
collected6 .195125/.183048/.135089, official2 .077917/.047986/.046667.
원점수A/B/C: Pong0·0/1·2/1·2, Breakout70·80/20·10/120·182,
Memory3·3/2·0/1·0, Target1199·1684/1555·1421/942·589,
Maze/Tower0모두(단B Tower한판미시작None→정규화0포함),
Ast0·720/0·40/0·0, Cave56·56/56·55/56·56.
Pong실제득실점 A0–3/0–2 B1–1/2–0 C1–0/2–0. won은모두False.
Cave56도초기진행이며전략승리주장금지. 시드2개기술비교, 독립통계확정아님.

val36 CE .362720→.040517/strict2→19/toolname4/33→31/33.
명시적 비첫항목 공간목표4/24→11/24, 첫항목오선택3→3 남음; selectable10→22.
repeatvision1/6→0/6, track선택3/6→5/6.
vision144/132/38, wait_change12/13/85, Qwen459/423/375.
중복조회시도B58→C1로감소하나대기선택증가/Memory전략부족/Target하락.
Target wait0→13, 실제click61→37. 원인확정ablation아님.
card는기하heuristic이라Target/UI오분류가능; 실제첫ID선택비율자체는오답률아님.

owner937651/train937652/parent937653/candidate948804·949362 모두정상종료, 프로세스그룹live없음검증.
105회귀/Ruff·Adam96/finite·모든gradient/좌표features/reference/원자료·소스SHA 검사통과.
결과 runs/object-tracking-sft-v1/comparison.json/md.
.tools/object-tracking-sft-v1/final-verification.json/final-tests.json/final-ruff.json/completion.json.
source/manifest.json은실행소스동결본, generator-at-augmentation.py는 unusedROOT import정리전 원본SHA보존.
scripts.summarize_object_tracking, scripts.verify_object_tracking으로재검사.
docs/object_tracking_sft.md/README 최신. 기본정책 승격 없음.

# 재시작 시 작업 인계

## 최신 완료: 도구 사용 SFT1176·실게임48판·형식 정규화 (2026-12-15)

현재요청 전체완료. 새학습/평가/수집/다운로드/PPO/배포를자동시작하지말것.
D:미연결, SSH /home/kasm-user/Generalist-Gaming-Agent 서버만작업. C:미러/commit/push없음.
docs/tool_use_sft.md/README, .tools/tool-use-sft-v1/completion.json statuscomplete.
주coordinator914414/control914415/train914416/after921243·921244,
진단owner925511/after925557·925558/returnprobe929527 및beforeprobe919920 모두종료확인.
PPO계속stopped, 기본submission/agent.py·모델default승격없음.

parent1080→정책1176 runs/tool-use-sft-v1/train/final.
새Adam96update×8/1e-5/clip1/ref71고정beta.02 CE+KL, 언어LoRA만훈련.
별도좌표groundingLoRA1080+head1080고정, 같은입력feature가부모/학습후동일SHA.
final에point_head.safetensors없음은의도. FastFrozenToolPolicy.restore(final)→
configure_grounding(runs/runtime-sft-v2/train/final)로읽고NamespaceToolAgent를선택적으로연결.
load_head(final)/genericGroundedPolicy로재개금지. frozen_grounding.json/tool_runtime.json 참조.
현deferred/hosttool runtime은inference-only/learn=True거부. PPO자동연결금지.

새자료 .tools/tool-use-data-v2 train1488/validation732, 원12성공시연publicsnapshots+actualhosttoolreplay.
실제새native tool-success궤적아님. 초도v1prototype은충돌라벨로보존·학습제외.
동일입력상충target/seed·image중복/changedmanifest검사. eval궤적학습에사용안함.
실제768draw:새576/복습192(native공식48/synthetic48/oldgraph96),
main482/skill229/perceive·coach·critic각19, 모든gradient양수.
언어 SHA ddad685b0777c942c12544d8f6b13799733682d0e0e916fa03490c432dd5c94a
adapter파일 SHA5593f662b6b6ea34d5a509144f7ac8ce900beda5959a33565bf384994c80ca39.
Adam96/finite/RNG/ref71/과거827·838·959·1080/head/소스보존검증통과.

고정val30probe CE .661174→.057600 (전체732평균아님).
strict출력3/30→16/30, validJSON27/30→30/30, tool이름라벨3/17→11/17,
반환후라벨0/10→6/10/복구1/6→3/6. 교사선호일치이며모든유효행동의정확도는아님.
별도반환값변경single-response(3template×3변형)값사용0/9→9/9/strict0→6.
객체ID는새반환목록첫ID를복사해validID사용3/3이나교사대상선택0/3. 메모/수치3/3씩정확.
프레임해석·객체선택이완전히해결됐다고주장하지말것.

실제새1195001/2 8종×2seed×3arm=48판:
원SFT A/B32판(control1080/after1176)은동일runtime/frozen1080매핑,
추가namespace진단16판은같은1176weights+형식정규화만바꾼동일시드재검사.
macro 전체8 .121773/.176125/.183332,
수집부분집합6 .153250/.207125/.216583,
공식부분집합2 .027344/.083125/.083576.
정규화진단은오류를본후추가/같은시드라독립sealedtest아님.
과거1165001/2 또는다른12/공식4결과와직접이어붙여비교금지.

원점수2seed 1080 /1176 /1176+정규화:
Pong0·0/0·0/0·0, Breakout50·50/60·40/30·50, Memory4·3/3·3/5·4,
Target508·1220/1889·1382/1562·1226, Maze/Tower전부0,
Ast0·630/0·840/10·850, Cave미시작2/56·56/55·56.
SFT 시작관측14/16→16/16. Cave victoryFalse/evolution.8/energy25:시작회복이지전략승리증거아님.
전반평균좋아져도Pong/Maze/Tower·객체첫항목편향·과다조회남음.

NamespaceBackend/NamespaceToolAgent:물리GAMEtool을host형식으로호출한click16오류발견.
정확한요청명/인자만canonicalGameAct로전환, 기존params/args충돌추정없음·role권한확대없음.
모델messages동일/metadata로publictoolscope/원response·tokenIds보존/변환별도로그.
진단정규화6건/host오류0, invalid25→18→15, qwen375→449→457.
vision23→120→150으로과다조회문제남음. medianQwen2.074→2.005→1.788s(시스템잡음있음).
정규화는같은모델에서도Memory엔유리/Target등엔하락해전게임만능으로주장하지말것.
옵트인연구entrypoint submission/tool_namespace_entrypoint.py는저장소training의존성필요(독립번들아님).

실험결과 runs/tool-use-sft-v1/comparison.json/md(원SFT),
runs/tool-namespace-v1/comparison.json/md(3arm)/각owner-state complete.
검증 .tools/tool-use-sft-v1/final-verification.json/completion.json/final-tests.json/final-ruff.json,
69회귀/Ruff통과. 소스source/namespace-source/final-source 각SHAmanifest보존.
새소스 tool_sft_data/train/eval/frozen_policy/return_probe/tool_namespace/eval,
scripts.summarize_tool_sft/summarize_tool_namespace/verify_tool_sft,
tests.test_tool_sft/test_tool_namespace.
후속우선:객체상태·대상선택교정+동일frame중복vision억제, 새학습은시작안함.

## 최신 완료: 모델 선택형 공개 도구 구현·32판 실험 (2026-12-15)

현재요청 전체완료. 새학습/평가/다운로드/배포를자동시작하지말것. PPO계속stopped.
D:미연결, SSH /home/kasm-user/Generalist-Gaming-Agent 서버작업만. C:미러/commit/push없음.
도구 vision/object_action/effect/input_program/wait_change/notes 구현,
main/skill op=tool(또는act의가상tool명)→계산/결과inbox→같은frame복귀.
게임별고정라우터/hiddenstate/DOM/교사시작없이publicpixels/controls/ack/agentnotes만사용.
공개vision은색상/기하heuristic, 범용semanticdetector나비동기tracker아님.
동적ID느린재관측시소실가능, object_action은다음normalobs에서ID재확인/못찾으면무입력.
notes는main/skill공유이며작성내용을groundtruth로승격하지않음.
소스 submission/public_tools.py, training/tool_agent.py/tool_eval.py,
옵트인 submission/tool_entrypoint.py (저장소/training의존성필요;독립Kaggle번들아님).
기본 submission/agent.py 및기존runtime/SFT/PPO코드미변경, 과거coreSHA그대로.

정책1080+동일head 고정, 새시드1165001/2, 사전등록8종×2시드×2arm32실제판완료.
GPU0 baseline=이전수정실행기, GPU1 tools=추가선택형도구. Maze120초/기타60초real-timeunpaused.
도구사용SFT/새학습없고prompt예제만제공.
도구package(스키마/모델호출/전처리)효과이며개별도구인과ablation아님.
전체8macro .227406→.161730 (약28.9%하락), 수집부분집합6 .303208→.209708,
공식부분집합2 0→.017795. 이전12/공식4SFT표와직접이어비교금지.
Pong0/0→0/0, Breakout2464/10→70/80, Memory5/3→3/5, Target1735/1522→1226/1507,
Maze0/0→0/0, Tower0/0→0/0, Asteroid0/0→10/400, Cave미시작2→미시작2.
새실행기기본승격안함. 시작관측14/16동일, Qwen중앙값2.067→2.179s/step1.839→2.053s,
총Qwen391→381/invalid11→13. 2seed부분집합기술비교, 일반화/통계확정주장금지.

실제자율tool요청 vision25(24정상/1unexpectedargs), effect3,
object_action1(Tower o1안보여실제입력없음), input_program1(Asteroid좌/하800ms실제ackok).
wait_change/notes는본평가미선택. Astinput선택결정은main→skill→return→main3Qwen/8.19초.
조회/짧은입력도구를추가했어도선택·결과활용·지연이주요병목이다.
별도scripted nativeBreakout연동probe는6tool모두정상/500ms입력실행·시간검사통과.
이는자율Qwen성능증거가아님. smoke2판도본32판에포함안함.

.tools/public-tool-experiment-v1/completion.json statuscomplete:55회귀/Ruff/nativeprobe,
모델838/959/1080/ref71와head파일/과거runtime소스SHA보존/평가중weights불변검증.
owner880544/workers880545/880546모두종료, runs/public-tools-v1/owner-state.json complete.
protocol.json에평가전games/seeds/sourcepins, comparison.json/md에전체점수/지연/도구사용.
docs/public_tools_experiment.md/README완료갱신.
소스스냅샷 .tools/public-tool-experiment-v1/source/manifest.json.
후속가설:도구필요성/반환후행동/실패시재조회직접지도+스키마/호출비용축소. 자동학습시작안함.

## 최신 완료: 실행기 교정·균형 복습 SFT v2·실제 비교 (2026-12-15)

현재 사용자 요청 전체 완료. 새 학습·평가를 자동 시작하지 말 것. PPO는 계속 stopped.
D:미연결, /home/kasm-user/Generalist-Gaming-Agent 서버에서만 작업. C:미러/commit/push없음.
docs/runtime_sft_v2.md 및 runs/runtime-sft-v2/comparison.json/md 참조.
.tools/runtime-sft-v2/completion.json statuscomplete: 신규실제64판, owned workers종료,
44회귀/Ruff통과, finite/optimizer/headbinding, runtime 동일SHA/weights불변·과거checkpoints보존 확인.

실행기: head click최대8px/move16px/conf>=.55, 큰·불확실보정거부.
MAIN pointer계획→skip→다음normal agent.step 관측에서실행; 숨은DOM/native state/중간스크린샷없음.
공개픽셀 Target/Paddle 추적·카드face/mismatch기억과반복객체회피, lease12steps/3초.
Skill은heuristic이며sharedQwen main/sub학습과구분. 대부분head거부해언어좌표유지; head자체정확도미해결.
raw fallback좌표의기준프레임은오래될수있음. summary는그나이를유지하고keyboard를pointer지연에서제외.
Fast backend behaviorlogps=None/inference-only, runtime_rollout learn=True거부.
새PPO에그대로사용금지: deferred/skill행동의reward credit과probability연결필요.

SFT parent959→정책1080 runs/runtime-sft-v2/train/final.
CE120×8, new720/replay240 (native공식120+synthetic120, 각kind30) 실제확인.
main720/perceive·coach·critic·skill각60, 양의gradient. ref71frozen beta.02 KL.
Head600중best240+matchingAdam240, languageAdam120, 새trunk에binding.
trunk f88574158f5662925d259bf1a832f68693e323a4484b621b3fc0e53bc98e8bb8
head 420afdea53ca5a3115c0d3ba6288e8e5260a5a5c6da734dd100e1be5f9f606e3
fixed24val CE .156898→.053234; 새trunk전이head MSE .044935→.009547. 전체val/과거v1직접비교아님.
원838/959/827/ref71/원데이터보존. 새1080은기본승격안함.

실제같은2seed/게임(새12+공식4): original838 / original959 / fixed959 / fixed1080:
수집macro .097458/.085166/.120239/.141746. 추가SFT 개선4/하락3/동률5.
공식macro .077442/.015184/.035232/.031517. 추가SFT로공식퇴행, 과거838미달.
Memory original9590·0→fixed9596·3→1080 2·4쌍; 같은카드연속10·11→1·0→0·1.
Target0·0→826·851→518·1211. pointer기준사진나이2.7초→.05/.075초 (1080 .1초).
fastpixel16~25ms, Qwen전체호출은여전히약2초. 수집step중앙값2.605→1.758→1.826초.
headguard fixed959 lowconfidence135/largedisplace35/accepted0; 1080 127/15/2.
SFT후Breakout/Invaders/Memory하락, Tower/Cave시작실패, Pong/Maze/Dive/Laser진행미개선.
수집invaliddecision21→49증가(공식32→8), 다음개선시유효성/원인점검필요.
두재사용시드이며미지게임일반화/광범위승리라고주장하지말것.

오케스트레이션종료: owner-state.json complete/sft_and_evaluation_complete, coordinator860758및workers종료.
초도control sourceguard attempt1은별도보존·집계제외. 이후병렬전환은완료11판보존+미완료case아카이브,
남은21control 두GPU분할후32after완료. partialcase를정상판으로합치지않음.
검증 .tools/runtime-sft-v2/final-verification.json/training-distribution.json/final-tests.json/final-ruff.json.
실행소스스냅샷 .tools/runtime-sft-v2/source-at-evaluation/manifest.json (SHA고정).
핵심소스 training/runtime_sft_train.py/fast_grounded_policy.py/motor_agent.py/runtime_rollout.py/
runtime_sft_eval.py/point_head.py, submission/visual_motor.py, scripts/summarize_runtime_sft.py.
아래는 과거 실험·상태의 역사 기록이며 현재실행상태보다 우선하지 않는다.

## 최신: 성공 시연 SFT·70판 실제 평가 완료 — 전반 개선 실패 (2026-12-15)

현재 모든 요청한 실험 완료, 새 학습/평가를 자동 시작하지 말 것. PPO는 계속 stopped.
PPO runs/general-training-v1/final: 정책838, next_episode22, update11, Adam/두rank RNG/유한성/grounding pin 검증.
.tools/general-success-sft-v1/ppo-stop-verification.json 참조. 기존827 및 reference71 보존.
서버 /home/kasm-user/Generalist-Gaming-Agent 에서만 작업; D:미연결이라 C:복제본 수정하지 않음.

새12게임 실제 native 짧은 목표 성공36판(train2+val1/게임), 본수집 실패0. pilot Breakout1실패는 별도 보존/학습제외.
.tools/general-success-data-v1 → general-success-curated-v1. train5021/val2778, points2005/1119, image/seed overlap0.
Teacher는 별도assets read-only state 보조, Memory/Mines 공개 정보만. 학생에 private state 없음.
정제manifest8b36d1eb9ea5c8ce62807f05677a7e960b401fdb0faec64839d6dacd9107346a.

SFT runs/general-success-sft-v1/train/final 정책959 저장완료. 신규840draws(581고유)+replay120=960 calls/CE120.
80회918/Adam80 보존 후 main 시작 slot 편향 고쳐40회 재개; 언어Adam120.
Head는600회 중validation best160의 head+Adam 함께저장, 새trunk에SHA결합.
CE0.81355→0.15690은 고정val24probe(전체2778평균 아님). head MSE.04416→.00856은 새trunk에서의 전이head 튜닝전후.
final-verification.json에유한성/headbinding/언어Adam120/headAdam160 검증.
현재새959를기본정책으로승격하지않음; PPO자동재개안함.

Original assets/real-time/model-only before32판+after32판 완료, 추가head-off 6판=70판. driver오류0/weights불변.
comparison.json: 새12 정규화macro .097458→.085166(개선1/하락4/동률7); 공식4 .077442→.015184.
새12 playing관측<=10초15/24→20/24, 공식8/8→4/8. 각각게임당2seed 기술비교.
Head-off 추가 Memory0·0(원래1·1), Tower0·미시작, Ast40·920(기존950·980, head-on미시작·미시작).
Ast raw(800,625) 정답을head(754,539)로잘못보정; head-off는2/2시작회복하지만성능완전회복아님.
Memory동일card1을11회/13회클릭, exact-coordinate repeat는미세좌표변화를못잡음.
Target 실제클릭24/24 inference>2.3s(타깃최대수명2.3s), 오래된image좌표문제.
.tools/general-success-sft-v1/memory-coordinate-diagnosis.json / target-latency-diagnosis.json 참조.

복습표집오류도확인: 정책959의replay120모두synthetic UI, 기존nativeAst124fire+3start, off/blarg각1start미선택.
학습후 replay_example game+kind roundrobin으로코드수정하고32개테스트/Ruff통과.
이수정은959에미반영이며 재학습하지않았음. 실험소스정확보존:
.tools/general-success-sft-v1/trainer-at-policy959.py / eval-at-primary-benchmark.py, 실행당시SHA일치확인.
CLI --no-head --games subset은 ablation용, --single 또는explicit shard필요. 보통after는기준32판완료후GPU0/1분담.
docs/success_demonstration_sft.md에전수점수/범위/한계/실험이력. README최신화완료.
다음개선 후보: 작은box/의미target을반영하는head와선택기준, 행동직전최신화면으로빠른point보정,
의미단위반복교정과성공/실패on-policy교정, native공식복습균형. 아직후속학습을시작하지않았음.


## 현재 실행: 12게임·GPU2장 본 학습 시작 (2026-12-15 07:36 KST)

runs/general-training-v1 실행 중. 72h/4000판, 준비한 config/general_training_v1.json 그대로.
정책827에서 새Adam/roleEMA, 고정grounding827, reference71beta.02, PPOclip.2/target.02.
supervisor786750 / launcher786751 / torchrun786752 / rank0 786759 / rank1 786760.
.tools/general-prepare-v1/main-launch.json 및 main-training.log에서 생존/종료 상태 확인.
초기점검 현재는 baseline 평가 중이며 본 PPO 업데이트는 아직0. 평가 후 자동 학습 진입.
첫 평가에 공식4게임×2seed 실시간 + 새12게임 fixed-step 진단이 포함되어 시간이 걸린다.
startup-verification.json: 두worker/rank·정책827·핵심소스SHA·원래reference 확인.
훈련 중 핵심코드/설정을 수정하지 말 것(source guard). 새수집/삭제/환경설치 없음.
verify_general_preparation.py는 과거smoke무활성 상태를 전제로 하므로 본학습중 실행시
'활성 worker 존재' 검사 실패가 예상된다. 학습 상태 확인에는 main-launch/run-state/log 사용.


## 최신: 12게임·두 GPU 학습 준비 완료 (2026-12-15)

docs/general_training_ready.md / config/general_training_v1.json / .tools/general-prepare-v1/verification.json 참조.
본학습 미시작, GPU검사 종료. 새12게임·8능력군 + 공식3복습, 매32판 새24/공식8. Cave학습제외.
GGA24case 입력/reader/reset통과, 실제terminal6case(3게임); 전게임완주아님.
SFT train22/val16 이미지중복0, 기존로더38행검증; main기본조작이며전문가궤적/모든노드라벨아님.
47회귀/Ruff통과. GPUv3 PPO827→828 Adam0→2 main6/coach2, v4재개828→829 Adam2→4 main5/coach1.
oldKL .00137/.00150, ref71beta.02/clip.2/target.02, 고정grounding좌표drift0.
v4핵심소스현재SHA일치. v3보상보완전역사소스, v1환경경로/v2학습률실패보존.
검사828/829본학습에자동채택안함. config초기원래SFT827/새Adam·EMA, 72h/4000판 예산(평가·저장추가).
grounding은고정LoRA827+MSEhead, main/sub언어LoRA만PPO. head자체RL아님.
Tower2결정smoke내시작실패도보상반영; 플레이성능향상결과아님.
Gravity무입력train4seed29/29/46/66 -> floor66, Tower_v2 kill_points보상/구v1보존·미사용.
학습fixed-step, 공식4게임실시간평가/새12게임보류seed fixed-step평가구분.
실행 .tools/qwen-env/bin/python scripts/run_general_training.py ; preflight -m training.general_train --preflight.
기존7개핵심학습소스/정책71/부모827불변. D:미연결 서버작업, C:미러·push·다운로드·삭제없음.


## 목표 보정: 전체 게임 성능 향상 (2026-12-15)

사용자는 Blarglike 한 게임 보완이 아닌 전반적인 게임 능력 향상을 명시했다.
docs/general_game_curriculum.md 및 .tools/game-candidate-audit-v1/general_selection.json에
조작/추적/전투/타이밍/탐색/기억/자원/논리/GUI 후보와 첫12게임안을 정리했다.
이전Maze우선순위는Blarglike국소진단이며전역순위가아니다.
새후보는소스확인까지만, 기존6게임실행검증과구별. 학습시작/학습코드변경없음.
능력군별혼합, 다른구현/스타일추가, 신규게임보류평가와무행동대조를포함한다.


## 최신: 추가 수집 게임 후보 조사 (2026-12-15)

docs/collected_game_candidates.md 및 .tools/game-candidate-audit-v1 참조.
환경 catalog256개 실제파일존재(pass253/filtered3), HTML포함ZIP238(실행가능수와다름).
100-games 고정96857ba에서 Maze/Keykeeper/TreasureDive/MemoryMatch/TargetShooter/
LaserReflect/SlidingPuzzle 조사. CPU 일반Playwright 원9case8통과,
Target은움직이는DOM에locator.click부적합으로실패, 물리좌표+시계고정재검사v2통과.
미로2맵×2모드완주, Dive회수10점/산소회복/사망/초기화, Memory8쌍완료,
Laser1단계성공+6단계기하해존재, Sliding입력·초기화만(완주미검증).
검사용oracle사용으로Qwen성능/공개관측시연/GGA적합성/RL학습증거가아님.
selection.json은조사결과이지실행용config가아니다. 공식전용PPO외부게임차단유지.
우선Maze/Keykeeper→Treasure→Memory/Target. Procgen/Crafter소스있으나런타임미설치.
수집원본·학습코드·모델미변경, 다운로드/설치/GPU/새학습/commit/push없음.


## 최신: main 반환 후 행동·좌표 head SFT 완료 (2026-12-14)

사용자 요청의 데이터/좌표head·MSE 구현, SFT, 실제게임평가를 완료했다.
상세 docs/main_point_sft.md. 출력 runs/main-point-sft-v1.
run-state complete/[0,0], training_active=false. 모델30판+별도CPU무행동4판 정상 완료.
supervisor705072/부모705073/SFT705074/after-head709649/after-language709650/
대조715504는종료. 새장기학습없음.

부모730에서 새SFT Adam CE96×4/LR1e-5+고정ref71beta.02.
그뒤 고정post-CE Qwen특징에서 head MSE+.02patchCE800step,
검증MSE로best100step의head와Adam함께선택. 최종정책827.
MSE는head를업데이트하며trunk end-to-end MSE실행은아니다.
언어65536pixels/좌표특징262144pixels.
좌표head는main의pointer출력에실제연결,고정라우터/게임좌표lookup없음.
기존token-only PPO에는바로연결할수없음(연속좌표확률/ratio추가필요).
구형Plain정책loader로head를무시한RL재개를하지말것.
GroundedQwenPolicy.restore/load_head/point_enabled=True로사용한다.

최종 train/final(LoRA+head+각optimizer), after-main-ce, ce-step-* 보존.
LoRA SHA fc5f83ae005d0b8543c2e349ef4e5e803bb50167c726700594b83e5970d61ec1,
head SHA379c5333c7f884956cc7692f2dd20efd331b6f50e19e28521200a6a95f6feafe.
completion-verification.json verified: 부모/소스/ref71불변, 평가중physical policy불변,
CEAdam모든step96/headAdam100, 학습tensor·optimizer·RNG유한,
CE후와head후LoRA동일, head검증MSE CPU재현. 실제head적용162호출.

실제 새eval918001~4(학습3게임각2seed60초/Cave4seed120초):
                 부모730 / 행동SFT만 / SFT+head 원점수평균
OffLine          46 /46.5 /64
Asteroid         5 /855 /825
Blarglike        1 /1 /1 (normalized0, 진행미개선)
Cavebots         24.75 /46.75 /110.25
Asteroid [0,10]→[740,970]→[920,730], 실제연속left발사와통화획득확인.
head가Asteroid에서일관추가우위는아님.
Cavehead [110,108,110,113], 10초내시작1/4→1/4→4/4.
시작지연head [9.6,9.6,9.6,6.4]초, raw개선에시작개선포함.
같은Cave918seed별도PLAY1회+skip대조는모두94.
모델평가에외부시작/teacher좌표없고Cave학습라벨없음.

검증직접main 정답JSON파라미터(좌표제외)11/32→31/32,
좌표영역0/27→10/27(SFT만)→15/27(head).
조건부head검증MSE .02690735→.00403318, bbox1/96→52/96.
유형별: 합성발사19/19, 버튼25/28, native교사선택적8/49.
native는작은다수대상중특정교사타깃기준이므로전체실제명중률로해석금지.
다중정답/정밀native라벨보강필요. 실제게임개선과검증정확도구분.
남은Blarg실패: 긴critic/perceive호출JSON96tokentruncation.
증거 behavior-cases.json / comparison.json / passive-control/results.json.
fallback 부모27/357/SFT12/315/head3/261, game driver failure없음.

데이터 .tools/main-action-data-v4 ready train513/validation158,
post-return문맥514/target최대41token/이미지중복0/Cave0.
교사는공개pixel Ast조준+continuousleft, 기계적입력·episode진행검증한약한교사.
단일탄환인과/최적정책아님. native_start미검증bbox제거, 정확한point보존.
원본train.raw.jsonl/manifest.curation 보존. v1/v2실패,v3교체자료와구별.
scripts/audit_main_point_data.py --curate가동일manifest유지하며재감사통과.
41회귀통과 .tools/main-point-regression-final.log, 실Qwen head smoke .tools/point-head-smoke-v1.
핵심구현 training/point_head.py/grounded_policy.py/main_action_data.py/main_point_sft.py,
scripts/run_main_point_sft.py 및audit/summarize/verify_main_point_sft.py.
runner는fresh실행전용, 다음추가SFT는parent/optimizer/head재개경로를명시적으로연결해야함.
원래장기run/최고모델/ref71보존. D:미연결로서버만변경,
C:미러반영·commit·push·수집·삭제없음.


## 이전 기록: 보상·좌표·반복 교정 A/B 완료 (2026-12-14)

사용자 요청에 따른 짧은 A/B 학습과 실제 게임 평가를 완료했다.
상세 보고서는 docs/behavior_ab_experiment.md.
runs/ppo-ab-behavior-v1/run-state.json은 complete/[0,0]/training_active=false.
두 worker는21:28KST 전후 종료, 별도 CPU 무행동대조도21:33KST 완료했다.
supervisor668017/A668018/B668019 및대조692543은종료됐다. 새장기학습은없다.

동일부모730/동일fullAdam에서 A기존방식, B실행시점귀속·시작/진행균형·좌표/반복교정.
각12학습판/6PPO배치/12Adam step, B추가CE8배치48행사용(고유46, 준비54).
모델평가24판씩 총48판 + 별도무행동4판. 평가914001~4는추가학습에사용하지않았다.
최종 A736/B744, 각arm checkpoints/slot-1 및latest.json.
CPU검증 completion-verification.json: weights/Adam/EMA/RNG유한성, 모든Adam step
부모대비A+12/B+20, weights체인·평가중불변·reference71·고정소스SHA검증통과.
B보상347행구성항일치, 미실행11sample return=None. 124회귀통과/Ruff통과.

결과: 일관된실제게임향상은확인못함.
OffLine A/B최종46.5/46.5, Asteroid0/0, Blarg1.5/1,
Cavebots70.50/69.25(각4seed/120초, 미시작0포함).
B의Cave학습전103.25→학습후69.25. 같은seed무행동4판모두94.
Cave교차평가: 부모730[A78.75/B103.25], A736[A70.5/B75.75], B744[A85.75/B69.25].
실행기에따라비교방향이바뀌므로B가중치자체의일관우위/열위를단정하지않는다.
좌표예약8개 A3→3/B0→0, B좌표MSE26175.875→26747.875로개선없음.
교정은좌표토큰CE이며별도xy회귀/MSE학습loss는구현하지않았다.
Cave B4/4시작중마지막은118.2초에야시작, raw1이라단순시작률은부적절.
Asteroid main은coach의발사계획뒤Space실행, Cave는critic이can'tdig를지적해도
main이유효좌표/행동으로연결못함. 실패체인14초이상, memory갱신양쪽0.
증거 failure-cases.json / comparison.json / passive-control/results.json.
PPO oldKL모두.0006미만/target.02 조기종료0, ref71beta.02불변.
현재병목은main실행정답·subagent반환후행동·시각좌표이며추가PPO만으로개선주장금지.

소스: training/aligned_rollout.py, behavior_feedback.py, behavior_ab.py,
joint_online.py의명시적aligned_rollout분기, joint_policy.py/joint_kl.py의
명시적해상도호환flag, scripts/run_behavior_ab.py / prepare_behavior_corrections.py /
summarize_behavior_ab.py / verify_behavior_ab.py 및관련테스트.
B는262144pixels, A65536. reference71학습해상도65536에대해명시적호환flag를사용했다.
기존장기재현config와Acontrol은의도적으로보존했다.
기존장기재개명령을B에그대로사용하지말고새실행config/해상도호환을확인할것.
원래장기run/최고모델/71reference 및sourcebackup .tools/pre-ab-v1-source 보존.
D:미연결로서버에서작업했으며C:미러반영·commit·push·수집·삭제없음.


## 이전 기록: PPO 종료·행동 진단과 반사실 실험 완료 (2026-12-14)

장기 학습은 wall_budget으로18:15KST 정상 종료([0,0]), 최종730/누적1064episode.
PPO338배치/3428Adam step/추가교정46회, 최종Cave점수.055.
PPO 최고534 .1566667 / 기록상전체최고164 .15875.
사용자가 지속개선 실패 원인과 단순지표외 확인을 요청해 행동/화면/보상 전수감사+읽기전용실험을 수행했다.
보고서 docs/ppo_behavior_diagnosis.md, 핵심 JSON .tools/rl-behavior-audit/diagnosis-summary.json.

확인:
- 학습678/평가96원시episode검사. Asteroid first_menu_to_play224건중125건이PLAY밖현재행동에태그,
  바로전행동은PLAY안. Episode514의정확한800650만누르면시작, 보상받은640540만누르면메뉴유지 재현.
  입력전관측과지연효과의보상귀속 정렬문제로, 아직프로덕션소스는수정하지않았다.
- 진행보상대비시작관련보상net합 Asteroid약98배/Blarg953배. 호출비용도진행보상보다32/210배.
- Asteroid Space70회반복/$0, coach가Space=연속발사라오인(실제좌클릭유지).
- 서브agent호출.444%(main48891/coach166/perceive41/critic7/skill4), 명시적memory갱신0회.
- 고정화면(입력SHA동일)2모델각4samplingseed: 원본image60tokens PLAY0/4,
  262kpixel image252tokens1/4, 정답PLAY영역텍스트제공4/4. 단순해상도증대만으로해결안됨.
- 외부PLAY한번후무행동:4seed모두raw94/.1566667, PPO기록상최고와같은평균점수.
- 같은시작통제후120초실제플레이164 raw[97,107,115,119] mean.1825,
  730 raw[94,63,119,108] mean.16. 시작실패를분리해도최종전투능력은무행동과가깝고164보다낮음.
  정책534는시작통제실험미수행, 전체능력순위로확대해석금지. 진단의oracle시작은제출정책에추가하지않음.

진단소스 .tools/audit_rl_behavior.py / probe_cave_passive.py / probe_start_credit.py /
diagnose_actor_after_start.py. 최종GPU실험폴더policy164-v2/policy730-v2,
초기직렬화실패policy164/policy730폴더와구별. 원시기록은보존.
진단두모델weights불변/프로덕션source SHA불변, 새학습/소스수정/commit/push없음.
GPU진단pid657413/657414는4시드평가완료후종료. 다른GPU작업은건드리지않음.
우선수정후보: execution/effect시간기준credit정렬→단계/게임별reward scale→좌표grounding·행동loop교정→
유용한노드호출/메모리→state value/GAE와새평가세트. 상세재현근거는보고서확인.


## 이전 기록: 두 GPU PPO-Clip 전환·정책346부터 본 학습 재개 (2026-12-12)

## 첫 실제 PPO 업데이트 저장·검증 (2026-12-12 21:13 KST)

실제 부모346에서 episode386 Blarglike8387 /387 OffLine8388을 병렬 플레이해
**정책346→347**, 다음episode388을 저장했다. 시험347과 다른 실제 본 정책이다.
72+80=152호출(main151/coach1), 2554응답토큰, 2epoch/총10 Adam 미니배치step.
clip fraction0.001420353, 사후old||current KL0.000167151,
current||reference71 KL0.000351194, reference SHA/beta.02불변,
oldtarget.02 추가step조기종료는발생하지않았다. reference hard cap은제거된상태다.
두 replica weights/optimizer SHA 일치 및 CPU 저장본검사 유한성/EMA/RNG/소스일치 확인,
모든 Adam parameter step이 부모 대비 정확히10 증가한것도 검증했다.
trainable SHA9c8df11cc0494c453b36a8f75b0ec397153546b7046a83a667927c5d93ae373e.
optimizer SHAe27f0aa871ae013da47f3221151cd4b7e886bdd2cc1ed34541d814affe823950.
증거 runs/joint-official-ppo-v1/startup-verification.json.
현재 supervisor242831/rank0 GPU0 worker242896/rank1 GPU1 worker242897.
다음episode388 Asteroid8389 /389 Blarglike8390에서계속PPO학습한다.
PPO전환후새heldout평가는390episode시점부터이며 점수개선으로아직주장하지않는다.
마감은원래12월14일18:35:25KST그대로다.

사용자가 고정71 KL hard cap이 아니라 PPO 의도였다고 명시하고 PPO 방식 전환을 요청했다.
기존 runs/joint-official-parallel-v1을 정상 exit0/[0,0] 중단: 정책346, 다음episode386.
부모 checkpoints/slot-0, trainable SHA7ba793840dff21596d46781d52cd3a4744ffed3a575423f413ae8b4675f23239.
optimizer SHA807505bb665684a2912ac3b368cc916681683eb13a16261f7dece3caf830ba74.
가중치/Adam/역할EMA/각rank CPU·CUDA RNG를 그대로 이어받는다. 이전소스 .tools/pre-ppo-source.

현재 runs/joint-official-ppo-v1, config/joint_official_ppo_v1.json.
supervisor242831. child PID와현재버전은 run-state.json/rank-{0,1}/status.json 조회.
상태 data/state/joint_official_ppo.json/joint_official_long.json/qwen_training.json.
로그 data/state/joint_official_ppo_v1_{supervisor,rank0,rank1}.log.
최초마감12월14일18:35:25 KST 유지, 추가72시간부여없음.
현재재개명령 scripts/run_joint_ppo.py --resume-run. 실행중중복실행금지.
처음전환은 --continue-from-run runs/joint-official-parallel-v1.

training/joint_ppo.py 구현:
- 매rollout배치시작 old policy full-vocab/logps 고정, 원래sampling logps와parity검증(mean.15/max1)후teacher-forced old고정.
- token PPOclip epsilon.2, 최대2epoch, rank당16호출미니배치, globaltoken정규화/NCCL SUM.
- old||current exact전체vocab KL의현재미니배치globalmean>.02이면추가step조기종료.
  완료한step은유지한다. target은hard post-step상한이아니다.
- 정책71고정/SHA/beta.02 current||ref penalty만유지, reference hard cap/backtracking제거.
- kl_after는이제old-policy KL, reference_kl_after는71기준KL. 의미혼동금지.
- Advantage기존MC return-배치시작roleEMA, 두rank호출통계로whitening. 새valuehead/GAE없음.
  대화critic subagent는value함수가아니다.
- 여러Adam step이지만policy버전/RL count는rollout배치당1회증가.
  ppo_updates_completed/ppo_optimizer_steps_completed별도기록.
- 시작실패보상보존. 교정은별도CE+refpenalty,게임return생성/EMA갱신없음.
  CE LR은현재scheduled RLlr이하로낮췄고1epoch, auxiliary_optimizer_steps_completed별도.
- 수치오류/한rank예외는배치전체 weights/optimizer/RNGrollback후실패처리, PPO target조기종료와구별.
- supervisor resume은 latest실체크포인트를사용, continuation은양쪽worker중단/원래clock/reference71/beta를검증.
- 기존best164/Cavebots4시드/publicholdout분리보존.

113개전체회귀통과, 마지막재개/Adam복구변경21개회귀추가통과/Ruff통과.
실A6000두장smoke:346→347, 16호출258토큰, 2epoch/4Adam step,
clip fraction0.0019841, 사후oldKL0.000149689/refKL0.000688058.
테스트저장본재복원후양쪽weights/fulloptimizer/각CPU·CUDA RNG정확일치/NCCL합산검증.
.tools/ppo-smoke/restore-verification.json, .tools/ppo_regression.log/ppo_resume_regression.log 증거.
이시험347은부모에섞지않고본학습은실346에서재개한다.
실제첫PPO본업데이트는별도startup-verification.json 검증을따른다.
상세 docs/joint_ppo.md. D:미연결로서버만변경,로컬미러/commit/push/데이터수집/삭제없음.


## 이전 기록: 두 A6000 동기식 병렬 RL 구현·실 정책262 재개 (2026-12-12)

## 본 학습 첫 공동 업데이트 검증 (2026-12-12 13:17 KST)

실제 부모262의 episode214 Asteroid8215 / episode215 Blarglike8216을 병렬 플레이해
**정책262→263**을 승인·저장했다. 66+68=134호출(main133/coach1), 응답2456토큰,
gradient norm0.009124639, 사후 평균KL0.008250583/역할최대0.008297135/
rank별역할최대0.015359826으로 모두0.02 이하, backtrack0회다.
이는 smoke의263과 별개인 실제본학습263이다.
양쪽 replica SHA 일치와 CPU검사 weights/Adam 유한성, rank별 RNG 저장,
원래마감/reference71 SHA/소스고정 일치를 확인했다.
trainable SHA f363551b1baa87f1aee50b6f96ddfb665fe94c78909c34144b6fcbcd27afc06b.
optimizer SHA a8e5e4780ca17286b069f2482e7ad2b73f4083ac6e0a2783389c7ae1ba34ff1c.
증거 runs/joint-official-parallel-v1/startup-verification.json.
다음episode216 OffLine8217 /217 Asteroid8218을 같은새정책으로 병렬플레이하며 계속학습한다.

사용자가 GPU2장 병렬학습/현재checkpoint재개/정책71 reference와KL제한유지를 명시 요청했다.
단일GPU startup-v4를 정상 exit0 중단: 정책262, 다음episode214, RL176/KL적용173/SFT15.
부모 latest.json의 slot-1, SHA2131c93fa6a92bac22688a3a7509d445e06f498e08bd496f4fa0511b3921b637.
optimizer SHA82ac45512a63b7979354f35f6f676257ba08c121e63f1ecf20ade6f2d665b3cf.

현재 runs/joint-official-parallel-v1, config/joint_official_parallel_v1.json.
supervisor164215 / rank0 GPU0 worker164218 / rank1 GPU1 worker164219.
시간은 최초 시작12월11일18:35:25→마감12월14일18:35:25 KST, 연장하지 않았다.
실시간버전·저장·진행은 data/state/joint_official_parallel.json / joint_official_long.json,
출력 run-state.json/progress.json/rank-{0,1}/status.json을 조회한다.
로그 data/state/joint_official_parallel_v1_{supervisor,rank0,rank1}.log.
진행 중 중복실행 금지, 정상중단후 scripts/run_joint_parallel.py --resume-run.
예전 단일GPU 재개명령으로 현재 실행을 덮어쓰지 말것.

training/distributed_context.py + joint_distributed.py + joint_parallel.py 구현.
각rank별별도GPU/다른게임 on-policy rollout→전역토큰정규화→NCCL SUM gradient→동일optimizer step.
PEFT adapter전환 때문에 torch.nn.DDP wrapper대신 명시합산.
양쪽weights/fulloptimizer/EMA/version일치검사후 rank0만atomic2slot저장,
learner.pt에rank별CPU/CUDA RNG저장복원. 단일부모rank0 RNG유지/rank1결정적분리.
전역/역할/각rank역할KL모두0.02이하 승인, 한쪽초과시 양쪽weights/Adam/EMA/RNGrollback.
reference71/beta0.02/target0.02/최대3backtrack/학습률원래대로.
시작보상/교정replay/기존best164/Cavebots4시드평가도보존.
한공동update에policy와RL카운터1증가, episode커서통상2증가. 2배속은아직측정하지않았다.

101개회귀/실제2processCPU테스트통과, Ruff통과.
실2GPU거부path완전rollback, 승인path262→263(16호출261토큰, meanKL0.000681505) 검증.
시험저장본두GPU재복원weights/optimizer/RNG정확일치/NCCL합산검증완료.
.tools/parallel-accept-smoke/restore-verification.json 증거.
시험263은부모에섞지않고 실제262에서본학습재개했다.
구현전소스는 .tools/pre-parallel-source 보존.
상세 docs/parallel_joint_rl.md. 실제첫본업데이트검증은별도추가기록을따른다.
D:미연결로원격서버에변경, C:미러나정식D:로컬반영/commit/push주장금지.

## 이전 기록: 시작 실패 교정·보상 변경 완료, RL 재개 검증 (2026-12-12)



재개 후 첫 새보상 RL 업데이트까지 저장·검증했다:
Blarglike8186/episode185의72개 호출/1222토큰이 모두 유효return을 받아
정책233→234 실제가중치변경, grad norm0.005671050,
사후 평균/역할최대KL0.000179082<0.02,reference71불변.
trainable SHA 22949747083ada83bc394cc1701c38b2bd47d9e1c1b41063d5512761bf5077d6.
현재 다음episode186 OffLine8187을플레이중이며 계속학습한다.

현재 실행은 runs/joint-official-startup-v4, config/joint_official_startup_v4.json이다.
supervisor 138186/child 138190, GPU1 A6000.
상태 data/state/joint_official_long.json/qwen_training.json,
로그 data/state/joint_official_startup_v4.log / joint_official_startup_v4_supervisor.log.
원래 시작12월11일18:35:25/마감12월14일18:35:25 KST 유지.
원래정상RL정책218에서CE15회승인→233, 다음RL episode185/Blarglike8186에서실제RL을재개했다.
현재실시간버전/카운터는progress를조회할것. CE카운터와RL카운터를구분한다.

보상수정·데이터158개·teacher20회검증·과거152입력정확일치·기존실패2171호출감사는아래v3항목과같다.
첫CE8회뒤시작0/8로개선이없어교정LR을높이는v4로전환했지만,
새배치KL이상한을초과해1e-5/5e-6/2.5e-6/1.25e-6제안모두거부하고233을복구했다.
Reference71/beta0.02/target0.02와RL학습률을완화하지않았다.
v4recipe는CE최대48/전체승인상한64지만초기단계는15승인에서종료했고,
이후30RL episode마다교정2배치를다시시도한다.
v3원시기록/소스스냅샷과v4전환기록모두보존한다. v3source는 .tools/pre-startup-v4-source.

동일40001~40008 seed/20초/최대8결정/temp0.6모델단독검증:
정책218 시작0/8 → 정책233 시작2/8. 두성공40002/40006은menu각약2초.
아직6/8실패이므로시작버튼문제완전해결로주장하지말것.
실제재개Blarglike185의transitions에는menu대기음수/최초playing성공양수보상이기록됐고,
게임metric이없는첫호출도유효return을갖는것을확인했다.
게임점수는원래값, SFT는game return을만들지않으며EMA불변/KL상한유지검증.
최초재개검증 runs/joint-official-startup-v4/startup-verification.json.
문서 docs/startup_correction.md/README 최신실행포인터를갱신했다.
93개단위/회귀/Ruff통과, source SHA유지확인. 추가SFT/최초새보상RL이끝난정확한버전은최신파일확인.
현재재개명령은 scripts/run_joint_long.py --resume-run (이미실행중이면중복실행금지).
모든기존checkpoint/best164/원시로그/실패상태보존, 원본자료삭제·새수집·commit/push없음.
D:부재로원격작업이며C:미러반영으로주장하지않는다.

## 최신: 시작 실패 보상·실행 검증 교정 데이터·교정 학습 v3 (2026-12-12)

사용자가 시작 실패도 학습하고 시작 버튼 실패 교정 데이터를 만들어 이어 학습하라고 요청했다.
현재 v3 supervisor 133738/child 133787, GPU1 A6000.
출력 runs/joint-official-startup-v3, 설정 config/joint_official_startup_v3.json.
상태 data/state/joint_official_long.json/qwen_training.json,
로그 data/state/joint_official_startup_v3.log / joint_official_startup_v3_supervisor.log.
정책218/optimizer/EMA/RNG/다음RL episode185에서 복구했다.
원래 시작12월11일18:35:25/마감12월14일18:35:25 KST를 유지한다.
현재 단계는 시작 전후 검증과 초기 교정 지도학습이며 완료 여부는 최신 progress를 조회할것.

기존KL실행의 마지막Blarglike185는 확률재계산 불일치 guard로 실패했다.
미승인 업데이트는 적용되지 않았고 마지막 정상정책218/커서185가 남아 있다.
원래 failed 상태·원시로그를 보존했고 정상중단으로 고쳐쓰지 않았다.
새 guarded_policy_update는 기준mean0.15/max1.0을완화하지않고,
문제rollout전체를격리하고모델/버전/EMA불변을확인한다. 반복되면기존9회guard로정지한다.
다른 오류/NaN은 계속실패처리한다.

새 보상 training/startup_reward.py:
명시적인 menu 대기시간당-0.001, 최초menu→playing성공+0.05,
시작못한채메뉴에서에피소드가끝나면-0.1.
원래게임점수와분리한training-only성분이며불명reader/브라우저오류는교정하지않는다.
원래score_delta/game_reward_valid/startup_reward/startup_events/reward_source로구분기록한다.
자동시작보너스없음/반복restart보너스없음/평가learn=False에서는미적용.
기존38실패episode의2171호출을재계산해전부음의return이생기는것을검증했다.
data/startup_correction/v1/reward-audit.json은감사이며오래된행동을on-policy로학습하지않았다.

교정 데이터 data/startup_correction/v1/manifest.json:
158고유입력(과거실패152+새시작/키보드anchor6), Asteroid156/OffLine1/Blarglike1.
38실패episode의메인공개입력만추출, Cavebots/evaluation-*는사용하지않았다.
Play의원본화면중심800,625를공식click으로실행해playing진입확인.
새브라우저20회(Asteroid12/OffLine4/Blarglike4) 모두teacher동작검증.
과거152입력의tokens/attention/pixels등이원래rollout.pt와정확히일치하는지실GPU에서확인했다.
과거상태152개를그대로복원해실행한것이라고주장하지말것.
모델런타임에자동클릭/DOM접근을추가하지않았다. source/helper는training/startup_data.py.

교정학습 training/startup_curriculum.py:
현재공유언어LoRA/optimizer로응답CE+고정ref71전체vocabKL, 목표0.02/beta0.02그대로.
게임return을만들어CE로사용하지않고, CE에서는역할EMA를갱신하지않는다.
각배치Asteroid교정4+다른게임키보드anchor1+기존gameplay/coach등KL보존입력1.
초기최대24단계/LR2e-6,8단계마다Asteroid별도seed40001~40008/20초/최대8결정실모델시작검증.
8/8이면초기교정종료, KL거부면상한완화없이RL로넘어간다.
이후새보상RL+30episode마다교정2배치, 교정승인상한64.
sft_updates_completed는RL updates_completed와별도이며모델버전은둘다반영한다.
기존Cavebots30회평가와best정책164체크포인트를보존한다.

93개단위/회귀+Ruff+diff검사통과.
실GPU probe .tools/startup-gpu-probe/verification.json:
정책218→219의CE실제업데이트,후KL평균0.0005072/역할최대0.0012772<0.02,
reference71/EMA불변확인. 이시험모델은본실행부모에섞지않았다.
실제브라우저에서의도적메뉴실패는음의return,클릭성공은양의return,
원래게임점수는둘다0인것도확인했다.
문서 docs/startup_correction.md, README, 기존KL문서에최신포인터추가.
현재v3중단후동일설정/소스재개는 scripts/run_joint_long.py --resume-run.
전환처음은 --continue-from-run runs/joint-official-long-kl-v2 로실행했다.
이전소스7개는 .tools/pre-startup-source에보존한다.
D:부재로원격작업이며C:미러반영/commit/push/수집재시작/삭제는없다.

## 최신: 정책71 고정 KL 제약 추가·정책74에서 장기 RL 재개 (2026-12-11)


본 실행 첫 KL 업데이트 확인

정책74→75의 실제 KL 적용 업데이트를 승인하고 저장했다.
OffLine8004에서 main86호출(유효 보상85개)/1376응답토큰이 손실에 참여했다.
이 에피소드에는 sub-agent 호출이 없어 KL 적용 후 coach가 학습됐다고 주장하지 않는다.
grad norm0.004530562, 평균 KL0.000585664→0.000701032,
target0.02 이하/추가 backtrack0회/reference71 SHA 불변을 확인했다.
KL penalty는 보상 최적화와 함께 사용하므로 승인된 업데이트마다 KL이 감소해야 하는 것은 아니다.
가중치·optimizer 상태가 모두 finite이며 체크포인트를 검사했다.
현재 전체 업데이트4회 중 KL 적용1회, 다음은 Asteroid Capitalist8005다.
실행 전체나 점수 개선이 완료됐다는 뜻이 아니다.

새 trainable SHA: 196f5fe8c8c6fb13c8bcd2fbd40549bbb289f0e8b999b0483dad431ec93361fd.
새 adapter 파일 SHA: 8710ae3b188aa61c4274fb21de12751b961ad4fc7c739456d53a4af772733b5d.
원래 시작·마감/부모74·커서3/reference71/소스SHA/최신체크포인트가일치하는 증거:
runs/joint-official-long-kl-v2/startup-verification.json.


사용자가 정책71 고정 reference/KL penalty/target KL을 명시적으로 요청했다.
기존 v1은 현재 episode까지 마무리해 정책74/실제3업데이트/다음episode3으로 exit0 중단했다.
부모 runs/joint-official-long-v1/checkpoints/slot-0,
trainable SHA9139519c9d9b9b9c1b8e3944fde2a5649ae166a9d5c3fe521555b9c08d2ba333.
이 부모·optimizer·EMA·Torch RNG·커서를 그대로 복구해 새 KL 실행을 시작했다.
reference만 runs/joint-official-main-v2/final 정책71로 고정한다. 학습을71로 되돌리지 않았다.

현재 supervisor 19542/child 19544, GPU1 A6000 한 장.
출력 runs/joint-official-long-kl-v2, 설정 config/joint_official_long_kl_v2.json.
상태 data/state/joint_official_long.json 및 joint_official_main.json/qwen_training.json.
로그 data/state/joint_official_long_kl_v2.log / joint_official_long_kl_v2_supervisor.log.
시작은 원래2026-12-11 18:35:25 KST, 마감도 원래12월14일18:35:25 KST 그대로다.
현재 OffLine8004(episode3)부터 재개했으며 실제 KL 승인 카운터는 kl_updates_completed다.
전체 updates_completed에는 기존3개 업데이트가 포함된다. 첫 KL 결과는 learning.jsonl을 확인할것.

KL 구현 training/joint_kl.py:
- 동일 frozen NF4 base + 학습 default/ref71 LoRA, reference는 optimizer 제외/gradient 금지/SHA고정.
- temperature0.6의 전체vocabulary forward KL(current||policy71), 모든 응답토큰prefix에 대해 계산.
- beta0.02, target0.02 nats/token. 보상 없는 호출도 KL에만 포함하며 게임 보상을 조작하지 않는다.
- optimizer.step 뒤 전체 평균과 각 역할 평균이 모두target 이하일 때만 승인한다.
- 초과하면 weights/optimizer moments·step·LR/정책버전/EMA/Torch RNG를 정확히 복구,
  LR을1/2로 최대3회 추가 시도. 전부 초과하면 업데이트 취소, threshold 자동완화 없음.
- 실제 관측한 rollout prefix들의 평균 제한이며 모든 미관측 상태나 각 토큰 개별상한 보장이 아니다.
- reference FP32분포CPU캐시2GiB, 초과분 .tools 임시파일, 정상종료 시 정리.
- 체크포인트는 학습 어댑터만 저장한다. 복구 시 고정ref71을 다시 로드한다.
기존on-policy REINFORCE/역할EMA/grad clip1.0/LRcosine/프롬프트v3/30episode평가를 유지한다.

검증81개 CPU/회귀와 Ruff/diff검사 통과.
실제GPU smoke .tools/joint-kl-smoke에서 전평가→KL업데이트→후평가 exit0,
정책74→75, 평균KL9.6179e-5→3.8168e-5, reference71동결 확인.
이 시험모델75는 본 실행 부모에 섞지 않았다.
별도 실GPU검사에서target1e-12로 두 제안을 의도적으로 거부했고,
가중치/optimizer moments·step/버전/EMA/CPU·CUDA RNG의 정확한 복구를 확인했다.
그후 승인된75체크포인트를재로드해도 reference는71인 것을 검증했다.
증거 .tools/joint-kl-smoke/gpu-rollback-verification.json.
문서 docs/joint_kl_control.md와 README, 기존운영문서에 최신실행포인터를갱신했다.

새전환은 scripts/run_joint_long.py --continue-from-run runs/joint-official-long-v1로 수행했다.
migration.json은원래시간/부모SHA/버전74/커서3을보존한다.
현재KL실행 중단 후 같은소스·설정재개는 기본 scripts/run_joint_long.py --resume-run이다.
continue-from-run은새출력폴더로알고리즘전환할때만사용하며 resume-run과동시사용금지.
이전v1/source manifest는불변, 변경전소스4개는 .tools/pre-kl-source에보존했다.
기존SFT중단/기존가중치·자료보존/GPU0기존추론유지. 수집·다운로드·삭제·commit/push없음.
D:부재로원격저장소에서작업했으며C:미러반영이라고주장하지않는다.

## 최신: 정책71에서 72시간 공동 강화학습 시작 (2026-12-11)

본 실행 첫 실제 업데이트까지 확인했다. OffLine seed8001/84결정/원점수63,
유효 main84호출+coach1호출/1377응답토큰으로 정책71→72.
공유 gradient norm0.007699705, coach 개별 gradient0.002008188로 모두 양수다.
가중치 SHA 6276b0e6...→828809f8635d6ed632f009af6760216b2f146a3c4015d3d9f938af5d59a55b1e.
최신 adapter 파일 SHA cac594a0644afeaee31bd2cc0781941d68dc2223faf926773a0585f68f07e324.
16,232,448개 학습 가중치와 저장된 optimizer 상태가 모두 finite이고, 확률 재계산 일치 검사도 통과했다.
runs/joint-official-long-v1/startup-verification.json에 실제 체크포인트 검증 증거를 보존했다.
학습 전 Cavebots5101/5102/5103/5104는 원점수56/미시작0/94/94,
정규화 평균0.10166667이다. 이전 v2의2시드평균0.14와 직접 비교해 학습 악화/개선이라고 해석하지 않는다.
현재 정책72로 Asteroid Capitalist seed8002를 플레이하며 계속 학습 중이다.
실행 전체나 성능 개선을 완료했다고 주장하지 말것.

사용자가 장기 강화학습을 요청해 공식-only RL 정책71에서 새 실행을 시작했다.
시작 2026-12-11 18:35:25 KST, 마감 2026-12-14 18:35:25 KST.
현재 supervisor 13912/child 13921, 물리 GPU1 A6000.
독립 백그라운드 세션이며 공유 qwen_training.lock을 보유한다. GPU0의 기존 추론은 유지한다.
출력 runs/joint-official-long-v1, config/joint_official_long_v1.json.
상태 data/state/joint_official_long.json 및 joint_official_main.json/qwen_training.json.
로그 data/state/joint_official_long_v1.log / joint_official_long_v1_supervisor.log.
실행 scripts/run_joint_long.py, 학습 training/joint_long.py. 운영 docs/joint_official_long.md.

공식 train3게임 순환, seed8001부터 증가, 3000회는 상한이고 실제 종료 기준은72시간이다.
최대120게임초/128결정, LR5e-7→1e-7 cosine, NF4/rank8/temp0.6/max_pixels65536,
role-scoped-json-v3/강제 위임 진단false, 공유 LoRA on-policy REINFORCE/역할EMA 유지.
Cavebots5101~5104 초기/30학습episode마다/종료 평가.
공개 개발 평가 반복이며 숨은 test 일반화 증거가 아니다.
latest.json이 두 슬롯의 모델·optimizer·EMA·Torch RNG·다음episode 커서를 원자적으로 게시한다.
평가한 snapshot과 best.json의 개발 최고점 모델은 별도로 보존한다.
--resume-run은 동일 설정/추적 소스/최초 마감을 유지하며 미완료episode에 attempt번호를 붙인다.
예산 만료/정상 에피소드 상한 완료 후에는 조용히 새 예산으로 재시작하지 않는다.
여유50GiB/연속driver실패3/연속무업데이트9/소스변경/NaN·분포불일치에는 정지한다.

사전 CPU/회귀68개 통과, Ruff통과. .tools/joint-long-smoke에서20초/8결정 실게임3회
(전평가→학습→후평가) 정상 완료, 정책71→72/메인7유효출력/실제 가중치변경.
저장된 신규 슬롯을 별도 GPU 프로세스에서 다시 로드해 optimizer LR/EMA/가중치SHA/
finite원소/다음episode커서까지 검증했다. restoration-verification.json을 볼것.
이 진단정책72는 본 실행 부모에 섞지 않았다.
본 실행은 원래 runs/joint-official-main-v2/final 정책71에서 복구해 초기평가를 끝내고 학습 중이다.
실제 본 실행 업데이트 시작 증거는 후속 startup-verification.json과 최신 상태를 확인할것.

이전 v2 완료 모델71 및 SFT10582·최적500은 보존한다. 수집/다운로드/삭제/commit/push는 없다.
D: 로컬 부재로 원격 저장소에서만 작업했으며 C: 미러에 반영했다고 주장하지 않는다.

## 최신: 추가 RL v2 완료·접속 복구 후 검증 (2026-12-11)

SSH가다시인증돼최신상태를조회했다. 아래의추가학습진행중기록은과거다.
v2는오늘11:18 KST에exit0으로끝났다. 60학습/4개발평가완료, 약3시간36분.
실제업데이트45회, 보상측정구간미확보15회제외, 정책26→71.
main3408/coach13/perceive3/critic1개출력의실제양수gradient로공유LoRA학습확인.
최종 runs/joint-official-main-v2/final, 가중치16,232,448원소모두finite.
최종adapter파일SHA6fa39e40acd83361bd4b2657ff0b2be5e146063ddc5f62116487cb82c0e9dd42.
trainable SHA6276b0e6ca8c380d46243ef8386ff89fdf33cb3cac7b27b184847f17b0dfb16b.
마지막업데이트SHA와최종모델일치, 완료검증 completion-verification.json에보존.

같은수정프롬프트/120초Cavebots5101:62→82,5102:87→86.
원점수평균74.5→84,정규화0.12416667→0.14,상대+12.7517%.
공개2seed의관측개선이며한seed는1점하락, 통계적일반화증거로주장하지않는다.
이전prompt A/B+44.7%와다른비교다.
Asteroid20회모두0점/Blarglike대부분1점으로여전히문제가남는다.
4625결정중protocol fallback74(1.6%), main return0.
주요잔여오류Play/play키54건, driver_error0.
summary.invalid_decisions130에는게임종료거절등도포함돼프로토콜오류74와혼동하지말것.

상태data/state/joint_official_main.json/qwen_training.json=complete, active_episode=null.
문서docs/joint_official_more_v2.md완료추가. 새학습/가중치교체/기존데이터삭제없음.

## 최신: 수정 프롬프트로 정책26 추가 RL v2 실행 시작 (2026-12-11)

첫추가optimizer업데이트까지확인했다: 정책26→27, OffLine7101 87결정/raw63.
유효main86호출/1377토큰, grad_norm0.00701804, weights SHA
ed98552a...→8c0b597ec7933c5d4319418f60485926dcc56331065411526a243efc760aad9c.
latest adapter파일SHA799a99ac69665a3e56b403c7de57b1a3271a075c383f12e889c169dd9895e10a.
첫회에서서브출력은없었다. 서브는호출될때공유정책학습에참여하며강제로호출하지않았다.
runs/joint-official-main-v2/startup-verification.json에증거보존.
마지막확인은정책27로Asteroid7102 실제플레이중, 오류없음이었다.
새학습전Cavebots기준값은62/87이고이전prompt A/B82/84와섞지말것.
이실행은60회목표중계속진행중이며전체학습완료라고주장하지않는다.


사용자가 "더 학습 해봐"라고 요청해 추가60에피소드(공식3게임각20회)를 시작했다.
현재 supervisor273101/child273104, 물리GPU1 A6000.
설정 config/joint_official_main_v2.json, 출력 runs/joint-official-main-v2.
부모는 runs/joint-official-main-v1/final 정책26이며파일SHA6a4a7fee...및초기trainable SHA ed98552a...일치확인.
새프롬프트 role-scoped-json-v3와소스SHA가이전검증본과일치한다.
LR1e-6/temp0.6/rank8/max_pixels65536/96tokens, 학습방법은기존공유LoRA REINFORCE/역할EMA그대로다.
새 train seeds7101~7160, heldoutCavebots5101/5102, 각120게임초/128결정.
diagnostic_delegate_first=false. 서브호출은메인자율이다.
학습전기준평가2회→학습60회→후평가2회. 이번전후모두동일수정프롬프트로평가한다.
시작당시에는초기기준평가중이었으며실제업데이트는새 learning.jsonl/progress.json을확인할것.

현재상태 data/state/joint_official_main.json 및 qwen_training.json이v2를가리킨다.
로그 data/state/joint_official_main_v2.log / joint_official_main_v2_supervisor.log.
이전v1의run-state/최종부모26/중단SFT10582·최적500/데이터는보존했다.
공유훈련lock으로중복실행을막는다. 감독기완료집계시마지막active_episode잔여값을summary로정정하도록보완했다.
새데이터수집/Torch설치/기존가중치덮어쓰기/commit/push는없다. 로컬D:부재상황이전과동일,원격작업이다.
운영설명 docs/joint_official_more_v2.md.

## 최신: 프롬프트 수정 전후 실제 게임 점수 비교 완료 (2026-12-11)

사용자의 "점수 개선도 확인해" 요청 완료. 아래 진행 중 기록은 과거다.
runs/prompt-score-v3의 두 워커 모두8episode씩, 총16회/8쌍 정상완료.
정책26/NF4/temp0.6/96tokens/max_pixels65536 고정, 네 공개게임×seed5101/5102×원본/수정×120게임초.
같은쌍같은GPU/시드/RNG/예산, 실행순서counterbalance. 위임강제진단프롬프트없음.
기존 원본 실행기 스냅샷 SHA는 과거 본실행과 동일, 수정은 role-scoped-json-v3.
가중치 전후 동일/두GPU동일/소스·harness동일/모델파일6a4a7fee...변경없음확인.
학습·optimizer.step·가중치교체는없었다.

원점수(5101,5102):
OffLine 원본46,46→수정47,47.
Asteroid 원본0,0→수정0,미시작0.
Blarglike 원본1,1→수정1,1(양쪽정규화0).
Cavebots 원본미시작0,94→수정82,84.
공개4게임매크로정규화평균0.03430805→0.04962815,
절대+0.01532010/상대+44.6545%. 3승4무1패.
개선주원인은Cavebots첫시드시작실패해소, 다른시드는94→84저하.
OffLine+1은작은타이밍차이일수있고Asteroid는미해결이다.
두seed공개개발평가라숨은대회test나통계적일반화증명이아니다.

실제응답지표: 원본462결정/수정523결정.
main return87→0, protocol fallback98(21.21%)→6(1.15%).
수정잔여는 key=Play4건, 호출예산초과1건, unknown op1건이다.
종료직전등게임거절원본8/수정7은프로토콜오류와분리했다.
이값을이전30회RL의376return/438invalid와섞지말것.

최종 runs/prompt-score-v3/report.json / verification.json,
각gpu0/gpu1의manifest.json/result.json/개별episode및전체원시트레이스보존.
상태 data/state/prompt_score_compare.json=complete.
문서 docs/prompt_gameplay_comparison.md 및 docs/delegation_prompt_fix.md 갱신.
기존SFT중단/정책26학습완료상태유지, 새학습자동시작없음. 로컬D:부재는이전과같다.


## 진행 중: 프롬프트 수정 전후 실제 게임 점수 비교 (2026-12-11)

사용자가 "점수 개선도 확인해"라고 요청해 실제 공개4게임 paired A/B를 시작했다.
가중치 정책26 고정, 기존원본(shared-v1) vs 수정(role-scoped-json-v3), seed5101/5102,
조건별 최대120게임초/128결정, 총16episode/8쌍. 학습이나optimizer.step은없다.
실행 scripts/eval_prompt_gameplay.py; 원본스냅샷은이전본실행manifest의SHA와일치확인.
동일쌍은같은GPU,동일seed·샘플링RNG. 시드별원본/수정순서를번갈아배치한다.
GPU0:OffLine/Blarglike(worker248050), GPU1:Asteroid/Cavebots(worker248051).
각worker8episode, 원래부터있는GPU0의별도추론프로세스는중단하지않았다.
평가외warmup(두prompt모두)뒤실제Game실시간드라이버를사용한다.
중간에추적중소스5개를수정하면평가가중단되므로완료전해당파일수정금지.
submission/delegation.py, submission/delegation_prompts.py, training/joint_online.py,
training/joint_policy.py, scripts/eval_prompt_gameplay.py가추적대상이다.

출력 runs/prompt-score-v3/gpu0 / gpu1, 상태 data/state/prompt_score_compare.json.
로그 data/state/prompt_score_v3_gpu0.log / gpu1.log.
워커status.json 및episode.json/progress.json으로확인한다.
완료후 python scripts/summarize_prompt_gameplay.py runs/prompt-score-v3로report.json 생성.
두result.json모두완료/동일가중치/16episode/같은GPU·예산으로짝비교인지검사한다.
집계산술/중복/짝누락/GPU불일치거부/실행순서counterbalance inline selfcheck통과.
상세방법 docs/prompt_gameplay_comparison.md.
초기첫쌍 OffLine46→47, Asteroid0→0; 확정결론아니며전체결과기다릴것.
기존SFT와30회RL은완료/중단상태그대로이고이번평가결과를이전120초결과와섞지말것.

## 최신: 메인 return 프롬프트 수정·실제 모델 비교 완료 (2026-12-11)

사용자가 프롬프트로 메인 잘못된 return을 고치도록 요청했다.
현재 기본 Agent/DelegatingAgent는 submission/delegation_prompts.py의 role-scoped-json-v3를 사용한다.
메인에 return JSON 예시를 보여주지 않고 act/call만 허용한다.
parent없는MAIN 역할 및 child결과 수신후에도MAIN을 유지하도록 시스템/마지막 컨텍스트 양쪽에 표시한다.
서브는역할별return/call, skill은act/return/call을 유지한다.
JSON바로시작규칙을 추가했다. 런타임 return거부/skip fallback은 그대로이며 잘못된 출력을 act로 변환하거나 decoder를 강제하지 않는다.
training.joint_online의 manifest 해시에 새 prompt모듈도 포함한다. submission의 py파일 함께배포할것.

고정 정책26/temperature0.6/96tokens의 동일 화면·동일 RNG A/B:
- 메인42요청 return오류4→0, 유효출력38→42, skip출력0→0.
- 서브8요청 허용출력8→8. 새후보는return4/call4이며 "8개모두return"이라고 주장하지 말것.
- 원본 token IDs/attention/pixels와50요청모두정확히일치하는재구성확인.
- 가중치전후SHA동일. 정책26파일6a4a7fee...변경없음.
- 실제모델+실행기의동결관측진단3개모두main call→coach return→main act, 3호출완료/fallback0.
- 진단은프롬프트로coach호출을요청했고실제게임플레이/자연위임평가가아니다.
- 단위/회귀61개통과, Ruff와diff whitespace검사통과.

첫역할분리v2는return4→0이나설명문/길이등때문에유효출력38→27로악화돼채택하지않았다.
해당실패후보와입력newline경계진단도각각보존했고최종v3와섞지말것.
수정원본 .tools/prompt-return-v2/delegation_before.py,
최종결과 runs/prompt-return-v3/report.json / paired.jsonl / manifest.json / exact-input-proof.json / graph-probes.json.
report의v1/v2라벨은원본/해당실행후보를뜻하며실제후보버전은manifest.prompt_version을볼것.
운영포인터 data/state/delegation_prompt_fix.json, 문서 docs/delegation_prompt_fix.md.
전체과거376건해소나실제게임점수개선을입증한것이아니다.
새SFT/RL학습은시작하지않았다. 기존30회RL은완료상태로보존했고가중치/게임자료는변경하지않았다.
이전과같이D:부재로원격저장소에만반영했다. C:미러작업이나commit/push는없다.


## 최신: 공식 공동 RL 본 실행 완료 확인 (2026-12-11)

본 실행은 01:19 KST에 exit0, 약1시간42분으로 끝났다. 아래의 실행 중 기록은 과거 이력이다.
현재 supervisor221395와 child221444는 종료됐고 새 학습을 시작하지 않았다.
30학습/4개발평가, 실제 업데이트23/판독구간미확보 제외7, 정책3→26.
main1393/coach6개 실제 호출이 학습에 참여했다.
최종 runs/joint-official-main-v1/final, adapter16,232,448원소 finite.
파일SHA 6a4a7fee72b6f28e8b8ccdcc515ad77e6a131719f36537f83c205a682326db94.
최종 trainable SHA ed98552a1db202de8d0356b539fb65c71b30070d335cc5957c2d401a9ea01ce9.
완료 검증 runs/joint-official-main-v1/completion-verification.json.
상태 data/state/joint_official_main.json / qwen_training.json은 complete/30학습/4평가/active_episode=null로 파일 기준 정정했다.

성능은 개선되지 않았다: Cavebots seed5101 88→0(시작 실패), seed5102 94→105.
정규화 평균0.15166667→0.0875, 약42.3% 저하. 두 공개 seed라 통계적 유의성은 주장하지 않는다.
OffLine 학습 최고64, 대부분46; Asteroid10회 모두0; Blarglike 대부분1/정규화0.
전체2130결정 중invalid/fallback438(20.6%), 메인 잘못된 return376이 주원인이다.
브라우저 driver_error/NaN가중치 오류는 없지만 플레이 오류가 없었다고 말하지 말 것.
다음은 단순 추가 학습보다 메인/서브 프로토콜 혼동·시작 화면 실패·보상/학습 불균형을 점검할 필요가 있다.
이번 상태 확인에서는 새 학습/기존 가중치 교체/코드 수정/데이터 삭제를 하지 않았다.
원래 정책3과 중단한 외부자료 SFT10582/최적500은 그대로 보존돼 있다.


## 최신: 사용자 요청으로 SFT 중단, 공식 게임 공동 RL 본 실행 시작 (2026-12-10 KST)

이 항목이 아래의 "기존 72시간 본학습 계속" 이력보다 최신이다. 기존 SFT를 다시 시작하지 말 것.
사용자가 "본학습 중단하고 현재 구조의 강화학습으로" 전환을 명시적으로 요청했다.
DDP rank95358/95359에 callback이 처리하는 SIGTERM을 보내 step10582에서 최종 저장/정상 exit0.
supervisor94407/wrapper95350/torchrun95351/두 rank가 모두 사라졌음을 확인했다.
최신 checkpoint10582, 최적 checkpoint500 모두 adapter32,464,896원소 finite,
optimizer260,144,179bytes/scheduler/RNG/trainer_state 보존 확인.
이전 SFT 상태는 data/state/qwen_balanced_72h.json 및 기존 run-state.json에 stopped_by_user로 기록했다.

현재 본 실행:
- supervisor221395, training child221444. 독립 세션으로 실행되어 채팅 종료 뒤에도 계속된다.
- scripts/run_joint_main.py가 공유 data/state/qwen_training.lock을 보유한다.
- GPU1 RTX A6000 한 장 / NF4 공유 LoRA. GPU0의 별도 프로세스는 건드리지 않았다.
- 현재 상태는 data/state/joint_official_main.json 및 data/state/qwen_training.json.
- 로그 data/state/joint_official_main_v1.log / joint_official_main_supervisor.log.
- 출력 runs/joint-official-main-v1, 설정 config/joint_official_main_v1.json.
- 부모 runs/joint-official-smoke-d62117120b/final의 정책 버전3/optimizer/역할 기준값을 복구했다.
- 외부 SFT checkpoint10582를 RL 초기값으로 섞지 않았다. 공식-only RL 부모다.
- 로컬 Qwen 기본 모델 두 shard를 리비전851bf...의 metadata SHA256과 전체 대조했다. 새 다운로드/Torch설치는 없다.
- 공식 train off_line/asteroid_capitalist/blarglike 각10회, 총30에피소드, 최대120게임초.
- train seeds6101~6130, 개발 평가 cavebots5101/5102 전후 각2회. diagnostic_delegate_first=false.
- LR1e-6/temp0.6/rank8/max_pixels65536, 기존 검증된 on-policy REINFORCE/역할 EMA.
- 초기 개발 평가 두 번 뒤 학습을 진행하고, 마지막에 후평가/최종 체크포인트를 저장한다.

첫 업데이트를 실제로 확인했다:
OffLine seed6101 79결정/원점수46/정규화0.05889885.
미측정 첫 호출을 뺀 main78호출/1470토큰으로 정책3→4.
gradient norm0.01458866, 가중치 변경 및 latest/adapter/learner.pt 저장 확인.
첫 업데이트의 trainable SHA:73de12db03c491fcd9115c07982148d0fb107997b89f800660a1efd470715da0.
첫 latest 가중치 파일 SHA:df97b00d685471ae3a899b79d988fb841ab60631618ad08f70e2cd6c5a29dc62.
첫 에피소드는 메인이 직접 행동만 선택했고 sub-agent 출력이 없었다.
역할을 강제로 호출시키지 않았으며 이 업데이트에 coach gradient가 있었다고 주장하지 말 것.
공유 모델과 선택 시 서브 출력의 학습 구조는 그대로다.

초기 Cavebots120초 기준값은 seed5101 raw88/0.14666667, seed5102 raw94/0.15666667.
이전 8결정 진단과 직접 비교해 개선이라고 주장하지 말 것.
마지막 확인에서 Asteroid Capitalist 두 번째 학습 에피소드가 실제 플레이 중이었다.
현재 학습 전체가 완료됐다고 말하지 말고 최신 상태/진행/weight 파일을 조회할 것.
이전 진단 data/state/joint_official_rl.json은 정책3 완료 결과를 보존하며 본 실행 상태가 아니다.
전환 감사와 원래 SFT 상태: data/state/sft_to_joint_rl_switch.json.
운영 상세: docs/joint_official_main.md.
로컬 D:부재 문제는 이전과 같고 이번에도 원격 저장소에서 작업했다. 새 수집/기존 데이터 삭제/commit/push는 없다.


## 최신: 메인·서브 agent 공동 RL 구현 및 GPU 검증 (2026-12-10 KST)

사용자의 고정 라우터 교체 요청에 따라 기본 submission/agent.py와 graph_agent.py를 DelegatingAgent로 바꿨다.
메인이 coach/critic/perceive/skill을 호출하고 복귀를 받는다. skill은 여러 외부 게임 스텝 동안 실행될 수 있다.
기존 고정 경로는 training.cli --agent graph-legacy, 기존 단일 actor는 --agent llm / submission/flat_agent.py로 명시한다.
--learn-graph-router는 기존 graph-legacy에만 적용한다.

training/joint_online.py + joint_policy.py는 공유 Qwen3.5-4B 언어 LoRA를 공식 게임 실시간 보상으로 함께 학습한다.
방법은 on-policy REINFORCE/역할별 이전 EMA 기준값이며 PPO나 학습된 value head라고 부르지 않는다.
현재 게임 값만 보지 않고 판독기의 animation-frame best_value를 우선하는 최고 점수 보상,
시간 할인/추론 비용, 판독 누락 구간 제외, stale rollout 거부, 응답 토큰만의 loss, optimizer/RNG 복구를 포함한다.
모든 역할은 하나의 LoRA/optimizer를 공유하고 호출·복귀 토큰도 학습 대상이다.

최종 검증: 학교 RTX 3070 8GB, Naru d62117120b 종료 코드 0 / session 7e5eb360 delivered.
runs/joint-official-smoke-d62117120b/final에 정책 버전 3 adapter/processor/learner.pt/policy.json이 있다.
data/state/joint_official_rl.json이 최종 상태를 가리킨다.
최종 adapter 파일 SHA256: 38fcf66a1d940270f04259a11486c66fea12deac54a05cded467e3e42919bb11.
앞선 성공 작업 a5c24fefe2와 합쳐 main 24호출 + coach 3호출 / 481응답 토큰 / 실제 공동 업데이트 3회.
메인/coach의 개별 0이 아닌 gradient, 실제 가중치 변경, 부모 가중치·역할 기준값 재개 연속성,
최종 파일 수신 해시, GPU 실행 소스 3개의 현재 SHA 일치까지 확인했다. 단위/회귀 55개 통과.

OffLine 원점수 46, Cavebots seed5101 전후 0, seed5102는 16→17.
실시간 8결정짜리 진단이며 성능 개선이나 미지 게임 일반화의 증거가 아니다.
진단 프롬프트의 coach 호출 요청은 유효 점수 기준값 이후에만 둔다.
첫 실패 작업 98f126690c는 시작 화면 coach가 보상 미측정으로 제외돼 assertion에 실패했으며 별도 실패 폴더에 보존했다.
v2 보상의 snapshot 최고값 문제와 수정 보상 후속 검증도 docs/joint_subagent_rl_results.md에 구분해 기록했다.

본 설정 config/joint_official_rl.json: 공식 train off_line/asteroid_capitalist/blarglike, 개발 holdout cavebots.
사용자가 승인한 이 실험만의 공개 게임 분리이며 registry sample 규칙을 변경하지 않았다.
기본 Qwen에서 새 LoRA로 시작했고 후속 실험은 그 공식-only RL 상태만 재개했다. 외부 SFT adapter/수집 데이터는 사용하지 않았다.
30에피소드 본 설정은 준비만 했고 이번 기능 검증에서 장기 새 학습을 자동으로 시작하지 않았다.

기존 72시간 본학습 supervisor 94407 / child 95350는 마지막 확인에서도 살아 있었다. 코드·데이터·설정·모델을 건드리지 않았다.
로컬 지정 D:/files/github/Generalist-Gaming-Agent가 ENOENT이므로 이번 코드는 원격 /home/kasm-user/Generalist-Gaming-Agent에만 반영됐다.
C: 미러나 이전 gaimu_agento에서 작업하지 않았고 로컬 동기화/commit/push했다고 주장하지 않는다.
이 작업으로 수집기/490GB 재다운로드를 시작하지 않았다.
세부 계약과 실행 명령은 docs/joint_subagent_rl.md를 참고한다.


## 완료: 본학습 train/검증/대회 분포 감사 (데이터 변경 없음)

최신사용자질문은train/test분포가맞는지다. 전체142881train/1024validation을점검했다.
docs/train_eval_distribution.md와runs/data-distribution-audit-v1/audit.json이최신근거다.
정답토큰비율train policy60.58/inverse6.13/GUI28.45/aux4.85,
validation policy38.95/inverse12.63/GUI48.42/aux0으로다르다.
검증은Atari6/BabyAI4/Procgen2및GUI다른task-family를사용하는의도적OOD셋이며대회test가아니다.
ID기준train-val episode/image overlap0. IID분포동일성을증명한것이아니다.
전체정답토큰66.71%는GGA에없는native_step. GUI공식형태press_key39응답/epoch,
hold_keys/sequence등다른GGA도구정답0. native행동ID는별도로194239응답이다.
BabyAI는기호입력/전체정답토큰21.01%, Atari35.47%로BabyAI가대부분이라고말하면안된다.
GUI는고유입력2999중2039개서로다른정답,검증323중122개. 모두잘못된정답이라는뜻은아니다.
추가anchor552에만충돌제외필터가있고본학습원자료88107에는없다.
검증1024개는모두single-response인데train은1~8response시연이다.
공개GGA의실시간원본viewport/키유지조합과GUI480x630정적click위주자료는다르다.
비공개test분포는알수없다. train/test가맞는다고주장하지말것.
고정OOD검증loss의시간에따른상승은여전히일반화악화경고지만,
IID과적합/부정전이/라벨모호성을분리한진단은아직아니다.
아직학습하지않은동일분포episode의IID검증+현재OOD검증+GGA형실제실행평가가필요하다.
현재본학습의데이터/config/manifest/optimizer는수정하거나중단하지않았다.


## 완료: 추가 혼합 SFT v2 가중치 전달·검증 완료

복구job36acdbf7e9는done/exit0, delivery_state=delivered.
수신 /home/kasm-user/naru-results/36acdbf7e9에서검증하여runs/graph-node-sft-v2로가져왔다.
data/state/graph_more_sft.json status=complete/checkpoint_recovered=true/evaluation_completed=true.
아래복구재실행/running기록은과거기록이다. 현재추가작업은끝났으며중복재학습하지말것.

추가2epoch/276updates/2208예제노출을완료했다.75분훈련상한으로중단되지않았다.
graph552+충돌제외GUIanchor552=1104혼합,NF4 QLoRA LR5e-6,batch1/accum8.
학습소요4453.81초(약74분14초), GPU peak5.887GiB.
최신adapter runs/graph-node-sft-v2/sft/v0-20261210-154648/checkpoint-276
adapterSHA는data/state/graph_more_sft.json 및summary.json에보존했다.
worker finite검증통과+수신파일SHA일치확인.
checkpoint138도보존했다.회귀loss는138에서0.20454234,276에서0.20474541.
실제게임평가는최신276을사용했다.138의게임성능을평가했다고주장하지말것.
train_loss0.14139917,최종validation1024개loss0.20474541/tokenacc0.92723493.

실제브라우저32평가+6라우터학습=38episode완료.
이번같은worker/조건의직접행동비교(각2시드):
OffLine46,46유지;Asteroid시작실패유지;Blarglike시작2/2이지만0점유지;
CaveBots41초,41초생존유지.
기존라우터를고정한2048 before12,16 -> after12,8.
SFT후initial/prior/adapted라우터모두12,8점.
라우터12->18updates/가중치변경확인하였으나
SFT후평가에서모두planned만선택해상황별라우팅학습효과는입증되지않았다.
이번추가학습에서실제게임점수향상을주장하지말것.
핵심결과 runs/graph-node-sft-v2/summary.json,
원시평가 evaluation/report.json 및assessment.json/diagnostics.json,
새라우터 evaluation/router-adapted.json과router-config.json.

이전929621e782는script전달모드로가중치미전달이다.36결과와혼동하지말것.
복구는명시적인naru submit --to-session 7e5eb360을사용했다.
향후7일뒤fetch가능이라고가정하지말고현재naru-job guide의세션전달정책을따른다.
기존72h본학습은계속실행중이며관련코드/manifest불변확인.
로컬D:부재로결과는SSH서버에있다.새수집/기존자료삭제/commit/push는없다.


## 복구 재실행: 추가 SFT 결과 전달 누락 수정

현재 작업은36acdbf7e9. native naru submit --to-session 7e5eb360로재제출했다.
실제job JSON에서delivery.mode=session/session_id=7e5eb360을확인했다.
workdir도기존bundle경로와동일함을확인했다.
아래929621e782의running/자동fetch설명은과거기록이며현재상태가아니다.

929621e782는done/exit0(총약113분)이지만delivery.mode=script였고실제송신코드가없었다.
현재naru-job guide는종료후학교에결과를보관하지않으며fetch로받을수없다고명시한다.
기존호스트SKILL.md의7일fetch지침은현재서비스동작과다르다.
마지막로그약3KB만남아2048최종adapted두시드12/8점은읽을수있지만,
최종학습량/loss/전체평가/가중치는회수되지않았다.
추가학습체크포인트확보완료또는2epoch완료를주장하지말것.
원래checkpoint-69와기존72h본학습은보존/정상진행이다.

현재data/state/graph_more_sft.json은36acdbf7e9를가리킨다.
수신예정 /home/kasm-user/naru-results/36acdbf7e9.
신규회수감독기 .tools/graph_more_session_collect.py PID180326는fetch를쓰지않는다.
세션직접수신을기다리고state/adapterSHA/평가episode수를검사해
runs/graph-node-sft-v2로가져온다. delivery실패면완료로표시하지않는다.
로그 .tools/graph-more-session-collector.log.
이전상태/남은로그는 .tools/graph-more-log-recovery에보존했다.
재학습은동일checkpoint-69/1104혼합자료/2epoch목표/75분훈련상한/후속38회평가.
나루전달정책을확인할때는현재서버의naru-job guide를우선해서읽는다.
향후작업은naru가설치돼있으므로naru submit --to-session 7e5eb360를사용한다.
입력스냅샷은기존bundle .tools/graph-more-job-v2이며원본/본학습코드는수정하지않았다.


## 진행 중: 추가 혼합 SFT v2 (사용자: 더 학습해봐)

설정/자료구성과상태읽기는 docs/graph_more_sft.md.
새job에서실제추가SFT5/276step(40예제노출), peak5.828GiB까지정상확인했다.
최신확인로그4step loss0.09324/grad_norm1.412이며실시간MORE_PROGRESS가출력된다.
sft_started=true, main_files_unchanged=true. 학습완료또는2epoch완료는아직아니다.
훈련후평가와결과회수는독립프로세스로계속된다.


첫job fdf9f17b21은stdout을내부파일로만보내외부진행확인이안되어취소했다.
진단결과 .tools/graph-more-first-diagnostic에보존했다.
그job에서batch2는1step후OOM, 자동fallback batch1/accum8은5step까지finite/peak5.83GiB였다.
그중간가중치를본학습에재사용하지않고원래69adapter에서새job을시작한다.
새job929621e782는Swift로그/정확한MORE_PROGRESS를실시간출력한다.
배치probe의정확한2step완료검사도추가했다.


작업 929621e782가 server-13 RTX3070 8GB에서 실행 중이다.
기존69step adapter(SHA bb7b396d7769366ef15bf71ae711f07addea95277fb8184986075971ba09e196)
에서 NF4 QLoRA LR5e-6로 추가2epoch를 목표로 한다.
이전 BF16본학습은유지한다. 학습량반복은새고유데모가아니다.
데이터 data/graph_curriculum/v2/mixed: graph552+GUIanchor552=1104.
동일화면/목표의서로다른정답2039개입력그룹을제외하고GUI고유화면552개/24family를선택했다.
GUI는providerrollout으로성공을새로독립검증하지않았다.
기존heldout1319개이미지와SHA교차검사통과. 공개게임실패는학습에사용하지않았다.
메인GPU1메모리여유6.7GB여서기존GPU작업을멈추지않고별도나루mediumGPU로분리했다.
준비된Torch/CUDA는재설치/복사하지않고기존qwen-env라이브러리를vendor로전달했다.
bundle .tools/graph-more-job-v2 (1,890,824,382bytes), 실행 python bootstrap.py, job제한120분.
batch2의실제2step probe후통과하면batch2/accum4, OOM이면batch1/accum8.
원래69adapter에서실학습을시작하며probe adapter를사용하지않는다.
추가2epoch 목표276updates, train wall cap75분으로시간예산시저장/종료할수있다.
실제epoch/step를읽고2epoch완료로추정하지말것.
검증1024개와같은게임/라우터평가38회가자동으로이어진다.
라우터초기값은기존12update adapter, 추가6회후평가(예상총18).
최종평가가같은planned경로면점수차이를라우팅학습효과로주장하지말것.

상태 data/state/graph_more_sft.json, 나루 naru-job status 929621e782 --json / logs --tail 50.
결과회수감독기 .tools/graph_more_collect_v2.py PID159689가실행중이다.
완료후 .tools/graph-more-results-v2로fetch하고 runs/graph-node-sft-v2에저장한다.
최종 state의 sft_completed/evaluation_completed/main_files_unchanged와실제progress를검사할것.
초기실행로그 .tools/graph-more-submit.log, 회수로그 .tools/graph-more-fetch.log,
감독기로그 .tools/graph-more-collector.log.
기존72h데이터/코드/manifest/optimizer/deadline는수정하지않는다.
관련35unit tests통과. 로컬D:부재로이번작업도서버에있으며C:mirror/commit/push/새수집은없다.


## 완료: 교정·노드 SFT와 실제 게임/라우터 재평가

최신 요청을 완료했다. checkpoint-2500 고정본에서552행(고유관측72개,
실제 실패교정22행 포함)을 LoRA LR1e-5/1epoch/69updates로 별도 학습했다.
train_loss0.38817017, 회귀검증1024개 eval_loss0.20553413 / token_acc0.92889108.
framework가 마지막 검증을 같은1024개로2회 실행했다. 서로 다른2048개 검증이 아니다.
최종 adapter:
runs/graph-node-sft-v1/sft/v0-20261210-094038/checkpoint-69
SHA256 bb7b396d7769366ef15bf71ae711f07addea95277fb8184986075971ba09e196
496개 tensor / 32,464,896개 원소 전부 finite, parent와 SHA가 다르다.
상태 data/state/graph_node_sft.json status=complete, sft_completed/reevaluation_completed=true.
기존72h 본학습은 계속 실행 중이며 main_files_unchanged=true.

평가32episode+라우터학습6episode=실제 브라우저38episode 모두 완료.
같은 A6000 GPU1/NF4/45초 조건이며 본학습과GPU를 공유하므로 지연 벤치마크는 진단용이다.
단일 행동 공개평가(각2시드): OffLine46/46 유지, Asteroid Capitalist 시작실패 유지,
Blarglike 시작실패 -> 시작2/2(점수0), CaveBots41초/41초 유지.
공개 그래프(각1시드, prior router): OffLine46 유지, Asteroid 시작실패 유지,
Blarglike 시작성공 유지(raw1->0, normalized는양쪽0), CaveBots39초 유지.
Asteroid 실제 메뉴와원래1600x1000좌표계를확인했다. (640,545)를 반복 클릭해PLAY버튼을놓친다.
공개 실패는학습에사용하지않았다.

2048 검증2시드20261600/20261601:
- SFT전+prior router:0,0
- SFT후+prior router:8,0
- SFT후+initial router:8,16
- SFT후+adapted router:16,12
기존 router6updates에서6회추가학습해12updates, 가중치변경확인.
그러나 모든 검증 조건에서18/18 결정이planned였고2calls/action이다.
점수 차이를 상황별 라우팅 학습의 인과 효과로 주장하지 말 것.
실시간 시간/지연이 다르며 한시드 초기이미지hash도before/after에서다르다.
두시드·한외부게임의작은진단으로 일반화/통계적유의성을주장하지않는다.
라우터학습중perceive가128tokens에서JSON미완성1회 -> skip fallback.
33개거절은마지막행동의 'episode is stopped'이며CUDA/runtime오류가아니다.

실제 최종 결과:
- runs/graph-node-sft-v1/summary.json
- runs/graph-node-sft-v1/evaluation-v2/report.json, assessment.json, diagnostics.json
- evaluation-v2/router-initial.json / router-prior.json / router-adapted.json / router-config.json
- evaluation-v2/adapter-proof.json / environment.json
- runs/graph-node-sft-v1/state.json 및 data/state/graph_node_sft.json
- 실제 로그 runs/graph-node-sft-v1/reevaluation-v2.log
초기 evaluation은bitsandbytes부재로게임0회초기화실패한진단이다. 최종결과와혼동하지말것.
평가전용 .tools/graph-node-eval-env에offline wheelhouse를--no-deps설치했고
준비된Torch/CUDA 및 기존qwen-env/본학습runtime은변경하지않았다.
복구감독기 .tools/graph_node_reeval_resume.py(PID144530)는완료종료했다.
향후 training.graph_sft_followup는SFT전평가runtime검사를수행한다.
관련35unit tests 및Ruff통과. 자세한결과 docs/graph_node_sft_results.md.
로컬D:가부재여서이번작업은SSH서버에만있다. C:mirror작업/새수집/commit/push는없었다.

## 완료: 실제 게임 평가·실패 교정·노드 데이터·라우터 학습

최신 요청의 별도 파이프라인은 완료했다. naru 작업 1181bbf4d1은 server-13 RTX3070에서 exit0.
checkpoint-2500을 고정하여 Qwen3.5-4B NF4로 평가했다. adapter SHA256:
97330f53fd3d1fafcd1bbaffbcbf61ad969578a07bf0170b81bd72d6992f995f
공개 4게임×2시드×원본/현재×45초의 16episode를 완료했다.
OffLine은 양쪽 46점, Asteroid Capitalist는 양쪽 시작 실패,
Blarglike는 원본만 시작, CaveBots는 현재 모델만 시작하여 41초 생존했다.
공식 Kaggle 점수가 아니며 전체적인 향상은 입증되지 않았다.

외부 train 게임 external_2048_v2에서 실측 episode-return 라우터 업데이트 6회를 완료했다.
미사용 2시드에서 학습 전/후 모두 0점이다. 학생이 방향키 대신 보드를 클릭하는 문제가 남는다.
라우팅만으로 actor의 행동 능력을 복구했다고 주장하지 말 것.
라우터는 제한된 4개 DAG 후보를 선택하며 임의 그래프 생성/비동기 실행 학습은 아니다.

브라우저 검증 교사 전이72개 -> SFT552행:
perceive72 / plan72 / review96 / action312.
실제 학생 실패 뒤 검증된 actor 교정22행은 corrections.train.jsonl로 별도 추출했다.
synthetic negative plan 파생48행은 실제 실행한 실패가 아니며 provenance에 구분했다.
한 게임의 약한 휴리스틱 교사 pilot이므로 최적 전략/일반화를 입증하지 않는다.
공개 평가 게임 실패는 학습 정답으로 반입하지 않았다.

최종 반입 완료:
- runs/graph-curriculum-v1/evaluation/assessment.json 및 report.json
- runs/graph-curriculum-v1/evaluation/router.json, router-config.json (explore=false)
- runs/graph-curriculum-v1/model/adapter, model/proof.json
- data/graph_curriculum/v1/prepared/manifest.json, train.jsonl, 역할별 JSONL
- data/graph_curriculum/v1/prepared/corrections.train.jsonl 및 provenance
- runs/graph-curriculum-v1/node-sft-plan.json (prepared_not_started)
- data/state/graph_curriculum.json (complete, router_updates=6, node_sft_started=false)
- 회수 원본 .tools/graph-final-results, 실행 bundle .tools/graph-final-job-v1

노드 Qwen SFT는 준비만 했으며 시작하지 않았다. 기존 72h 본학습은 계속 실행 중이다.
.tools/graph-main-training-unchanged-proof.json에서 본학습 코드/manifest 불변을 확인했다.
본학습 중 budget-v2/설정/관련 코드를 변경하거나 중복 실행하지 말 것.
타인 PID1199586도 종료하지 않았다. 새 수집/download, Git commit/push는 하지 않았다.

관련 unit tests33개와 Ruff 통과, 실제 teacher 이동/점수8회 검증 및 mock-backend
실제 browser 통합 통과. 최종 실제 모델 실행은 CUDA/runtime 오류 없이 완료했다.
JSON 객체 종료 조건/196608픽셀/FLA chunk+recurrent 적용, peak reserved4.072GiB.
FLA recurrent 수치 검증 proof는 .tools/graph-fla-decode-proof.json.
초기 중단 진단 jobs 및 mock 산출물은 .tools에 보존하며 최종 성능/학습 자료와 구분한다.
자세한 절차·제약·결과는 docs/graph_curriculum.md.
로컬 canonical D:는 부재여서 C: mirror에 작업하지 않았다. 이번 산출물은 SSH 서버에만 있다.

## 2026-12-10: 추가 최적화와 3일 예산 본 학습 실행

사용자가 추가 최적화/정확한 자료 구성을 요청했고 첫 학습 예산을 약3일로 명시했다.
현재 primary=data/state/qwen_training.json, 상세=data/state/qwen_balanced_72h.json,
pipeline=balanced_72h, supervisor PID94407. 출력 runs/qwen35-balanced-72h-v1/sft.
이 항목이 아래 paused/full-corpus 기록보다 우선한다. 기존 full-corpus 100 checkpoint는 새 stage의 initial adapter로만 읽고
optimizer는 새로 시작했다. 기존 체크포인트/원본/외부 GPU0 PID1199586을 삭제하거나 종료하지 않았다.

상태/phase=running/sft, training_active=True. 최종 dataset142881대화;
정답토큰 비중 정책60.6%, GUI28.4%, 역동역학6.1%, aux4.8%.
원본5,284파일을분류한full-v1은유지하고3일용표본을원본학습후보4756개모두에서검토했다.
4755개에서표본이있었고동일대화중복을제거했다. GUIunique29369개(고유화면2789개)를3회replay로명시한다.
모든raw2.56억후보를학습완료한것이아니다.

데이터계보: full-v1 -> budget-v1(원본별행동/코드표본·8step묶음) -> budget-v2(미래불변prefix/무손실celllegend/토큰균형).
학습형식은가변batch: 최대4예제/GPU,padded token budget4096,accum4,GPU2. 긴입력은batch1/2.
고정유효batch32라고표시하지말고실제 budget-progress.json의examples_seen/supervised_responses를사용한다.
HF max_steps=1000000은상한이다. 실제종료는고정deadline 2026-12-13T02:07:00.070076+09:00이며,
남은시간은remaining_wall_hours를읽는다. Trainer의거대한remaining_time/step분모를ETA로사용하지말것.

신규코드 training/budget_data.py, trajectory_data.py, compact_inputs.py, source_cache.py,
token_batches.py, balance_tokens.py, prepare_budget.py, budget_sft.py, budget_plugin.py.
원본읽기는크기·mtime·SHA가동일한감사증명만재사용하고불일치시전체SHA검사.
reader_upgrade.json은읽기구현만바꾼이전생산자지문을보존한증명이며완료된source shard를재사용했다.
전체pixel을Arrow에중복저장하지않고messages/images경로/lengths만cache한다.
학습중budget-v2/설정/코드/원본을수정하지말것. 새데이터는새버전으로만든다.

실제6→9→12 epoch중간재개와누적counter검증통과(.tools/budget-ddp-proof.json).
전체자료최장입력포함16-step GPUtrain/eval/save통과, finiteadapter검증.
55 unit tests와ruff통과. paired compact proof는동일8행동에서5616→1381입력토큰/248정답토큰보존.
본학습은smoke adapter가아닌기존checkpoint100에서시작한다.
본학습첫체크포인트는10step, 이후500step별. 검증1024개(정책384/역동역학128/GUI512), 베스트/최신총3개보존.
Supervisor가qwen_training.lock을잡고있으므로중복launch하지말것.
새수집/이전collector watcher/자동490GB download는시작하지않았다.

내용/집계는docs/data_composition.md, 설정config/training_balanced_72h.json.
로컬canonical D:는현재없어다른C:checkout에복사하지않았고이번변경은기존승인된SSH서버에서실행했다.
Git commit/push는이번요청범위에포함되지않아실행하지않았다.


## 학습 병목 진단 완료 / 본 학습은 최적화 검토를 위해 중지

현재 primary status=paused_for_optimization, training_active=false. 이전의 '본 학습 running' 항목보다 이 항목이 우선한다.
사용자가 '수년은 너무 오래 걸린다. 병목과 속도 개선 방법부터 확인'을 요청해 본 학습 supervisor74673/launcher74840을 종료하고
완전한 checkpoint-100을 보존했다. 진단 결과는 docs/training_performance.md와 .tools/training-performance-proof.json.
계측 없는 동일 prefix 128예제 비교 87.93s -> 59.62s (1.47배).
자료/원본/기존 adapter/optimizer checkpoint는 삭제하지 않았고, 원래 GPU0 PID1199586도 종료하지 않았다.
새 sparse-logits 기능은 GPU 진단에서만 opt-in이다. 아직 전량 긴 입력 save/resume 검증이나 본 학습 재시작은 하지 않았다.
primary의 resume_checkpoint를 사용하되 unsaved suffix replay를 허용하고 supervisor를 새로 구성해야 한다.
기존 .tools/qwen_full_supervisor.py는 출력 경로 존재 시 실패하며 중복 재실행하지 말 것.
새 수집/download는 시작하지 않았다. 정확한 source code SHA 및 finite loss/probe exit는 proof에 있다.


## 2026-12-09: 전체 수집 코퍼스 스트리밍 본 학습 시작

사용자가 "데이터를 모두 다 학습에 쓸 수 있게 변환해서 학습해"라고 명시했다. 이전 prepared_not_converted/8배 설정 대신 샘플 상한 없는 전량 소스 기반 경로를 구현하고 실제 본 학습을 시작했다. 현재 primary는 data/state/qwen_training.json, 상세는 data/state/qwen_full_training.json이며 pipeline=full_corpus_streaming이다. 예전 01/02/03단계 완료 실행과 혼동하지 말 것.

감독기 .tools/qwen_full_supervisor.py PID74673, 본 학습 launcher PID74840. 출력 runs/qwen35-full-corpus-v1/full-sft/v0-20261209-232122, 전체로그 data/state/qwen_full_training.log, metrics는 full-sft/*/logging.jsonl. 기존 data/state/qwen_training.lock 배타 lock을 계속 잡고 있으므로 중복 --run을 시작하지 말 것. 사용자는 기존 할당 세션 GPU0/1의 두 A6000 사용을 이미 승인했고 그대로 사용한다. GPU0 기존 프로세스는 종료하지 않았다.

2026-12-09 23:23 KST 확인: 실제 본 학습16step까지 진행, 최신 정규 로그10step loss0.69480758/grad_norm0.94871902/평균6.915799초/update. checkpoint-10 저장을 확인했다. 이는 본 학습 값이며 smoke 결과와 섞지 않는다. 총배치16, microbatch1×GPU2×누적8, LR2e-5/warmup100/constant_with_warmup, LoRA16/alpha32, vision/aligner 동결이다. 이전 최종 checkpoint-1836에서 이어 시작했다. 테스트 smoke adapter를 재사용하지 않았다.

data/qwen_sft/full-v1/manifest.json과 source_disposition.jsonl은 수집5284파일 전체를 분류했다. 학습 후보 파일4756개(레코드별 파생 검증 포함), 파일 단위검증73개, 나머지455개는 원래 평가/메타데이터/기존GUI정제본사용/정답없음 등 사유가 있다. train raw 행동 후보 상한255829347은 최종 SFT행 수가 아니며 보조텍스트 분할도 별도로 발생한다. 이전 게임당1024/파일2/시점16 cap은 없다. JAT 전체 episode steps/Procgen 전체프레임/SmallWorlds valid 전이/CoinRun chunk의 안전한 전체 쌍을 읽는다. 게임256종에 새 플레이 시연을 모두 만든 것은 아니다. ZIP255개는 코드 이어쓰기 보조학습이며 원래 게임 소스를 실행하지 않는다. 실제행동/무작위 역동역학/분류·QA·코드보조학습을 프롬프트로 구분한다. 원래 GameplayCaptions validation/test/probe와 기존12검증게임을 학습에 넣지 않는다.

상태 ready_for_streaming_conversion은 전체 파일 등록/기존 감사증명 확인 후 지연 변환 가능이라는 뜻이다. 모든 프레임을 오프라인 변환 완료한 것이 아니다. 원본을 소비할 때 프로세스별 SHA256 재확인과 audited overlay를 적용하고 PNG를 메모리로 넘겨 디스크 복제를 피한다. 기존 native/GUI 검증 fingerprint와 겹치는 학습 관측을 거절하지만 아직 읽지 않은 heldout의 모든 프레임까지 전역중복제거했다고 주장하지 않는다. 긴 텍스트와 literal media marker는 손실 없는 transcript/source_fragment 보조목표로 변환한다.

진행 로그 data/qwen_sft/full-v1/progress/PID.jsonl의 run_id로 본 학습/프로브/smoke를 구분한다. 읽기/전처리한 수와 optimizer에 반영된 수는 다르다. max_steps=2147483647은 IterableDataset 스케줄러 sentinel일 뿐이며 실제 목표 업데이트 수/ETA가 아니다. gga_full_pass가 유한 코퍼스1회 종료 시 저장하고 멈춘다. 초기 raw 후보 상한과 처리속도를 단순 대입하면 년 단위가 될 수 있는 장기 작업이며, 거대한 기본 remaining_time을 사용자에게 실제 ETA로 보고하지 말 것. 실제 유효 행 수/입력길이는 계속 달라져 확정 완료시각은 미정이다.

training/full_corpus.py, full_corpus_plugin.py, full_sft.py, qwen_compat.py를 추가했다. 텍스트+이미지 혼합에서 ms-swift가 빠뜨리는 mm_token_type_ids를 이 학습 프로세스에서 텍스트0/이미지1/영상2로 보충한다. 설치 패키지 수정이나 원래 시각부 가중치 변경은 없다. 새 좌표 MSE head를 구현한 것이 아니다.

최종 source 버전 GPU smoke .tools/full-sft-smoke-final은12업데이트/검증/adapter+optimizer저장,유한값,부모대비실제갱신 통과했다. .tools/full-corpus-smoke-result.json의 SHA256으로 코드/manifest와 연결된다. smoke 12step train_loss0.8722는 실제 본 학습 loss와 다르다. 회귀검사 full10/native17/GUI11/런처5=43개 통과 및 Ruff 통과. 첫10step,이후100step마다 저장/최근3개,1000step마다heldout probe1024건 평가한다.

재개는 docs/full_corpus_training.md의 training.full_sft --resume 완전 checkpoint 경로를 따른다. 같은 결정적 스트림 prefix 재생/건너뛰기가 필요해 큰 실행은 준비가 길 수 있다. 기존 원본/수집 상태/이전 체크포인트를 지우지 않았으며 새 다운로드는 하지 않았다. Windows D:는 계속 부재라 로컬 C:에 임의 동기화하지 않았다. 이번 새 코드의 Git commit/push는 아직 하지 않았다.

## 2026-12-09: 수집 자료의 지도학습 확대 가능량 확인

사용자가 기존 수집 게임을 더 학습에 쓸 수 있는지 물어 기존 catalog/native-v2/설정을 조사했다. 현재 native policy train86276, inverse train9197, GUI train29369이며 native 변환은 게임당1024/파일2/에피소드16시점의 초기 예산이었다. native train 도메인은 Atari51/BabyAI35/Procgen14, 검증은6/4/2로 총12게임이다. audit raw action_steps 합계는 JAT148203506/Procgen70928574/SmallWorlds2623646/CoinRun55185433이며 중복·검증split·자료품질을 제거한 SFT행 수로 해석하지 않는다.

환경 코드 source 항목256개가 있지만 data/games에 등록된 외부 환경은0개다(기존 공개 sample4종과 구분). 이 코드 자료는 실행 어댑터·점수 판독기·교사/사람/스크립트 성공 시연을 만들어야 행동 SFT로 쓸 수 있다. random CoinRun은 전문가 행동 모방으로 승격하지 않는다. native_step 원래 ID와 GGA 키보드/마우스 행동을 혼동하지 않는다.

config/qwen35_native_data_expanded.json을 준비했다. 게임당8192(8배)/파일8/에피소드64시점/SmallWorlds32768, CoinRun inverse8192 유지. seed와heldout fraction을 유지하고 실제12검증게임목록이 native-v2와 동일함을 assertion으로 확인했다. Atari/BabyAI/Procgen train후보 cap 합계819200이며 실제정제행 수는 미정이다. 계획은 .tools/data_expansion_plan.json. 상태는 prepared_not_converted: 변환도 새학습도 아직 시작하지 않았다. 기존데이터/체크포인트/수집상태는 그대로다. 사용자가 실행을 지시하면 기존 converter의 convert --data data/qwen_sft/native-expanded-v1 --config config/qwen35_native_data_expanded.json을 사용한다. 새수집을 시작하지 말 것.

## 2026-12-09: 추론 캐시 원인 규명 및 약10배 개선

사용자의 병목 조사 요청으로 .tools/profile_qwen_inference.py를 실행했다. ms-swift4.6.2의 sp_linear_forward 비-SP 분기가 Transformers5.24.0의 kwargs[cache]를 버리고 cache_params만 넘기는 원인을 확인했다. DeltaNet24층 native forward를 해당 추론 인스턴스에 복원하자 캐시가 정상 작동했다. 설치 패키지/전역 클래스/학습 경로/LoRA 가중치는 변경하지 않았다. 이전 use_cache=False는 임시 회피였으며, 새 추론은 submission/qwen_runtime.py의 enable_qwen35_cached_inference(engine.model)를 eval() 이후 호출하고 generation_config.use_cache=True로 설정한다. 원격 HTTP 서버에는 클라이언트만 바꿔 자동 적용되지 않는다.

동일 Off Line 초기 화면/전체 프롬프트3428토큰/출력17토큰:14.567초 ->1.473초(반복1.508초), 같은 Space JSON. 전처리14ms/비전 인코더25ms이며 매 출력 토큰의 전체 언어 입력 재계산이 주요 병목이었다. 복원 후 prefill약0.85초와 decode가 남는다. .tools/inference-profile-v1/report.json에 중첩 CUDA event/CPU wall time을 저장했다.

공개게임30초×2 재검사 .tools/play-eval-cached-v1은 complete. Off Line15응답/평균1.924초/46점, Asteroid12응답/평균2.318초/미시작. 형식27/27 유효,25/27 적용(2개는 종료 후 도착), 패치24층. 이전60초 검사와 점수 향상 비교는 하지 않는다. .tools/test_qwen_cache_compat.py 회귀5건 통과. GPU 검사는 종료했고 GPU0 기존 프로세스는 유지했다.

좌표 MSE는 아직 구현/학습하지 않았다. docs/qwen_sft.md에 출력 전 관측표현+좌표head,정규화,행동별mask,복수타깃/문자열파싱미분문제와 후속지도학습 설계를 기록했다. GUI press_key는13건뿐이다. 동일 이미지+사용자문맥2999그룹 중2039그룹/28409행에 서로 다른 행동 JSON이 있지만 이것만으로 데이터 오류라 판단하지 않는다. source 정합성/다중 유효타깃을 구분해야 한다. 새 학습이나 좌표 head가 완료됐다고 주장하지 말 것.

## 2026-12-09: 학습 완료 및 실제 공개 게임 평가

전체 2-GPU 커리큘럼은 22:08 정상 종료(exit0). 최종 LoRA는 runs/qwen35-curriculum-2gpu-v1/03-gga-gui/v0-20261209-173519/checkpoint-1836. 단계별 검증 loss는 inverse0.05640431/native0.07136806/GUI0.41728413이다. 학습을 새로 시작하지 말 것.

사용자가 실제 플레이 확인을 요청해 기존 할당 세션 GPU0/1에서 갱신 없이 평가했다. 결과는 .tools/play-eval-assessment.json, 실제 60초×공개4게임 모델 기록은 .tools/play-eval-v2, 원본모델 비교는 .tools/play-eval-base-v1, 학습 형식 compact prompt/추론 중 정지 6행동×3게임 추가 검사는 .tools/play-eval-compact-v1. .tools/play-eval-v1은 캐시 반복출력으로 무효이며 성능 지표에서 제외한다. score reader는 training.readers의 독립 로컬 판독기이며 공식 Kaggle 점수가 아니다. 실제 gga.game.Game의 20Hz/4프레임 행동 시점과 추론 지연을 사용했다. graph router가 아닌 기존 LLMAgent direct 경로이며 1seed/게임당60초의 소규모 검사다.

현재 추론 환경은 use_cache=True에서 원본/LoRA 모두 반복 토큰/공백을 생성했다. 동일 학습 예시에서 use_cache=False로 유효 행동 JSON 생성 회복을 확인했으며 실제 평가에서는 캐시를 껐다. TransformersEngine 응답의 빈 <think>...</think> 접두부만 분리한다. model/tool/coordinate 교정이나 스크립트 시작 보조를 모델 평가에 넣지 않았다. Playwright1.60.0와 Chromium headless shell은 .tools/qwen-env / .tools/playwright에 추가했다. 학습 환경 Torch/CUDA를 재설치하지 않았다.

실시간 결과: Off Line46(방향키 없이 Space 반복; 원본과15초마다Space만 누르는 대조군도46), Blarglike미시작(키 대신 클릭 반복), Asteroid Capitalist미시작(PLAY보다 위756,565 반복), Cavebots35초생존(750,350 반복; 승리/건설전략 미확인). 행동 형식은13/13 유효했으나 추론 평균15.69~24.69초로 느리다. compact/pause에서는 Asteroid 시작 가능하지만6행동 구간 득점0, Blarglike는 여전히 미시작. 시작/버튼조작은 가능하나 일반적인 목표 달성과 사전학습 대비 점수 향상은 입증되지 않았다. 각 평가 폴더의 steps.jsonl, JPG, realtime video/*.webm을 재검토할 수 있다. 중단한 긴 프롬프트 fixed-step 후속 검사 한 건은 제외했다.

Windows 기본 System32/OpenSSH/ssh.exe가 -V도 출력 없이255로 종료하므로, Git의 C:/Program Files/Git/usr/bin/ssh.exe를 사용한다. -F C:/Users/HOME/.ssh/dshs.d/dshs-7e5eb360과 ProxyCommand=C:/Users/HOME/.dshs/cloudflared.exe access ssh --hostname https://naru-relay-desk.pages.dev/s18/로 연결이 된다. Windows D: 부재는 그대로이며 로컬 C: checkout이나 수집 상태를 변경하지 않았다. GPU0의 기존 프로세스는 유지했다.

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
