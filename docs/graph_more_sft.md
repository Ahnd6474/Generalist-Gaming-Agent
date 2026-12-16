# 추가 혼합 SFT v2 실행

## 최종 완료 결과

복구job36acdbf7e9의체크포인트전달및SHA검증까지완료했다.
추가2epoch/276updates/2208예제노출, train_loss0.14139917,
검증1024개loss0.20474541/tokenacc0.92723493, peak5.887GiB.
최신checkpoint-276은runs/graph-node-sft-v2/sft/v0-20261210-154648에있다.
실제38episode의공개게임점수는그대로였고,2048고정기존라우터점수는12/16->12/8이었다.
SFT후initial/prior/adapted모두12/8점/동일planned경로라적응라우팅개선을입증하지못했다.
새라우터는12->18updates.최종요약은runs/graph-node-sft-v2/summary.json.
아래진행중/미전달설명은이전시점의기록이다.



현재 복구 작업: **36acdbf7e9**. 기존929621e782는계산이끝났지만파일미전달로체크포인트를확보하지못했다.
이전fetch설명은현재서비스에맞지않는다. 새작업은naru submit --to-session 7e5eb360를명시했고실제session전달설정을확인했다.
수신경로 ~/naru-results/36acdbf7e9를검증한후runs/graph-node-sft-v2로가져온다.
감독기 .tools/graph_more_session_collect.py와data/state/graph_more_sft.json을읽는다.
최종학습량/loss/전체평가는새작업의수신파일로확인할때까지미확정이다.


현재 나루 작업은929621e782(server-13 RTX3070 8GB)이다.
이전 교정 checkpoint-69에서 NF4 QLoRA로 추가학습한다.
기존72h 본학습 source/data/optimizer/deadline는 유지한다.

입력 data/graph_curriculum/v2/mixed:
- 기존 graph552행(고유관측72개, 실패교정22행포함)
- GUI anchor552행(고유화면552개/24task family)
- 총1104행, 신규시연수집이아닌기존자료혼합/재학습

GUI의동일화면/동일목표에서정답이충돌하는2039개입력그룹은제외했다.
기존회귀검증의1319개이미지와SHA중복을검사했다.
provider rollout이므로성공또는최적행동을독립검증한것은아니다.
공개게임평가실패는학습정답으로사용하지않았다.

추가2epoch(276updates, 총2208예제노출)를목표로한다.
훈련시간75분상한에서현재step을저장하고평가로전환할수있다.
완료량은실제progress의step/epoch/examples_seen으로읽으며2epoch완료로추정하지않는다.
LoRA16/alpha32, LR5e-6, max_pixels196608, max_length8192.
batch2 stress probe가OOM이면batch1/accum8로실행한다.
기존BF16학습과달리base는NF4이며기존LoRA를이어학습한다.
준비된Torch/CUDA는재설치하지않았다. 기존Python의동일패키지를vendor로전달하고
bitsandbytes만worker별도venv에--no-deps로설치했다.

첫job fdf9f17b21은로그가내부파일에만저장되어진단/취소했다.
그job에서batch2는1step후OOM, batch1/accum8은5step/peak5.83GiB로동작했다.
이중간가중치는사용하지않고새job은원래checkpoint-69에서시작한다.
새job은MORE_PROGRESS/Swift로그를실시간으로출력한다.

학습뒤동일평가실행기가자동으로실행된다:
- 공개4게임×2시드 직접행동의before/after비교
- 공개4게임×1시드 기존frozen router그래프비교
- 외부2048 2평가시드에서prior/initial/adapted router비교
- 별도6학습시드에서라우터12->18updates를목표로추가학습
- 평가32회+라우터학습6회=실제브라우저38episode
검증1024개, 실제adapter finite/변경SHA검사후평가한다.
평가중선택경로가동일하면점수차이를적응적라우팅개선으로표시하지않는다.

상태 data/state/graph_more_sft.json.
작업조회: naru-job status 929621e782 --json
실시간로그: naru-job logs 929621e782 --tail 50
회수감독기 .tools/graph_more_collect_v2.py는완료후결과를
.tools/graph-more-results-v2-live에받고runs/graph-node-sft-v2로보존한다.
sft_completed/evaluation_completed/main_files_unchanged와실제epoch를확인할것.
나루시간제한은120분이며훈련75분상한은평가시간을남기기위한것이다.
오류또는시간초과는state에남기고완료로표시하지않는다.


실제기동확인: 새job에서SFT5updates/40examples, GPU peak5.828GiB.
batch2는메모리부족stress test후batch1/accum8로학습중이다.
4step loss0.09324/grad_norm1.412를확인했다. 아직최종성능결과가아니다.
기존72h로그도4330step까지갱신되는것을확인했으며관련파일SHA불변이다.
