# 도구 선택 GRPO 단기 실험

2026-12-15 사용자 요청: 도구 실행기에 PPO 샘플링 확률·호출별 보상을 연결하고,
정책1176에서 GPU2장으로 짧게 학습한 뒤 실제 게임을 비교한다.
사용자의 '대조 학습'은 여러 후보를 실행해 결과를 비교하는 의미로 확인했다.
runs/tool-grpo-v2의 학습·주 평가32판·추가 진단8판·저장본 검증을 완료했다.
D:가 연결되지 않아 SSH /home/kasm-user/Generalist-Gaming-Agent 에만 반영한다.

## 학습 방식

[DeepSeekMath의 GRPO](https://arxiv.org/abs/2402.03300)처럼 같은 시작 조건에서 후보들을 비교한다.
여기서는 같은 게임·시드·초기 공개 화면에서 전체 플레이 궤적4개를 생성한다.
각 GPU가 서로 다른 모델 샘플링 RNG로2개씩 만들며,4개가 끝날 때까지 정책은 고정한다.
중간 게임 상태의 한 행동만 바꾸는 분기 검색은 구현 범위에 포함하지 않았다.

점수는 실제 게임 reader의 정규화 최고점이며, playing 관측 실패 시 .02를 차감한다.
호출별 토큰·실측 모델지연·호출·잘못된 요청 비용을 합산하고 최대.01로 제한한다.
비용은 서로 다른 native결과 사이의 최소 간격10%로 추가 제한해 native결과의 우열을 뒤집지 않는다.
native결과가 모두 같은 그룹은 비용차이만으로 학습하지 않는다.0점 대기가 더 싸다는 이유로 강화하지 않기 위함이다.
4개 보상의 평균·표준편차로 상대 advantage를 만들고 궤적 내 실제 모델 token에 적용한다.
후보별 총 token 수가 달라도 각 궤적의 목적함수 비중은 같다.
별도 value head/GAE/role EMA는 사용하지 않는다.

목적함수는 token PPO clipping(.2) + 고정 reference71의 full-vocabulary KL penalty(beta.02).
현재 rollout policy 대비 targetKL .02로 이후 step을 조기 중단한다.
이는 업데이트 후 KL을 반드시 .02이하로 되돌리는 hard cap과 구분한다.
reference71과의 누적 KL을 hard rejection 조건으로 쓰지 않는다.
새 Adam LR5e-7, epochs2, minibatch_calls_per_rank16, gradient norm1.
main/sub-agent가 공유하는 언어 LoRA를 학습하고 좌표 LoRA1080/head1080은 고정한다.

## 실제 확률과 보상 기록

training/tool_ppo_policy.py는 기존 Fast 경로와 같은 JSON 종료 조건으로 생성하고
generate의 실제 score에서 temperature.6 적용 후 선택된 token의 log probability를 저장한다.
출력 제한/샘플링 top-k0/top-p1이며 입력 tensor도 함께 보존한다.
PPO 전에 teacher-forced training path와 비교해 mean차이.15/max1 초과 시 그룹 전체를 격리한다.
캐시/전체 forward의 BF16 차이 때문에 검증 후 PPO 분모는 기존 PPO와 동일하게 고정한 teacher-forced old policy를 사용한다.

training/tool_ppo_rollout.py는 기존 추론용 runtime_rollout.py를 수정하지 않은 opt-in 경로다.
이전 물리 입력 구간은 다음 모델 추론을 포함해 다음 입력 실행 직전에 닫는다.
조회·planning yield가 이전 제어 구간에서 얻은 점수를 자신의 효과로 가져가지 않게 기록한다.
다음 정상 관측에서 실제 클릭/패들제어가 실행돼야 deferred owner가 활성화된다.
자동 제어 step에 모델 token/sample을 가짜로 만들지 않는다.
행동 선택 이후 native게임이 끝나 실제 시도하지 못한 응답은 정책 업데이트에서 제외한다.

호출별 입력·생성token·실제 logprob·역할·비용·실행 경계 MC return,
구간별 직전 물리제어 owner를 tool-credit.json에 기록한다.
불법 직접 행동의 fallback은 마지막 원인 호출에, 늦게 소실/비선택이 된 객체 요청은 원래 호출에 벌점을 귀속한다.
한 내부 호출 체인이 함께 행동을 결정하면 결과를 공유한다.
현재 학습은 outcome GRPO다. 도구 하나의 인과적 한계 기여도를 완벽히 추정한 process reward라고 주장하지 않는다.

## 사전 등록과 실행

부모: runs/tool-use-sft-v1/train/final 정책1176.
게임당 후보G4,5그룹: Pong/Breakout/Memory/Target/Asteroid, train seed1371000..1371004.
각 후보60초, 총20개 native 학습 플레이.
before/after는8게임×2시드1375001/1375002, 각16판 총32판.
Pong/Maze120초, 다른 게임60초. 게임은 모델 추론 중에도 멈추지 않는다.
각 평가의 모델 RNG는1373000으로 공통 고정하고 게임 seed는2개로 구분한다.
before/after 모두 같은 확률 수집 backend/도구 실행기/좌표 매핑을 사용한다.
과거1265001/2 실험이나 다른 backend의 점수를 이어붙여 비교하지 않는다.
학습후 모델은 자동으로 기본 정책에 승격하지 않는다.

실행: training/tool_grpo_owner.py → torch.distributed.run nproc_per_node2 → training/tool_grpo_train.py.
실행 설정: config/tool_grpo_v1.json 및 runs/tool-grpo-v2/protocol.json.
단계: 기준16판 → 그룹별4후보 생성·동기 gradient → final저장 → 평가16판.
모든 그룹 후 모델·optimizer·두 rank RNG를 checkpoint로 보존한다.
소스 동결: .tools/tool-grpo-v2/source/manifest.json.
기존827/838/959/1080/1176/1272/ref71 저장 파일은 protocol의 SHA로 보존 검사한다.

## 사전 검사

2GPU native smoke8응답의 실제 샘플링/재계산 확률이 허용 오차 안에 들고 초기 화면도 일치했다.
.tools/tool-grpo-v1/probability-smoke-v2/summary.json.
첫 smoke는 시작 보상 wait_cost0 설정 검증에 실패했고 보존했다. 수정 후 통과했다.
runs/tool-grpo-v1은 기준 평가 중 fallback 벌점 누락을 발견해 학습 전 중단했다.
모델 업데이트가 없음을 확인했고 기존기록을 보존한 채v2에서 새로 시작했다.
117개 회귀검사: 소유권·후보 비교·비용 우열 보존·두 rank/serial일치·parity격리·KL중단·reference패널티·오류복원 포함.

credit.json은 기존 MC 진단을 보존한 파일이다. 실제 GRPO advantage는 groups.jsonl의 relative.advantages이고, 후보 비용은 tool-credit.json에서 한 번씩만 합산한다.

학습후 Breakout 두 판이0점/serve유지로끝나, 본평가완료후1376001..1376004 새시드에서 전후 각4판×30초 서브 진단을 추가했다. 이8판은 사후진단이며 주 macro32판에 섞지 않는다.

## 완료 결과

정책1176에서 분기한 정책1179를 저장했다. 같은모델/실행기/좌표매핑의 before16판과 after16판을 비교했다.
전체8게임 macro는 0.183503→0.199030로 약8.5% 상승했다. 게임별2개 seed의 기술 비교이며 통계적으로 확정된 개선으로 해석하지 않는다.
큰 퇴행과 실패가 남아 기본 정책으로 승격하지 않았다. PPO파일럿·진단 모두 종료했으며 기존838 PPO도 중단 상태다.

| 정규화 macro |1176 before|1179 after|
|---|---:|---:|
|전체8종|0.183503|0.199030|
|수집6종|0.220435|0.227393|
|공식2종|0.072708|0.113941|

| 게임: 두 시드 원점수 |Before1176|After1179|
|---|---:|---:|
|general_pong_v1|[1, 1]|[1, 1]|
|general_breakout_v1|[100, 362]|[0, 0]|
|general_memory_v1|[2, 2]|[5, 4]|
|general_target_v1|[1300, 1495]|[1500, 1136]|
|general_maze_v1|[0, 0]|[0, 0]|
|general_tower_v2|[0, 0]|[None, 0]|
|asteroid_capitalist|[60, 540]|[720, 830]|
|cavebots|[56, 56]|[56, 56]|

Tower의 after None은 유효원점수/playing관측이 없던 한 판이다. 정규화0으로 포함해 시작 실패를 제외하지 않았다.
Memory2·2→5·4쌍과 Asteroid60·540→720·830은 개선했다. Target평균은1397.5→1318로 내려갔고 Maze/Tower는0을 유지했다.
Pong은두시드각1점으로같았다. 주 평가Pong의득실점은다음과같다.
before: [(1375001, 1, 0, False), (1375002, 1, 0, False)]
after: [(1375001, 1, 1, False), (1375002, 1, 1, False)]
네이티브 won=False인경우경기승리로주장하지않는다. Cave56은시작후초기진행이며전략승리증거가아니다.

### 후보 대조와 실제 업데이트

| 그룹 |후보 원점수4개|처리|
|---|---|---|
|general_pong_v1|[0, 0, 0, 0]|equal task outcomes; cost-only preference skipped|
|general_breakout_v1|[60, 30, 10, 102]|probability mismatch; entire parallel batch quarantined|
|general_memory_v1|[2, 3, 1, 3]|Adam 6step|
|general_target_v1|[1369, 1356, 1325, 1493]|Adam 6step|
|asteroid_capitalist|[120, 530, 10, 900]|Adam 6step|

5그룹 모두4후보의 초기 공개 화면이 일치했고, 각 그룹의 실제 생성 궤적도4개가 서로 달랐다.
생성한 모델응답359개 중 업데이트 eligible345개, 실제 반영한3그룹의 eligible217개를 검증했다.
실제 업데이트는18 Adam step/정책버전3회이며, 모델 버전1179는1176 분기의 번호다. 이전 SFT1272의 후속 번호가 아니다.
샘플 역할은 main358/perceive1이다. 실제 업데이트217개는 모두main이었다. shared Qwen을 업데이트했지만 별도 sub-agent 실행 학습의 효과는 이번 native자료로 검증하지 못했다.
Breakout은rank1 sample266의 sampling/full-forward logp차이 mean.093246/max1.385270으로 기존max1기준을 넘어서 전체그룹을 격리했다. 기준을 완화하지 않았고 해당그룹의 모델파일digest는 그대로였다.
Memory/Target/Asteroid의 old-policy KL after는 각각 .00487175/.00171206/.00127334로 목표.02보다낮았다. reference71은계속고정됐고누적reference KL을hard cap으로쓰지않았다.
관측된 training response prefix의 KL이 작아도 방문하지 않은 게임상태의 행동을 모두 보존하는 것은 아니다.

### 실제 도구 사용 변화

| 주 평가16판씩 합계 |Before|After|
|---|---:|---:|
|vision|127|51|
|wait_change|10|23|
|input_program|12|23|
|track_paddle|41|26|
|모델 호출|409|364|
|invalid decision|2|5|

조회127→51회, 전체모델호출409→364회로줄었지만 대기10→23회와invalid2→5회는늘었다. 도구횟수감소를성능개선자체로간주하지않는다.

### Breakout 서브 진단

주 평가두시드에서는before100/362점→after0/0점이었다. after모두playing판이열렸으나phase=serve, lives3으로끝나공을출발시키지못했다.
playing관측은메뉴진입성공을뜻하며실제serve완료와같지않다. 현재startup실패항은playing관측기준이고별도serve완료항은없다.
1376001..1376004 새게임seed와모델RNG(seed+100000)로각30초추가진단했다. 주평가고정모델RNG1373000과다른조건의사후진단이다.
서브관측은전후모두4/4였다. 원점수는before50/20/40/42, after30/40/50/42였다.
서브실패가모든시드에서고정적으로재현된것은아니며, 평가/샘플링조건의민감도가남았다. 모델RNG만단독변경한인과ablation은아니다.
이8판은주32판macro에섞지않았다. 작은RNG변화에도시작·서브가안정적인지더검증해야한다.

### 저장본·검사

체크포인트: runs/tool-grpo-v2/final.
언어SHA 5a4c8a3c6ee17b6323006171c8bd1840437205bcc9c089de4b76d40e6915858e.
adapter파일SHA b42f3508aa64d9455a03df69b77b75d75bfa04e8ad318f1864a2d767fedb36c9.
117회귀/Ruff, 실제generate확률과rollout tensor의일치, source/원모델파일 SHA, 두rank RNG, Adam18step, 저장 tensor finite, 모든소유프로세스·그룹종료를검증했다.
기존827/838/959/1080/1176/1272/ref71 파일과 frozen1080 좌표분기는 보존했다. final에별도point_head파일이없는것은의도다.
원장: 각native folder/tool-credit.json 및 rollout.pt. 그룹별추정advantage와KL: groups.jsonl.
검증: .tools/tool-grpo-v2/final-verification.json/preflight-tests.json/final-ruff.json/completion.json.
비교: runs/tool-grpo-v2/comparison.json/md, serve-probe-comparison.json.
D:미연결로서버에만반영했다. C:미러/commit/push/수집/기본정책승격은하지않았다.

## 재현과 검증

준비 CLI는새run폴더와source SHA·이전모델보존목록을만든다. --check는파일생성/학습없이검사하며 --launch일때만GPU작업을시작한다.
다음은준비된GPU서버의프로젝트root에서수동으로실행하는예시다. 이번완료뒤새작업을실행하지않았다.

```bash
.tools/graph-node-eval-env/bin/python -m scripts.prepare_tool_grpo --out runs/tool-grpo-reproduce --check
# 새 실험을 명시적으로 시작할 때만:
.tools/graph-node-eval-env/bin/python -m scripts.prepare_tool_grpo --out runs/tool-grpo-reproduce --launch
.tools/graph-node-eval-env/bin/python -m scripts.summarize_tool_grpo --run runs/tool-grpo-reproduce
CUDA_VISIBLE_DEVICES= .tools/graph-node-eval-env/bin/python -m scripts.verify_tool_grpo --run runs/tool-grpo-reproduce
```

재현seed재사용은독립새검증으로해석하지않는다. 새검증계획은config에서게임seed와모델sampling seed를분리해사전등록해야한다.
다음개선우선순위는서브/진행실패구분, Breakout을포함한기존상태복습·회귀검증, 샘플링/재계산수치불일치경로안정화다. 후속학습은자동재개하지않았다.


## 학습량 해석 보완

실제 gradient에 사용한 것은3게임의12개플레이/217개main응답/출력token4,906개다.
입력 이미지·프롬프트 token과구분한숫자이며,2epoch재사용이므로새경험이늘어난것은아니다.
정책목적함수의 token노출은약9,812회, Adam업데이트18회에불과하다.
생성전체는20플레이/359응답/8,399출력token이나격리·동률그룹은학습량에포함하면안된다.
범용성·학습효과를판단하기에는상태와게임·역할다양성이부족한연결검증용파일럿이다.
8.5%상승은2게임seed/공통모델RNG의소규모예비관측으로해석해야한다.

본학습다음목표예시로유효GRPO200–300그룹(G4면800–1,200개실플레이)을잡을수있다.
이번유효그룹평균460.87초를단순환산하면26–38시간이며,
격리·무득점그룹재시도/더긴에피소드/주기검증시간은별도로필요하다.
이수치는충분한학습량의이론적최소치나성능보장이아닌예산산정예시다.
규모확대시게임별유효그룹·직접행동/도구·서브상태·sub-agent표본을보장하고,
샘플링확률불일치및짧은Pong구간의동률문제도함께다뤄야한다.
이평가보완으로추가GPU학습을시작하지는않았다.
