# 도구 사용 SFT v1

2026-12-15 사용자가 도구 사용 학습을 요청했다. 기존1080+동일도구실행기와 학습후모델을 비교한다.
D:미연결로 /home/kasm-user/Generalist-Gaming-Agent 서버에서 작업. C:미러/commit/push없음.

## 학습 목표와 데이터

호출 선택뿐 아니라 반환 후 행동, 사라진객체/문법오류/불법입력 복구, 직접행동을 함께지도한다.
자료 .tools/tool-use-data-v2: train1488/validation732. 원12게임 성공시연의public화면을사용한다.
시드/이미지분할유지, 평가궤적미사용, 같은request에상충target이있는자료는loader가거부한다.
초도prototype .tools/tool-use-data-v1은 call/direct충돌문제로보존·학습제외했다.

이 데이터는 실제hosttool코드를공개화면에서실행해결과를재계산한 counterfactual decision pairs이다.
새도구를사용해native게임에서성공한새궤적으로주장하지않는다.
기존성공궤적의행동을continuation정답으로활용하며, tool결과에정답행동hint를넣지않는다.
vision은실제검출객체가teacherpoint를포함할때만호출정답을만든다.
정적카드의ID행동은동일그림을다음frame으로넘긴프로토콜검증이다. 동적게임이멈췄다는뜻아니다.
input_program은publiccontrols를검사하고원래teacher단일sequence와입력이동등한경우만사용한다.
wait는원래skip의다음native공개관측과그시간간격으로검증했다.
effect/notes는명시적인skill요청형curriculum으로가르치며매MAIN결정마다쓰게강제하지않는다.
잘못된vision인자/만료objectID/미기재키의실제tool응답으로복구정답을만든다.
주입한인터페이스오류는실제native플레이실패라고표기하지않는다.

## 업데이트

parent runs/runtime-sft-v2/train/final 정책1080.
96update×8calls, 새Adam LR1e-5/gradclip1/reference71고정full-vocabulary KL beta.02.
batch:호출2+반환후2+복구1+도구없는직접행동1+game/kind균등공식/합성복습1+기존graph역할복습1.
총768draw =신규576+복습192. 모든toolcall6종32회씩/복구3종32회씩, direct96회.
native공식48/synthetic48복습, old main/perceive/coach/critic/skill보존표집.
좌표head와grounding용LoRA1080을별도고정한다. 언어LoRA만CE로학습하며head MSE재학습없음.
고정입력에서부모features동일/학습후동일을검증한다. 출력행동자체는언어학습으로달라질수있다.

소스 training/tool_sft_data.py/tool_sft_train.py/tool_frozen_policy.py/tool_sft_eval.py,
검사 tests/test_tool_sft.py. 기존실행기/도구코드는수정하지않는다.
61회귀검사통과, token상한128/EOS명시/finite/양의역할gradient/optimizer/reference/grounding검증.

## 평가

두GPU: GPU1 SFT, GPU0 frozen1080+동일도구runtime control16판.
두작업완료후학습모델after16판을GPU0/1로나눠실행한다.
8게임(Pong/Breakout/Memory/Target/Maze/Tower/Asteroid/Cavebots), 새시드1195001/2.
Maze120초/기타60초real-timeunpaused. maxcalls4/depth3/tokens128/temperature.6 동일.
모든평가에같은toolruntime와frozen1080좌표매핑을사용해언어SFT차이를비교한다.
이전tool실험1165001/2및기존학습100.../검증110...과분리. Cave학습제외.
툴사용학습의변화는독립val30개(종류별2개)생성probe와CE, 실제게임32판으로나눠평가한다.
정확일치는엄격한JSON/summary문구까지포함하므로tool선택정확도와함께해석해야한다.
각게임2시드부분집합기술비교이며통계확정/전게임일반화주장금지.

완료상태 runs/tool-use-sft-v1/owner-state.json, train/progress.json, control/results.json.
실행 .tools/tool-use-sft-v1/owner.py. 완료뒤comparison.json/md, 체크포인트train/final 보존.
PPO는계속중단, 기존838/959/1080/ref71 및head·데이터는보존한다.

## 완료 결과 (2026-12-15)

정책1176 SFT와모든실제게임비교를완료했다.
원실행기고정1080/1176 각16판=32판, 같은1176의형식정규화진단16판, 총48판이다.
69회귀검사/Ruff통과, 모든소유학습·평가·probe프로세스종료, PPO는계속stopped다.

### 언어·도구 학습 검사

| 고정검증30개 probe | 1080 | 1176 |
|---|---:|---:|
| 평균teacher-token CE |0.661174|0.057600|
| 엄격한출력라벨일치 |3/30|16/30|
| 유효JSON |27/30|30/30|
| tool이름라벨일치 |3/17|11/17|
| 반환후응답라벨일치 |0/10|6/10|
| 오류복구라벨일치 |1/6|3/6|

32/64/96update 검증CE는 .154856/.084488/.057600이었다.
이 CE는전체validation732개평균이아닌고정30개probe다.
라벨일치는교사의특정호출선호·정확한요약문구/인자를검사한다.
예를들어input_program대신기존sequence로발사+이동을하는유효한대안도불일치로잡힌다.
따라서11/17을가능한모든유효행동에대한도구사용정확도라고해석하지않는다.

별도의반환값변형single-response probe는3종template×3변형=9개다.
새객체ID집합/새메모nonce/변경pixel변화값을반영하는지확인했다.
모델메시지의실제host결과만바꾸고이미지·가중치·teacher타깃은SFT에추가하지않았다.

| 변형검사 | 1080 값사용 | 1176 값사용 | 1176 엄격라벨일치 |
|---|---:|---:|---:|
| 객체ID치환3종 |0/3|3/3|0/3|
| 메모값치환3종 |0/3|3/3|3/3|
| 픽셀변화값치환3종 |0/3|3/3|3/3|
| 합계 |0/9|9/9|6/9|

객체ID조건은현재반환목록안의ID를쓰면값사용으로계수한다.
1176은o100/o500/o900처럼새목록의첫객체를골랐다. 교사가고른객체o101/o501/o901과는3개모두달랐다.
즉반환값을읽기시작했지만올바른대상선택·기억·회피까지해결됐다는뜻은아니다.
이검사는다음한응답의interface활용이며9개의독립게임승리나완전한멀티턴실행능력검사가아니다.

### 실제게임 점수

두기본조건은같은toolruntime/frozen1080grounding을쓴다.
세번째는SFT롤아웃중발견한namespace오류후추가한별도진단이다.

| 정규화macro | 1080+도구 | 1176+동일도구 | 같은1176+형식정규화 |
|---|---:|---:|---:|
|8게임부분집합|0.121773|0.176125|0.183332|
|수집6게임|0.153250|0.207125|0.216583|
|공식2게임|0.027344|0.083125|0.083576|

이번SFT구성의평균은 .121773→.176125로개선됐다. 형식정규화진단은 .183332였다.
학습효과와같은모델의인터페이스정규화효과를구별한다.
각게임2개시드/사전선택8게임의기술적비교이며전체게임·Kaggle비공개평가성능을뜻하지않는다.
baseline은GPU0에서GPU1 SFT와동시에돌았고after는두GPU분할이었다. 시스템부하·실시간성의잡음도있다.
형식진단은이미오류를관찰한같은시드를재사용했으므로새sealedtest라고주장하지않는다.

| 게임원점수 (각2시드) | 1080 | 1176 | 1176+형식정규화 |
|---|---:|---:|---:|
|general_pong_v1|0 / 0|0 / 0|0 / 0|
|general_breakout_v1|50 / 50|60 / 40|30 / 50|
|general_memory_v1|4 / 3|3 / 3|5 / 4|
|general_target_v1|508 / 1220|1889 / 1382|1562 / 1226|
|general_maze_v1|0 / 0|0 / 0|0 / 0|
|general_tower_v2|0 / 0|0 / 0|0 / 0|
|asteroid_capitalist|0 / 630|0 / 840|10 / 850|
|cavebots|미시작 / 미시작|56 / 56|55 / 56|

SFT의주요점수이득은Target/Asteroid와Cave시작회복에서나왔다.
Memory는SFT단독에서하락했고형식정규화후5/4쌍으로회복했다.
Pong/Maze/Tower는여전히0점이다. Cave는시작관측0/2→2/2를확인했지만
최종native reading의victory=False/evolution_rate=.8/energy25로전투·승리를확인한것이아니다.
Cave점수상승을전략적플레이능력의증거로단정하지않는다.

### 호출 namespace 정규화

1176은Game입력click을op=tool/name=click으로내보내16회host-tool오류를냈다.
선택형NamespaceBackend는실제public Game tool목록안의이름/인자만
op=act/tool/params로기계적으로바꾼다. act의args별칭도params로바꿀수있다.
이미존재하는params와args가충돌하면추정하지않고, advisory역할의물리권한을늘리지않는다.
좌표/키/버튼/시간을새로고르거나교사시작을넣지않는다. 이후기존harness검증/정상관측deferral을그대로쓴다.
모델에게주는messages는동일하며추가metadata는host의허용Game tool목록뿐이다.
원모델response/tokenIds는그대로두고namespace_normalization을별도로그로남긴다.
모델이수정된JSON을생성했다고속이거나행동확률을만들지않는다.

진단조건의실제정규화는6건, host-tool오류는0건이었다.
다른모델결정오류까지모두사라진것은아니다: invalid decision은25→18→15였다.
동일1176의조건변경으로게임궤적이달라져6건과기존16오류가일대일로대응하는것도아니다.
69회귀에서원입력불변/원로그보존/role권한/동일messages/정상관측pointer를검사했다.

### 남은병목

vision호출은23→120→150으로늘었다. SFT로반환활용은늘었지만불필요조회도늘었다.
총Qwen호출375→449→457, 에피소드별Qwen중앙값의중앙값2.074→2.005→1.788초.
여전히한호출이초단위이고여러graph호출은더길다. 이숫자는시스템부하/짧아진출력등도포함한
기술통계이며SFT만으로커널추론이빨라졌다고주장하지않는다.
다음개선우선순위는객체상태/대상선택교정과이미조회한화면에서의중복호출억제다.
새학습이나PPO를자동시작하지않았다.

### 저장본과 검증

체크포인트 runs/tool-use-sft-v1/train/final 정책1176,
언어LoRA SHA ddad685b0777c942c12544d8f6b13799733682d0e0e916fa03490c432dd5c94a,
adapter파일 SHA5593f662b6b6ea34d5a509144f7ac8ce900beda5959a33565bf384994c80ca39.
Adam96/RNG/finite/모든sample의양의gradient검증. 실제draw768(신규576/복습192),
main482/skill229/perceive·coach·critic각19.
reference71파일과기존827/838/959/1080, 모든이전head·소스·데이터보존.
별도grounding1080과head1080은입력고정시feature가부모와같고SFT후에도SHA가같다.

최종folder에새head파일이없는것은의도다.
FastFrozenToolPolicy.restore(final) 다음configure_grounding(parent1080)으로읽어야한다.
frozen_grounding.json/tool_runtime.json이참조를기록한다.
기존load_head(final)이나원래genericGroundedPolicy로읽으면안된다.
선택형연구진입점 submission/tool_namespace_entrypoint.py (저장소training의존성필요).
기본submission/agent.py와기본정책은바꾸지않았다.

원SFT비교 runs/tool-use-sft-v1/comparison.json/md,
3조건진단 runs/tool-namespace-v1/comparison.json/md,
검증 .tools/tool-use-sft-v1/final-verification.json/completion.json/final-tests.json/final-ruff.json.
실행소스 primary source/, namespace-source/, 최종추가코드 final-source/에SHA와함께보존했다.
모든소유프로세스종료/PPO중단/기본승격없음. 서버작업만완료했고D:미연결이라C:미러에덮어쓰지않았다.
