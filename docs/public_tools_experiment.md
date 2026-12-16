# 모델 선택형 공개 관측 도구 실험 v1

2026-12-15 사용자 요청: 객체 인식·추적 이외에도 유용한 도구를 제안·구현하고 실제 게임에서 실험한다.
D: 경로는 연결되지 않아 기존 SSH 서버 /home/kasm-user/Generalist-Gaming-Agent 에서만 작업한다.

## 제안과 구현

| 도구 | 인자/역할 | 제한 |
|---|---|---|
| vision | 공개 픽셀의 카드/타깃/공/색상영역, 객체ID·박스 조회 | 기하·색상 heuristic. 모든 게임의 의미 객체 인식/OCR가 아님 |
| object_action | 객체ID로 click/move 요청 | 다음 정상관측에서 재확인. 대상을 잃으면 skip, 오래된 좌표로 대체하지 않음 |
| effect | 직전 물리행동 이후 전체/국소 픽셀 변화·반복·실행ack 확인 | 변화가 보상/성공이라는 주장은 하지 않음 |
| input_program | 공개 조작법에 있는 키·버튼을 짧게 유지 | 100~1500ms, 최대4키/1버튼, 요청 외 입력 추가 없음 |
| wait_change | 애니메이션/반응을 기다리며 정상관측만 사용 | 100~1000ms 또는12관측 이내, 변화/timeout 결과 반환 |
| notes | main·skill frame이 관찰 사실·목표를 저장/조회 | 12개×300자, agent_written_unverified 표기 |

MAIN/skill은 기존 act/call에 더해 {"op":"tool","name":"effect","args":{}} 형태로 호출한다.
읽기 도구는 같은frame의 inbox로 결과를 돌려주고 모델이 행동/호출을 이어간다.
물리입력 도구는 정상게임 tool로 실행되며, 다음관측에서 효과를 확인한다.
모든 도구는 선택사항이며 고정 게임별 라우터·강제호출은 없다. advisory역할은 기존return/call만 유지한다.
가중치는 바꾸지 않고 프롬프트 예제만 제공했다. 도구사용 SFT를 했다고 주장하지 않는다.
sub-agent 언어모델은 기존 공유Qwen이며 host도구는 결정론적계산/상태관리 코드다.

입력은 정상공개관측·public description/controls·실행ack·모델작성메모뿐이다.
정책에 native state/DOM/score/game_id/교사해답/추론중추가스크린샷은 제공하지 않는다.
동적객체 ID는 .6초를 넘겨 재관측되면 새ID가 될 수 있다. Qwen이 오래 걸리면 object_action이
대상을 잃었다고 반환할 수 있으며, 같은색 타깃을 임의로 같은객체라고 주장하지 않는다.
추적은 짧은정상관측 사이의 기하연결이며 비동기 detector/tracker 서비스는 아직 아니다.

소스: submission/public_tools.py, training/tool_agent.py, training/tool_eval.py.
검사: tests/test_public_tools.py 포함55회귀 통과. .tools/public-tool-experiment-v1/tests.json.
실제 Qwen15초×2게임 smoke 완료/가중치불변. vision 자발호출 확인.
짧은 smoke는 warmup·관측진단이며 본비교에 포함하지 않는다.

## 사전 등록 실험

runs/public-tools-v1/protocol.json 에 평가전 게임·시드·가중치·소스SHA를 고정했다.
parent/후보 모두 runs/runtime-sft-v2/train/final 정책1080 및 동일head를 사용한다.
GPU0 baseline=이전수정실행기, GPU1 tools=선택형공개도구실행기.
8게임: Pong/Breakout/Memory/Target/Maze/Tower/Asteroid/Cavebots.
새 평가시드1165001/1165002 각2판, Maze120초·나머지60초, 실제시계unpaused.
32본평가판; smoke1164999는별도격리.
maxcalls4/depth3/tokens128/temperature.6/decisioncap512 동일. 학습·PPO재개·교사시작 없음.
에피소드별 Torch RNG seed 동일, 실제시간·프롬프트차이 때문에 궤적은 달라질 수 있다.
전체16게임이나 미지게임 일반화를 대표하지 않는 사전선택부분집합이다.

새실행기는 도구목록·사용예제·공개픽셀 계산비용이 추가된다. 따라서 baseline대비 차이는
도구사용 가능성과프롬프트/실행기비용을 합한 package효과다. 개별도구의 인과적기여를
분리하는 ablation으로 해석하지 않는다.
성공한도구호출/인자오류/물리service·기존pixel skill·Qwen호출을 명시적으로 구별해 기록한다.
학습없이도 도구를 써서 좋아지는지, 단순 조회가 지연만 늘리는지 확인한다.

owner .tools/public-tool-experiment-v1/owner.py,
진행 runs/public-tools-v1/owner-state.json, 각arm state.json/results.json.
완료후 scripts/summarize_public_tools.py가 각arm16판과같은weights/source를 검증한다.
원838/959/1080/ref71 체크포인트와 이전runtime실험 소스는 수정하지 않는다.

## 완료 결과 (2026-12-15)

고정1080·동일head로 baseline16판 + 선택형도구16판을 모두 완료했다.
두 GPU에서 각각한arm을 실행했다. 새학습/PPO/교사시작 없이 새평가시드1165001/2를 사용했다.
32본평가 모두 정상완료·driver오류없음, 가중치·실행소스SHA불변을 확인했다.
스모크2판과 별도의 scripted native연동검사는 본성능비교에서 제외했다.

| 정규화 macro 평균 | 이전수정실행기 | 선택형도구실행기 |
|---|---:|---:|
|평가부분집합8게임|0.227406|0.161730|
|수집게임부분집합6종|0.303208|0.209708|
|공식게임부분집합2종|0.000000|0.017795|

전체8종 평균은 약28.9% 하락했다. 개선1게임/하락2게임/동률5게임이다.
공식부분집합의 개선은 Asteroid한게임에서 나왔고 Cave는 두조건모두 시작하지 못했다.
이 표는 이전12종/공식4종SFT표와 게임·시드가 다르므로 직접이어붙여비교하지 않는다.
새도구를 기본실행기나기본정책으로 승격하지 않았다.

### 전 게임 원점수 (동일2시드)

| 게임 | 이전수정실행기 | 선택형도구 |
|---|---:|---:|
|general_pong_v1|0 / 0|0 / 0|
|general_breakout_v1|2464 / 10|70 / 80|
|general_memory_v1|5 / 3|3 / 5|
|general_target_v1|1735 / 1522|1226 / 1507|
|general_maze_v1|0 / 0|0 / 0|
|general_tower_v2|0 / 0|0 / 0|
|asteroid_capitalist|0 / 0|10 / 400|
|cavebots|미시작 / 미시작|미시작 / 미시작|

Breakout baseline2464는 정규화점수에서 상한1로 제한된다. 따라서 원점수를 그대로
서로다른게임에합산해비교하지 않는다. 단일시드의 높은점수에 대한 변동성도 크다.
Memory평균은4쌍으로 같았다. Tower는한시드에서 시작관측55→14.4초였지만 두조건모두0점.
Asteroid0/0→10/400으로 개선됐지만 개별도구의 인과효과라고 단정할 수 없다.

### 자율 도구 사용과 실제 실행

| 도구 | 모델요청 | 실제 확인 |
|---|---:|---|
| vision |25|24개정상조회, 1개스키마오류(unexpected args) |
| effect |3|공개화면변화측정 반환 |
| object_action |1|Tower의 o1이현재안보여 object_not_visible, 실제클릭없음 |
| input_program |1|Asteroid에서 ArrowLeft+ArrowDown 800ms 실제실행ack ok |
| wait_change |0|본평가에서미선택 |
| notes |0|본평가에서미선택 |

모델은프롬프트예제만으로 읽기/입력도구를 일부 선택했지만 대부분객체조회에 치우쳤다.
모든도구가자율적으로유효활용됐다고 주장하지 않는다.
input_program사례는 main→skill→return→main의3개Qwen호출뒤실행됐고 의사결정지연8.19초였다.
800ms입력자체가싸더라도 도구선택까지의 그래프호출이 길면 실시간성능이 나빠질 수 있다.
기존pixel motor의자동lease와 모델이명시적으로고른 host도구를 구별해기록했다.

전체8게임 에피소드별중앙값의중앙값:
Qwen호출2.067→2.179초, agent.step1.839→2.053초.
총Qwen호출391→381, invalid decision11→13, 시작관측14/16→14/16.
총호출이줄어도프롬프트·내부조회·이미지계산비용으로시간당유효행동이줄 수 있다.
도구제공과 프롬프트/관측전처리를 묶어 바꾼 package실험이다.
추가프롬프트만의대조나개별도구ablation을하지않았으므로 성능차를특정도구탓으로단정하지않는다.

### 기능 검증과 보존

55회귀검사/Ruff통과. 정상관측만으로도구결과를반환하는별도Breakout native probe도통과했다.
이probe는 scripted backend로6종모두호출하고500ms Space입력의실제실행·지속시간을검사한
프로토콜통합검사다. Qwen의자율플레이성능증거로쓰지않는다.
.tools/public-tool-experiment-v1/native-probe.json에상세행동/ack/trace를보존했다.

기존838/959/1080/ref71의adapter파일해시,1080head파일, 이전runtime소스스냅샷의불변확인.
모든소유실험프로세스종료, PPO는계속stopped, 가중치업데이트없음.
.tools/public-tool-experiment-v1/completion.json/tests.json/ruff.json 및 source/manifest.json이검증근거다.
runs/public-tools-v1/comparison.json/md에원점수·정규화·도구·오류·지연을전부보존했다.

현재결론은 도구목록만추가해서는일관개선이안된다는것이다.
다음검증가설은 도구호출필요성·반환결과후행동·실패시재조회/다른행동을직접지도하고,
매MAIN호출에전체도구스키마를반복제시하는비용을줄이는것이다.
다음단계학습이나평가를자동시작하지않았다.

## 후속 후보 (이번 미구현)

공개화면 OCR/HUD판독, 장애물격자·경로계획, 충돌/도착시간 추정도 후보지만,
도구를 한 번에 늘리기보다 현재선택형도구의 호출·실제효과·비용부터 확인한다.
특히 OCR점수나모델예측진행도를 학습보상으로 바로쓰지 않는다.

## 실행 진입점

옵트인 연구용 Agent: submission/tool_entrypoint.py. 기본 submission/agent.py는 변경하지 않는다.
저장소와training의존성이 함께 있어야 하며 이파일하나만 Kaggle에 배포하는 독립번들은 아니다.
정확한local Qwen 재현은 training.tool_eval와등록된 protocol.json을사용한다.
일반생성은 ToolDelegatingAgent(backend, LLMConfig(...), DelegationConfig(...))로연결한다.
