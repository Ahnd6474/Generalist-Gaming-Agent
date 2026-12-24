# 문맥 초과와 반복 조회 교정

**완료 상태:** 동일 정책944의 최종 Kaggle 버전10·4판을 완료하고 가중치 불변을 확인했다. 문맥·형식 오류는0회였으나 Memory 점수는0·0, Target은1652·0이었다. 현재 결과와 다음 학습 과제는 [최종 진단](context_trace_results.md)을 따른다. 아래는 수정 과정과 재현 근거다. PPO는 계속 보류한다.

PPO 실행은 사용자 중단 후 `CANCEL_ACKNOWLEDGED`를 확인했다. 실제 SFT 최종 정책944·232step 체크포인트를 회수했고 certificate의 모든 파일 SHA를 검증했다. 로컬 보존 위치는 `.tools/tool-learning-v1/output-v1/gga-tool-learning-results/checkpoints/sft-final`이다. 이후 평가에는 이 가중치를 고정하며 PPO를 재개하지 않는다.

## 원인과 수정

기존 요청은 최근 도구 결과3개를 넣었다. 같은 `track_objects` 결과가 중복되고, 객체별 장문의 주의 문구와 긴 소수점 좌표·속도·변위가 반복됐다. 조회 결과를 이미 제공했어도 같은 화면에서 그 도구를 다시 선택할 수 있었다. 모델 encoder는 문맥8192토큰을 넘으면 요청을 거부했고, 같은 큰 상태를 다음 결정에 다시 보내면서 fallback이 반복됐다.

- 같은 종류의 오래된 vision/tracking/effect 결과를 최신 결과로 대체한다. child의 반환·메모리·과제 문맥은 이 과정에서 제거하지 않는다.
- 시각 객체·이동 결과의 반복 문구를 제거하고 기하 수치를 소수점2자리로 표현한다. 전체 객체 ID·상태·좌표·속도를 유지한다.
- 그래도 넘으면 객체 목록을 columns/rows/present 비트로 구조화한다. 첫 객체 몇 개만 남기지 않으며, 누락 속성과 null/false를 구별한다.
- 실제 encoder로 요청을 다시 측정한다. 생성 token 예산과 thinking 종료 여유8token을 확보하고, 성공한 표현만 실제 요청·샘플에 반영한다.
- 이미지·기억·JSON 행동 schema는 자르지 않는다. 가능한 구조화 표현으로도 맞지 않으면 각 표현의 토큰 수와 원인을 명시한 오류를 낸다. 토큰 배열을 임의로 잘라 통과시키지 않는다.
- 같은 관측에서 이미 조회한 도구를 다시 광고하지 않고 조회를2회로 제한한다. 새 입력 없이 같은 픽셀을 다시 받은 경우에도 현재 role에 이미 제공한 조회를 재사용한다. 새 입력이나 바뀐 화면에서는 조회를 다시 허용한다.

기존 VisualMotor·패들·Maze 제어기는 유지한다. 변경된 실제 문맥·전후 token 수·압축 수준은 call의 `context_budget`에 기록하며, 평가 집계에도 포함한다. PPO를 나중에 재개하더라도 샘플에 저장한 실제 입력과 행동 schema로 확률을 재계산한다. 문맥 변환 코드 해시도 resume identity에 포함한다.

## 로컬 검증

실제 Memory·Target·2048 평가에서 저장한 요청101개를 복구해 실제 Qwen tokenizer로 분석했다. 각 요청에서 이미 기록된 이미지/template token 오버헤드를 유지하고 텍스트 표현만 바꿨다. 저장된 성공 요청의 최대 길이는7106token이고, 가장 강한 구조화 표현의 최대는6440token이었다. 실패한 encoder 요청 자체는 call로 저장되지 않았으므로 이를 복구했다고 주장하지 않는다.

중복 객체 결과3개를 넣어 초과를 재현한12개 검사에서 최대11534→5601token으로 줄었고, 생성·thinking 여유를 포함해 모두8192 안에 들었다. 이것은 CPU의 문맥 재현 검사이며 모델 플레이나 성능 향상의 증거가 아니다.

관련85개 테스트가 통과했다. 모든 객체 보존, 누락/null/false 구분, memory·이미지·child 반환·행동 schema 보존, 예산이 충분할 때 원문 유지, 축소 불가능한 요청의 비파괴 실패, 조회 제한과 입력 후 조회 복구, 기존 제어기 및 PPO 확률 경로를 검사했다.

```text
python -m scripts.audit_context_budget
python -m unittest tests.test_context_budget tests.test_interaction_harness tests.test_interaction_learning tests.test_eval_inference tests.test_game_pipeline tests.test_tool_grpo.CreditTests tests.test_action_delta -q
```

검증 자료는 `.tools/context-budget-v1/replay-audit.json`, 테스트 로그는 `.tools/context-budget-tests.log`다.

## 실제 게임 재평가

비공개 [정책944 문맥 교정 평가](https://www.kaggle.com/code/dannyahn/gga-context-budget-policy944) 버전1이 RTX Pro6000·Internet OFF에서32판을 완료했다. 가중치 불변을 확인했다. SFT·PPO·optimizer를 생성하지 않는 평가 전용 실행이다. 게시 source와 설정을 다시 내려받아 검증하며, 기존 게시본은 덮어쓰지 않는다.

동일 SFT944의 기존32판과 같은16게임·시드·요청 sampling seed·실시간 예산을 사용한다. Memory·Target·2048을 먼저 실행하고 기존 자동 제어기를 유지한다. score·시작·반복 조회/skip·fallback 원인·문맥 압축·추론 지연을 비교한다. 도구를 숨기는 정책도 변경했으므로 전체 교정 효과의 비교이며 압축 하나만의 효과로 분리하지 않는다.

준비 스크립트는 `scripts/prepare_context_budget_evaluation.py`, 게시 노트북은 `.tools/context-budget-v1/deploy/context-budget.ipynb`다. Memory 원점수는 두 판 모두0, Target은0·90이었다. Memory 첫 판에는 문맥 fallback69회가 남았고 두 번째 판은 오류0회였지만 점수도0이었다. 따라서 문맥 압축만으로 게임 성능이 회복됐다고 볼 수 없다. 공식 Kaggle 점수가 아니다.

## 후속 trace 교정 v2

실제 `transitions.jsonl`과 공개 관측 이미지를 분석했다. Memory 첫 판에서 `run_skill`의 완료 결과가 반환 결과와 `interaction_state.recent_experiments`에 중복됐고, 기존 압축은 이 두 경로를 처리하지 못했다. 마지막 성공 요청과 실제 실행 결과를 조합하고, 저장되지 않은 실패 요청과의 차이를 기록된 raw 길이에 맞춘 CPU 재현에서 기존 토큰 수8544→8425→8033을 재현했다. 생성 여유200을 더하면 한도를 초과한다. 새 표현은7189토큰이며 여유를 포함해8192 안에 들어간다. 정확한 실패 요청 자체를 회수한 것은 아니다. 재현 보정은297토큰이며 `.tools/context-budget-v2/memory-failure-replay.json`에 명시한다.

- `run_skill` 등 실행 결과와 최근 실험의 모든 이동 객체를 구조화한다. 동일한 최근 실험은 canonical 반환 결과를 가리키는 참조로 바꾼다. 실제 결과·목표·dispatch·판정은 유지한다.
- 오류 없이0점이던 Memory 판은 명시적 skip28회, 카드 선택을 통한 두 장 비교0회였다. 클릭 대신 Restart 위치의 긴 입력만 있었다. 조작 문장의 관사 “a”, “face-down”, “left mouse”가 각각 A키·아래·왼쪽 키로 오인되는 경로도 확인했다. 명시적 키 바인딩 문법으로 제한한다.
- 같은 픽셀에서 명시적 skip이2회 누적되고 선택 가능한 객체가 있는데 실행 중 입력이 없으면, 다음 결정은 입력 또는 집중된 sub-agent 호출을 요구한다. 실제 좌표나 행동을 호스트가 대신 선택하지 않는다. 두 객체 공개 후 애니메이션이나 진행 중 프로그램에는 기다림을 허용한다.
- 실험의 이동/상태 판정 query는 실제 공개 track ID, 개수 판정 query는 공개 객체 kind로 제한한다. `track_id=...` 문자열이나 범주명을 이동 추적 ID로 잘못 보내는 경로를 막는다.
- Target은 클릭이 접수됐지만 원래 화면보다3~4프레임 늦은 입력이었고, 두 판의 hits/misses는0/11·2/21이었다. 기존 이동 표적 제어기에 공개 과거 프레임으로 측정한 속도와 이전 입력 ack 지연에 따른 짧은 포인터 선행량을 추가한다. 모호한 연관·오래된 프레임에서는 속도를 만들지 않는다. DOM/native 위치는 읽지 않는다.

로컬 실제 비정지 브라우저에서 고정된 시작/클릭 입력과 기존 자동 제어기를 사용한15초×2시드 검사에서는 명중14/28→26/28이었다. 이 검사는 모델 평가가 아니고, 입력 보정 경로의 기능 검사다. 스크립트와 trace는 `.tools/probe_pointer_latency.py`, `.tools/context-budget-v2/native-probe-2`에 있다. 관련115개 테스트가 통과했다.

새 준비 스크립트는 `scripts/prepare_trace_correction_evaluation.py`다. 기존 실행 runtime을 별도 경로에 복사해 검증한 뒤 수정된 Python 파일을 반영하고 manifest를 다시 만든다. v1 원본은 유지한다. 실제 비교는 동일 정책944·16게임×2시드·sampling seed·실시간 예산·Pro6000·Internet OFF로 실행하며, PPO는 계속 보류한다. 모델 평가가 완료되기 전에는 로컬 기능 검사 결과를 게임 성능 향상으로 보고하지 않는다.

Kaggle 버전2는 중첩 ZIP의 자동 해제로 인해 모델 로딩 전에 검증이 중단됐다. 풀린 runtime을 고정 manifest와 파일별 SHA로 검증하는 경로를 추가하고 회귀 검사 후 버전3으로 재실행했다. 원래 ZIP이 존재할 때의 해시 검사도 유지한다. runtime440개 파일의 로컬 preflight가 통과했다. `.tools/context-budget-v3/published.json`은 다시 내려받은 source와 Pro6000·Internet OFF·비공개 설정의 일치를 기록한다. 동작 교정은 v2와 같고 가중치는 변경하지 않았다.

`python -m scripts.analyze_input_traces <결과 폴더> --out <보고서.json>`으로 Memory·Target의 모델 선택, fallback, 실행된 클릭, frame 기준 입력 지연, native moves/pairs/hits/misses를 따로 집계한다. 호출이 성공했다는 사실과 게임 진행은 구분한다. 이전 판의 분석은 `.tools/context-budget-v2/baseline-input-analysis.json`에 보존했다.

### 버전3 우선 결과와 중립 program 교정

실제 모델 로딩 후 Memory 두 판의 fallback은0회였지만 점수는0·0이었다. 모델 선택은 첫 판 skip36회, 둘째 판 skip19회였다. Target 첫 판은0→1507점·fallback0회였고, 두 번째 판은 시작하지 못해 원점수 미측정이었다. 시작 전 scene_snapshot9회·find_ui8회·skip15회였다. 첫 판 개선만으로 시작 신뢰성까지 해결됐다고 판단하지 않는다.

실제 브라우저로 Restart 위치의 짧은 probe→release 이후 상태를 재현해, `program_left_s=0`이고 키/버튼도 비어 있지만 `program`에 `{keys:[],buttons:[],x:null,y:null,start_frame:112,end_frame:312}` 중립 watchdog 꼬리가 남는 것을 확인했다. 기존 guard의 `not obs.program` 조건 때문에 이후 skip이 계속 허용됐다. 실행 중 입력은 남은 시간으로 판정하도록 고쳤다. 공개 객체2개가 계속 열려 보이는 경우도 무제한 대기 근거로 삼지 않고, 동일 픽셀에서4회 이상 명시적 skip이 쌓이면 다른 입력/집중된 위임을 요구한다. 실제 애니메이션 직후와 남은 입력 시간이 있는 경우에는 대기를 유지한다.

중립 program을 포함한 회귀 검사를 통과했고, CPU 브라우저에서 같은 상태의 guard가 `input_or_delegate_required=true`로 바뀌며 테스트 actor의 클릭으로 이어지는 것을 확인했다. 이 검사에는 실제 모델 성능 점수를 부여하지 않는다. 후속 Kaggle 버전4는 동일 정책944와 기존 Memory·Target 두 시드, 총4판에 집중한다. 전체16게임 목록에서의 sampling seed 인덱스와 시간 예산을 유지하며, 버전3의 전체 비교 실행은 보존한다. PPO는 어느 실행에서도 재개하지 않는다.

### 버전4 원본 trace 분석과 버전5 교정

버전4는4판을 완료했고 v1과 동일한 adapter digest `94780663294720ad9035ec4f5558497bf5a2e4130c42e72003200de99ed947e3`를 확인했다. PPO·optimizer는 생성되지 않았다. 네 판 모두 fallback0회였지만 Memory는0·0, Target은1418·시작 실패였다. Target의 시작한 판은20명중·10실패였다. 실행이 성공했다는 사실과 정책 성능을 분리한다.

99개 원본 관측/늦은 관측/후속 관측 이미지를 회수했다. Memory 첫 판은 하트 카드 한 장을 연 뒤 다음 카드를 고르지 않고 skip35회였다. 두 번째는 카드 두 장을 선택한 시도1회 이후 skip21회였다. **native `moves`는 공개한 카드 수가 아니라 두 번째 카드를 고른 시도 수**다. 첫 판에서 moves0이어도 카드 한 장은 실제 공개됐다. 두 판의 timer가 매초 바뀌면서 이미지 해시는 각각31개·19개로 계속 달라졌고, 기존 guard의 skip 누적을 초기화했다.

- 픽셀 정체는96×64 grayscale의 평균 절대 차이≤0.0005로 측정한다. 매번 이전 프레임을 따라가지 않고 idle 구간의 시작 관측과 비교하므로 점진적 누적 변화도 감지한다. 실제 시간 표시만 변한50개 관측은 모두 같은 정체 상태였고, 최대 차이는0.0000505였다. 카드 한 장 크기의 변화는 별도 테스트에서 구분한다. 단, 이 수치는 모든 게임의 의미론적 진행을 보장하는 척도는 아니다.
- Target의 시작 실패 판은 같은 이미지가 계속됐지만 heuristic 객체0개라 guard가 적용되지 않았다. 검출 객체가 없어도 공개 조작 설명의 키나 원본 화면에서 직접 입력을 선택할 수 있으므로, 객체 개수로 입력/위임 요구를 제한하지 않는다. 입력 자체나 좌표를 호스트가 대신 정하지 않는다.
- 문서화된 키가 없는 게임의 sequence에서 `keys:[]` 제한은 필드 자체를 제거하는 방식으로 표현한다. 실제 모델이 maxItems0 제한에도 `keys:["a"]`를 생성했고 실행 전 validator가 거부한 사례를 확인했다. 키 없는 클릭 프로그램은 키 필드 없이 표현하며, 실제 문서화된 키는 유지한다.
- 단일 문자 키를 엄격히 읽는 과정에서 Q drops·ArrowUp/Right/Down/Left·Shift 같은 명시적 조작을 누락하지 않도록 회귀 사례를 추가했다. 관사a·face-down·left mouse를 키로 오인하는 경로는 계속 막는다.

관련118개 테스트가 통과했다. 실제 timer 관측 재생은 `.tools/context-budget-v6/timer-noise-replay.json`, 원본 trace 집계는 `.tools/context-budget-v6/previous-input-analysis.json`이다. Kaggle **버전5**의 고정 배포 source는 `.tools/context-budget-v6/deploy`이며 runtime·adapter Input은 `.tools/context-budget-v5/dataset`이다. 준비된 source를 보존하기 위해 로컬 artifact 번호와 Kaggle 게시 버전 번호를 따로 기록한다. `.tools/context-budget-v6/published.json`에서 실제 게시본 일치 여부를 확인한다. 동일 모델·네 판을 다시 실행했으며 실제 성능은 이 새 결과로 판단한다.

### 전체 결과 페이징과 포인터 계약

버전5는 정체 판정이 작동하면서 Memory 첫 판에서 실험2개를 실행했다. 그 결과 서로 다른 결과가 누적돼 다시 문맥 fallback50회가 발생했다. 따라서 단일 실패 응답의 압축 성공이나 쉬운 두 판의 오류0회를 일반적인 완전 해결로 해석하면 안 된다. Target은 같은 실행에서 두 판 모두 시작했고1526·967점이었다.

`inspect_experiment(experiment_id,section,offset,limit)`를 추가했다. GoalSkills의 현재 episode 결과 저장소에 **원본 결과 전체**를 유지한다. section은 overview/effect/dispatches/predicate, limit은1~4다. 저장되지 않은 ID와 다른 episode의 ID를 거부한다. 원본을 수정하지 않고 각 페이지의 total/next_offset을 반환한다. 모델 문맥에는 필요할 때만 큰 effect를 이 도구의 명시적 조회 참조로 대체한다. 일반 요약으로 영구 폐기하거나 이미지·memory 문자열·token 배열을 자르지 않는다. 실제 저장소 capability와 유효 ID가 있는 경우에만 이 표현을 사용한다. 조회에는 기존 read budget이 적용된다.

실제 두 실험의 공개 반환을 이용한 CPU 재구성에서 기존 표현은예산을 넘었고 새 표현은10301→6801토큰이었다. 실패 요청 자체가 저장된 것은 아니며 raw 길이를 기록된 GPU 오류에 맞춘 재구성이다. `.tools/context-budget-v7/paging-replay.json`에 범위를 명시했다. 모든 이동 객체를4개씩 읽어 원본32개를 정확히 복원하고 원본이 불변인 검사를 포함한다.

버전6의 실제 Memory 두 판은 문맥 초과0회였다. 첫 판 최대 raw11535토큰도 처리됐다. 다만 두 판 점수는0점이며, 둘째 판에는 문맥 오류와 별개인 응답 길이 초과1회가 있었다. 입력이 처리된다고 정책이 게임을 푼 것은 아니다.

버전5 첫 Memory trace에서는 포인터 위치가 없는 상태에서 `buttons:["left"]`만 있는 sequence를 반복했다. 카드 좌표가 없는데 입력 접수 횟수만 늘었고 moves/pairs는0이었다. 포인터가 알려지지 않았으면 native 버튼 프로그램을 광고하지 않고, run_skill의 버튼 프로그램에는 x/y를 요구한다. 직접 runtime 호출도 같은 조건을 검사한다. 이미 위치가 알려진 정상 버튼 프로그램은 유지한다. 개별 객체 선택에는 click(x,y)를 안내하고, hold가 반복 클릭과 다름을 명시했다.

버전7은 이 계약과 페이징을 함께 검사했으며 Memory 문맥 오류0회·점수0·0이었다. main이 짧은 실험을 반복하며 기존 클릭 제어기를 충분히 이어가지 못했다. 후속 버전8에서는 정체 후 main의 새 run_skill 선택을 제외하고 직접 입력 또는 명시적 skill 위임을 요구한다. skill의 실험 기능은 유지한다. 포인터가 현재 공개 상태에서 선택 불가능한 객체 위에 있으면 좌표 없는 버튼 프로그램을 허용하지 않는다. 게임 ID나 native 정답으로 행동을 선택하지 않는다. 기존 자동 제어기는 유지한다.

130개 검사가 통과했다. 기존 다음-관측 pointer 검사에서 초기·다음 관측이 모두frame4였던 fixture를 초기frame0→다음frame4로 바로잡아, 실제 grid 진행과 같은 조건에서 신선한 좌표를 확인한다. 현재 게시 버전8의 source는 `.tools/context-budget-v9/deploy`, 이전 버전7의 원본 trace는 `.tools/context-budget-v8/output-v7`에 보존했다. 모든 실제 완료 실행에서 adapter digest가 기존944와 같았고 optimizer/PPO는 생성되지 않았다. 최종 성능은 버전8의 완료 결과로 판단한다.
