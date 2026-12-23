# 본학습 train/검증/대회 목표 분포 점검

현재142881행 본학습과1024행 고정검증셋 전체의실제JSONL/계보와
캐시된정답토큰수를읽기전용으로집계했다.
원시집계 runs/data-distribution-audit-v1/audit.json.
캐시의messages/images와원본은각split의처음/중간/마지막5행으로순서를추가확인했다.
실행중본학습dataset/config/cache/manifest/optimizer는변경하지않았다.

## 혼합 비중은 일치하지 않음

아래는정답토큰비율이며, 평균eval_loss의정확한항목별기여도와같지는않다.

| 목적 | train | validation |
|---|---:|---:|
| native policy |60.58%|38.95%|
| native inverse |6.13%|12.63%|
| GUI policy |28.45%|48.42%|
| 보조QA/코드/분류등 |4.85%|0%|

대화행비율도다르다.
train native policy35479(24.83%)/inverse4550(3.18%)/GUI88107(61.66%)/aux14745(10.32%).
validation policy384(37.5%)/inverse128(12.5%)/GUI512(50%).
GUItrain88107은고유29369대화를3회명시적으로반복한것이다.
train은1~8개assistant응답을가진trajectory대화이며검증1024개는모두1개응답이다.
시스템프롬프트문구도native train/validation이완전히같지않다.

검증은IID분할이아니다. Atari6/BabyAI4/Procgen2게임을의도적으로train에서뺐다.
GUI도train36family/validation19family가서로겹치지않는다.
SmallWorlds는같은환경의다른source split/episode다.
활성export ID기준episode/image overlap은0이었다.
새near-duplicate시각검사나원본전체이미지SHA재감사를수행한것은아니다.
검증inverse128개는모두SmallWorlds인데train inverse4550행중3856행은CoinRun이다.

## 대회 목표와 행동·관측 분포가 다름

정답토큰66.71%는native_step을출력하는native환경policy/inverse다.
native_step은공개GGA의11개실행도구에없다.
이는원래환경ID를보존한전이학습자료이며곧바로브라우저행동시연이아니다.
BabyAI기호관측은전체정답토큰21.01%, Atari는35.47%, Procgen3.98%다.
BabyAI가전체자료의대부분이라고주장하면안된다.

한epoch의정답응답집계:
native_step194239, click87333, move735, press_key39, 기타QA/JSON14745.
GGA형식hold_keys/sequence/key_down/key_up/drag/scroll/wait/skip정답은0개다.
원생환경의행동과BrowserGym텍스트보조에는다른조작이있지만동일GGA실행계약은아니다.
GUI행동중99.12%는click이고고유press_key13개가3회replay된다.
GUI는480x630의단일화면이며held/program/추론지연은알려지지않았다.
공개GGA는640x640/1600x900/1600x1000화면과실시간키유지·마우스·복합조작을포함한다.
공개하네스기본10분에비해현재45초실제플레이평가는짧은진단이다.

다운로드된games.json에는public4게임만있다.
비공개test의게임목록/샘플링가중치는현재자료에서알수없다.
KaggleData페이지본문은이번브라우징에서읽을수없었으므로test분포의추가확인은하지못했다.
train과비공개test분포가맞춰졌다고주장할근거가없다.

## GUI 정답 모호성

train의고유화면/동일목표입력2999개중2039개에서서로다른행동정답이있다.
validation은323개고유입력중122개다.
이는라벨문자열충돌을뜻하며전부잘못된행동이라는뜻은아니다.
같은버튼안의다른유효좌표나여러합리적다음행동이있을수있다.
단일정답토큰CE는이차이를실제게임실패와구분하지못한다.
추가SFT의GUIanchor552개는이런입력충돌을제외했지만,
현재실행중인원래main dataset에는그필터가반영되지않았다.

## 검증 loss 해석과 다음 평가 기준

고정된외부OOD검증에서loss0.2042(step500)->0.2712(step9500)상승은실제일반화악화신호다.
분포차이가처음부터고정되어있으므로분포차이만으로시간에따른상승을설명했다고주장하지않는다.
다만현재IID검증및목적별loss/action정확도가없어서
암기과적합/전이실패/과신/라벨모호성영향을분리한확정진단은아니다.
이검증loss를대회test점수로해석하지않는다.

필요한분리:
1. 아직학습하지않은episode/seed의동일과제분포IID검증.
2. 현재held-out게임/task-family의OOD검증.
3. 공개GGA와같은인터페이스/해상도/실시간제약을가진독립게임실행평가.
이미2epoch학습한train행을새검증으로옮겨IID라고부르면누출이된다.
정책최종학습은실제GGA도구로실행/결과검증된시연을중심으로설계하고,
native/역동역학/QA는목적과비중을분리해서평가해야한다.
학습량만늘리기전에위평가기준과데이터정렬을먼저고쳐야한다.
