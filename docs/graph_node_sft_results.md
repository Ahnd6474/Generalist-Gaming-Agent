# 교정·노드 SFT 첫 실행 결과

checkpoint-2500에서552개 대화(고유관측72개, 실제실패교정22행포함)를
LoRA16/alpha32, LR1e-5, batch1×accum8로1epoch(69updates) 추가학습했다.
정답은JSON토큰cross entropy이며좌표회귀loss를추가한실험이아니다.
학습loss평균0.38817017, 검증1024개loss0.20553413, token정확도0.92889108.
원래72h본학습은계속실행했고관련코드/manifest SHA불변을확인했다.

| 단일 행동 평가, 각2시드 | SFT전 | SFT후 |
|---|---|---|
| OffLine | 46,46 | 46,46 |
| Asteroid Capitalist | 시작0/2 | 시작0/2 |
| Blarglike | 시작0/2 | 시작2/2, 점수0,0 |
| CaveBots | 생존41초,41초 | 생존41초,41초 |

공개4게임의prior router그래프비교는각1시드다.
OffLine46유지, Asteroid시작실패유지, Blarglike시작성공유지(raw1->0,
normalized는양쪽0), CaveBots39초유지였다.
Asteroid는화면이정상로드되었으며실제PLAY버튼밖(640,545)을반복클릭했다.
공개게임실패를SFT정답으로변환하거나라우터학습에넣지않았다.

| 외부2048검증2시드 | 원시점수 | episode평균추론지연 |
|---|---|---|
| SFT전+기존라우터 | 0,0 | 5.29초 |
| SFT후+기존라우터 | 8,0 | 5.06초 |
| SFT후+초기라우터 | 8,16 | 4.96초 |
| SFT후+추가학습라우터 | 16,12 | 5.05초 |

라우터는학습시드20261700~20261705에서6회추가업데이트(6->12)했고
가중치변경을확인했다. 학습점수는0,8,0,8,8,4였다.
그러나검증중모든설정이planned경로만선택했다(각18/18, 행동당2calls).
따라서점수가달라도상황별경로선택학습의인과효과를입증한것은아니다.
실시간관측의시간/지연이변하며한시드의초기화면hash도before/after에서달랐다.
SFT효과의제한적인징후는있지만두시드·한게임만으로일반화를주장할수없다.
모든평가는같은A6000 GPU1에서NF4/45초로실행했다.
본학습과GPU를공유했으므로지연비교는별도격리벤치마크가아니다.
공식Kaggle점수가아니다.

평가32회와라우터학습6회, 총38회실제브라우저플레이가완료됐다.
학습중perceive노드가3x3등잘못된보드설명을늘어놓다128tokens에서
JSON미완성으로끝난1회는안전한skip으로처리했다.
API수락거절33회는에피소드종료뒤도착한마지막입력이며오류사유는
모두episode is stopped였다. 새로운CUDA오류는없었다.
학습정답은모두노드한도안이다(최대perceive93/plan37/review43/action17tokens).
따라서문제는정답길이초과가아니라실제생성의정확성/종료실패다.

checkpoint:
runs/graph-node-sft-v1/sft/v0-20261210-094038/checkpoint-69
adapter SHA256:
bb7b396d7769366ef15bf71ae711f07addea95277fb8184986075971ba09e196
496tensor/32,464,896원소finite검증통과.

통합집계는runs/graph-node-sft-v1/summary.json.
원시화면·요청·응답·행동·점수·라우팅확률과요약은evaluation-v2에있다.
router-initial/prior/adapted.json과router-config.json을함께보존했다.
상태data/state/graph_node_sft.json과runs/graph-node-sft-v1/state.json은complete다.
최초evaluation폴더는bitsandbytes없는환경의게임0회초기화실패진단이다.
평가환경을격리복구했고기존SFT/본학습환경은변경하지않았다.

다음개선의근거는범용클릭좌표교정자료부족, 보드인식정확성,
동일경로에고정된라우터다. 이번작업은추가69updates와재평가까지이며,
관측된작은점수상승을범용게임능력또는라우팅최적화완료로표시하지않는다.
