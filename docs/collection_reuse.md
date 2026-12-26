# 수집 비용 절감과 기존 기록 재사용

최근 두 Kaggle 실행의 저장 로그28개(약294MB)를 회수해 CPU에서 분석했다. 새 GPU 실행·모델 학습은 시작하지 않았다. 기존 정책1110/1111과32판 평가 결과는 보존한다. 이번 변경의 게임 성능은 아직 재평가하지 않았다.

## 추출한 정보

| 출력 | 확인된 수량과 의미 |
|---|---|
| SFT 학습 | 282→284개. 기존 정답을 모두 보존하고 Memory의 대응 반복 검증 정답2개 추가 |
| 검증 | 기존85개 내용 그대로 보존. 학습/검증 문맥·시드 분리 확인 |
| 선택지 우열 | 고유81쌍, 원 비교105건의 근거를 함께 보존. 문맥은14개여서81개 독립 상태는 아님 |
| 실제 점수·상태 변화 | 167건. 정확한 자동 제어기 요청 문맥이 없어 진단 자료로 보존 |
| 충돌 | 기존 Maze root 정답과 다른 교정1건 격리. 기존 정답 유지 |
| 제외 | 검증 시드의 분기6개와 평가 시드 전체 |

우열은 동일 suffix seed의 두 반복 **모두**에서 native return이 높고 prefix 검증이 성공한 경우만 인정한다. 비용 차이만으로 정답을 만들지 않는다. 강제 후보와 실제 정책 후보 모두 SFT/우열 자료로 검토하지만 과거 자료를 새 PPO 표본으로 바꾸지 않는다. 우열 자료는 별도 출력이며 현재 학습기는 이 자료를 DPO 등의 목적 함수로 자동 학습하지 않는다.

기존 성공 시연을 재추출한109개 후보 대부분은 이미282개에 들어 있었다. 중복을 추가 정답으로 세지 않았다. 기존 보고서의 성공 후보 경로76개는 교사의 request를 저장하지 않아 후속 시연으로 복원할 수 없었다. 실제 물리 입력의 점수 변화도 상당수가 LLM 호출 없이 기존 자동 제어기에서 나와, 직전 모델의 오래된 화면에 새 좌표를 정답으로 붙이지 않았다.

Target 시작 키 정답은 **2개**, 클릭 정답은 main36개·skill12개였다. `sampling-plan.json`에 게임·역할·행동 종류별 표집 가중치를 제안했다. 가중치는 최대4로 제한했으며 이번 모델에는 적용하지 않았다. 정답 반복 표집이 새 문맥 확보를 대신하지는 않는다.

## 수집기 변경

- SFT 후보는 기본4개이며 공개 객체·OCR·조작 설명을 사용한다. SFT 대안 생성을 위해 별도로 모델을 호출하던2회를 없앴다. 실제 정책 궤적 생성의 모델 호출은 별개다.
- 기준 행동은 두 번 실행한다. 대안의 첫 대응 반복이 기준보다 좋지 않으면 두 번째 실행을 생략한다. 최종 root 정답에는 여전히 두 번 모두의 개선이 필요하다. 이 선별은 SFT 전용이며 PPO의 MC 추정에는 적용하지 않는다.
- 가장 좋은 강제 후보가 없어도 native return .05 이상의 공개 교사 후속 시연을 저장한다. 개별 호출의 인과 기여를 입증한 것으로 취급하지 않는다.
- 검증된 후속 실행과 교사의 실제 request·response를 gzip 캐시에 원자적으로 저장한다. 기록 prefix·후보·후속 seed·시간창·입력 조건·weights/runtime/code/perception/platform 식별자가 바뀌면 재사용하지 않는다. 손상·미검증 결과도 사용하지 않는다.
- 자동 제어기의 실제 입력 시점에는 공개 이미지와 held input·실행 프로그램·행동·전후 판독값을 저장한다. 이미지는 SHA별로 한 번 보관한다. 존재하지 않았던 모델 호출이나 log probability는 만들지 않는다.
- prefix 불일치 재시도 시 공개 교사 상태를 초기화한다. 앞선 실패 시도의 기억·호출 목록이 다음 시도에 섞이지 않는다.
- 검증된 재사용 Dataset이 품질 문턱을 통과하면 시연·교정 수집 단계를 생략한다.

저장된 실제 SFT 분기14곳을 재계산하면 후속 실행은 **168→130회(-22.6%)**, 원래 root 승자 판정은14/14곳 같았다. 기록된 후속 wall time 합계는5724→4724초(-17.5%)다. 이는 과거 실행 결과에 대한 계산이며 새 GPU 전체 실행 시간의 실측 속도 향상은 아니다. 후보를4개로 줄이는 효과까지 합산한 배수를 주장하지 않는다.

실제 로컬 Chromium의 scripted skip actor/공개 교사 검사에서는 후보4개·후속8회로 고유 SFT8개(root1개)를 얻었다. 같은 기록 재추출은 **106.4→1.28초**, 두 번째 실제 후속 실행0회·캐시8회 적중이었다. 첫 수집이 항상 빨라진다는 뜻은 아니다. 별도 공개 교사 검사에서 자동 제어기 관측8장과 점수 증가7건을 저장했다. 이 검사는 Qwen 성능 평가가 아니다. 관련88개 테스트와 ZIP·Dataset SHA 검증을 통과했다.

## 파일과 실행

최종 자료는 `.tools/mined-records-v6/`, 업로드용 ZIP은 `.tools/mined-records-v6/upload/record-reuse.zip`(18,841,087바이트)이다. `record-reuse-manifest.json`이 train/validation·우열·문맥·진단·표집 계획의 SHA를 고정한다. `upload/package.json`이 manifest와 ZIP의 SHA를 제공한다. 생성물은 Git에서 제외한다.

```powershell
# 저장된 학습 로그만 회수. GPU 실행을 만들지 않는다.
.tools/kaggle-cli/venv/Scripts/python.exe -m scripts.fetch_grounded_records --out .tools/record-reuse-v1

# CPU 분석·교정/우열 추출·ZIP 생성. 출력은 새 폴더로 지정한다.
.tools/lora-compat/venv/Scripts/python.exe -m scripts.mine_grounded_records --out .tools/mined-records-next

# 업로드용 노트북 생성만 수행. 실제 GPU 제출/학습은 하지 않는다.
.tools/lora-compat/venv/Scripts/python.exe -m scripts.prepare_grounded_experiment --out .tools/reuse-next --max-hours 3 --reuse-manifest .tools/mined-records-v6/record-reuse-manifest.json
```

현재 준비한 노트북은 `.tools/efficient-reuse-v2/deploy/grounded-learning.ipynb`와 `kaggle/grounded_learning_pipeline.ipynb`다. 연결된 Input에서 해시가 일치하는 `record-reuse-manifest.json` 또는 `record-reuse.zip`을 찾고 모든 파일을 검사한다. 준비된 ZIP이 없으면 중단하며, 조용히 새 자료 수집으로 전환하지 않는다. 기존 노트북의 초기 정책944·reference258 및 비교 구성은 유지한다. 이번 작업에서는 이 노트북을 Kaggle에 제출하지 않았다.

이미 저장된 정책 궤적에서 공개 교사 분기만 추가 생성하려면 `scripts/collect_from_records.py --help`를 사용한다. factual SHA·runtime 파일 검증과 명시된 학습 시드를 요구하며 **LLM 추론 없이 CPU**로 기록된 응답을 재생한다. 브라우저·폰트·runtime 차이로 픽셀이나 요청 문맥이 달라지면 거부한다. 이 CPU 경로로 Linux 원본을 다른 OS에서 성공적으로 재생했다고 주장하지 않는다. 새로운 모델 정책 자체의 평가·PPO 경험 수집은 별도 실행이 필요하다.
