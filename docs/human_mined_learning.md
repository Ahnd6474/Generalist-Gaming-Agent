# 사람 기록 분석으로 만든 학습 묶음

2026-12-26. 기존 10게임·12개 사람 녹화에서 행동 정답과 화면 판독 정답을 생성했다. 이 문서의 `human_play/sft/mined-learning-v2/`는 입력·형식 검사 묶음의 기록이다. **후속 의미 선별 자료는 [사람 기록 정제](human_data_curation.md)의 `curated-learning-v3`를 사용한다.** v1은 시간 문맥 검사에서 문제를 찾아 보존한 내부 초안이며 학습에 사용하지 않는다. 원본·기존 변환·실행 중인 Kaggle 학습은 변경하지 않았다.

## 실제 구성

| 자료 | 학습 | 검증 | 정답 출처 |
|---|---:|---:|---|
| main 행동·과거 입력 문맥 | 2,842 | 207 | 실제 사람이 입력한 키·마우스 상태 전환 |
| perceive·critic 화면 판독 | 502 | 62 | 저장 화면의 기존 OCR 자동 주석 |
| 합계 | 3,344 | 269 | 출처별로 분리 |

행동 후보는 게임당 최대512개·상황당 최대8개로 표집한3,130행이다. 불확실한 episode 경계76행, episode 끝을 넘는 동작2행, 정지·로딩 상태3행을 제외했다. 사건 수를 늘리기 위해 일반 마우스 이동·자동 반복 키 입력을 무제한 복제하지 않았다. 실패·불명 판도 포함한 행동 복제 자료이며 성공 행동만 선별한 자료가 아니다.

행동 자료는 학습·검증을 합쳐 sequence2,743개·move299개·scroll7개다. 실제 입력 해제가 관측된 프로그램은2,627개이며, 과거 행동 문맥이 붙은 행은2,857개다. 같은 episode·활동 구간 안에서 현재 관측 시점보다 먼저 완료된 입력만 최대2개 제공한다. 과거 화면은 기존8초·1초 문맥을 유지한다. 구형 기록의 캡처 시작/완료 시간 차이가 있을 때는 더 이른 시각을 사용해 아직 완료되지 않은 조작 정답이 문맥에 들어가지 않게 했다.

화면 판독 자료는 perceive464개·critic100개로 구성된다(학습·검증 합계). 신뢰도0.97 이상 OCR의 글자와 **글자 영역**을 perceive의 `return.result.summary`로 만든다. 글자 영역이 버튼 전체 영역이라는 주장은 하지 않는다. critic은 현재 화면에 명시된 시작·정지·로딩·승리·패배·종료 문구를 판독한다. 과거 행동의 우열이나 인과관계를 정답으로 만들지 않는다. Memory의 You Win 화면과 Hextris의 GAME OVER 화면은 원본 이미지도 직접 확인했다.

## 게임별 행동 학습 수

| 게임 | 학습 행 |
|---|---:|
| Memory | 481 |
| Pong | 448 |
| Target | 436 |
| Mines | 342 |
| Hextris | 350 |
| Pixel Hop | 205 |
| Tower | 182 |
| Diegeist | 151 |
| Phaser Platformer | 147 |
| Off Line | 100 |

검증은 Tower 녹화 `20261226T041704-8323524e56` 전체를 분리했다. 나머지 게임은 녹화 한 개뿐이므로 같은 게임의 독립 사람 시연 검증이 없다. 모든 파생 자료는 원본 녹화의 split을 따르고, 동일 이미지 파일 해시가 학습·검증에 동시에 들어가는지도 검사한다. 이 검증 결과를10게임 전체의 일반화 성능으로 해석하지 않는다.

## 학습 연결

`actor/manifest.json`은 기존 `gga-human-observed-sft-v1`을 유지해 `load_human()`으로 읽을 수 있다. `auxiliary/manifest.json`은 별도의 `gga-human-screen-aux-sft-v1`이며 OCR 자동 주석에 명시적으로 동의한 loader에서만 읽는다. 각 폴더에 `train.jsonl`, `validation.jsonl`, `images/`, 파일 SHA manifest가 있다.

```python
from human_mined_data import load_mined

actor, actor_manifest = load_mined(
    bundle / "actor", allow_human_observed_inputs=True,
)
auxiliary, auxiliary_manifest = load_mined(
    bundle / "auxiliary", allow_ocr_supervision=True,
)
actor_validation, _ = load_mined(
    bundle / "actor", split="validation", allow_human_observed_inputs=True,
)
```

기존 하네스의 `request_from_row()`와 정답 문법 검사를 사용한다. main은 실제 입력 요청, perceive·critic은 현재 하네스가 허용하는 summary 반환 형식이다. 사람 행동 CE와 OCR CE를 별도로 집계하고, 처음에는 OCR의 손실 가중치0.25를 시도할 수 있다. 이 가중치는 아직 실험한 최적값이 아니다. 기존37게임 시연·모델 교정 자료와 합칠 때는 원본 녹화 split과 출처를 유지한다.

로컬 Qwen tokenizer로 가장 긴 정답은433토큰,95백분위는124토큰이다. **출력 상한은512토큰**으로 두고192토큰 설정을 그대로 사용하지 않는다. 토큰이 긴 drag/sequence를 중간에서 잘라 임의의 입력 프로그램으로 만들지 않는다. 데이터의 과거 입력 문맥은 현재 하네스가 받는 `recent_requests_not_confirmed_execution`에 넣고 native 실행 성공을 주장하지 않는다.

`native_event_verified=false`, `ppo_eligible=false`를 유지한다. OCR 반환은 `human_observed_input=false`, `ocr_supervision=true`다. 사람이 도구를 호출했다는 정답을 만들지 않았으며, 이번 묶음만으로 main의 도구 선택·호출 전략을 학습했다고 볼 수 없다. 실제 결과 검증이 없는 행동 전후 색인은 원본 폴더의 `analysis-only-*`로 보관하고 학습용 ZIP에서 제외했다.

## 재생성과 확인

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m human_play.mine_learning
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.check_human_mined_learning
.tools/lora-compat/venv/Scripts/python.exe -X utf8 -m scripts.package_human_mined_learning
```

이미 있는 출력은 덮어쓰지 않는다. 재생성하려면 새 `--out`을 지정한다. 입력 의미와 원본 해시가 같은 후보 묶음은 `.tools/human-mined-learning-v1/candidates/`에서 재사용한다. 실제 입력 변환기나 원본이 달라지면 새 `--candidates`를 지정해야 한다.

- [생성기](../human_play/mine_learning.py), [명시적 loader](../kaggle/human_mined_data.py)
- [전체 자료 검사](../scripts/check_human_mined_learning.py), [ZIP·미리보기 생성](../scripts/package_human_mined_learning.py)
- `build-report.json`: 자료 수·제외 사유·원본 보존 확인
- `preflight.json`: 파일 해시·문법·시간 문맥·녹화 split·동일 이미지 중복·출력 토큰 검사
- `preview.html`: 실제 원본 화면과 정답 JSON 미리보기
- `package-receipt.json`: 최종 ZIP 바이트·SHA·CRC 검사

관련 단위 검사는23개다. 전체 실제 자료의 검사 결과는 `preflight.json`을 기준으로 확인한다. 이미지·정답 형식 검사와 원본 metadata SHA 확인은 게임 native 재생·성공 검증이나 모델 성능 평가를 대신하지 않는다. 이번 작업에서는 새 학습·업로드를 시작하지 않았다.

최종 전체 검사에서 오류0건·학습/검증 동일 이미지 해시 중복0건을 확인했다. ZIP은 **473,332,019바이트(약473MB)**이며 CRC 검사를 통과했다. SHA256은 `277a17b790c7d541669b928d99a09c6f4d58fe0ec684ba6777e85940f5ee1eb6`이다. `preview.html`에서 실제 화면·정답 JSON을 함께 볼 수 있다.
