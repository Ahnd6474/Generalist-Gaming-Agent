# 게임별 사람 조작·결과 SFT 자료

`human_play/sft/game-outcomes-v4/`는 Target을 포함한 사람 녹화 **10게임**을 다시 정제한 자료다. 기존 `curated-learning-v3/actor`의 사람 행동 정답을 교체한다. 기존 자료에 덧붙이면 중복 시연과 해제 편향이 다시 들어가므로 교체해서 사용한다. 원본 녹화·기존 묶음은 보존했고, 이번 작업에서 새 GPU 학습·Kaggle 업로드·실제 재생은 실행하지 않았다.

| 게임 | 학습 | 검증 | 채택한 공개 화면 결과 |
|---|---:|---:|---|
| Target | 256 | 56 | 실제 클릭이 보이는 표적과 겹치고, 다른 클릭 전 명중 수가 정확히 1 증가 |
| Memory | 42 | 10 | 클릭한 카드를 포함한 새 짝이 두 후속 화면에서 맞은 상태로 유지 |
| Mines | 66 | 13 | 좌클릭 후 새 숫자 칸 공개, 폭발·실패 표시 제외; 깃발 자체는 성공 처리하지 않음 |
| Pong | 32 | 11 | 공이 왼쪽 패들 근처에서 왼쪽 이동→오른쪽 이동으로 전환된 구간의 실제 입력 |
| Diegeist | 10 | 1 | 방향키에 맞는 플레이어 이동 또는 반대 방향 배경 이동; 전투·층 완료 시연은 아님 |
| Hextris | 48 | 1 | 화면 중앙의 현재 점수 증가; 최고 점수와 구분, 실제 A/D/S 입력 보존 |
| Phaser platformer | 44 | 14 | 현재 점수 증가와 연결된 실제 조작 구간 |
| Pixel Hop | 39 | 8 | HUD 현재 점수 증가와 연결된 실제 조작 구간 |
| Off Line | 26 | 9 | 플레이 화면이 유지된 상태에서 현재 점수 증가 |
| Tower | 22 | 28 | [기존 v7](tower_burst_data.md)의 배치 지속·웨이브 증가·관측 대기 |
| **합계** | **585** | **151** | **736개 입력 프로그램** |

Target의 학습 후보 257개 중 검증과 동일한 입력 화면을 사용한 1개는 제외했다. 결과 근거가 없는 조작, 초점·정지·크기 변경 경계, 과도하게 긴 응답, 분할 공백에 걸친 구간 등은 `review.jsonl`로 보류한다. 보류는 실패 행동이나 음성 정답이라는 뜻이 아니다. 모든 원본 판을 성공 시연으로 포장하지 않는다.

## 조작과 문맥

클릭 게임은 실제 `pointerdown → 이동 → pointerup`을 하나의 `sequence` 정답으로 유지한다. 별도 해제 행동을 독립 정답으로 늘리지 않는다. 키보드·연속 제어 게임은 관측된 입력 상태의 짧은 연속 구간을 사용하고, 길게 누르는 도중 구간이 끝나면 `terminal_state_persists=true`로 남긴다. 다음 구간에서 원래의 유지 상태로 이어가며 해제를 만들어 넣지 않는다. 전체 게임의 episode나 게임 상태를 구간마다 초기화하지 않는다.

입력에는 게임 설명·실제 조작 설명, 완료된 현재 화면, 이전 화면, 현재 키·버튼·좌표, 같은 시도 안에서 관측한 이전 입력 최대 3개와 과거 OCR을 보존한다. 좌표는 원본 CSS 위치에서 실제 저장 이미지 크기로 변환한다. 시간은 실제 상태 전환을 밀리초로 반올림하되 실행기의 누름 최소 시간 50ms를 적용한다. 따라서 녹화 이벤트를 실행기 입력으로 바꾼 관찰 시연이며, 프레임 단위 동일 재생이나 인과적 최적 행동을 인증한 자료는 아니다.

Memory는 공개된 과거 카드 화면 중 최근 관측을 골라 최대 4개 추가하고, 일반 이전 화면·현재 화면과 합쳐 최대 6개 이미지를 제공한다. 카드 ID나 미래 정답을 모델의 `memory`에 써 넣지 않는다. 과거 화면 선택에 사용한 카드 특징은 감사 메타데이터에만 남긴다. 사람의 노트·도구 사용이 기록되지 않았으므로 노트 쓰기나 sub-agent 호출 정답도 만들지 않았다. 학습·추론의 이미지 개수와 비전 토큰 예산은 동일하게 맞춰야 한다.

기존 녹화기의 capture 단계 `blur` 리스너는 요소의 초점 이동도 기록했다. 누름 직후 10ms 이내의 모호한 blur만 있고, 1.5초 안에 같은 버튼의 실제 up이 있는 짧은 쌍은 원래 down/up을 복원한다. 이 경우 원본 blur ID를 남기고 가중치를 0.5로 낮춘다. 실제 창 이탈인지 확정한 것은 아니며, 나머지 초점 이탈과 up 없는 누름은 보류한다. 기존 녹화 파일은 수정하지 않는다.

## 게임별 검증 분리

`by-game/<game>/train.jsonl`과 `validation.jsonl`에 게임별 자료를 분리했다. 이것은 통합 actor 자료의 조회용 사본이며, 이미지 상대 경로는 `actor/`를 기준으로 해석한다. 통합 학습은 `actor/train.jsonl`, 게임별 고정 loss는 `actor/validation.jsonl`을 game으로 묶어 사용한다.

Tower는 서로 다른 녹화를 학습·검증으로 나눴다. 나머지 9게임은 녹화가 하나씩이다. 여러 유효 시도가 있으면 뒤쪽 시도 전체를 검증으로 보류한다. Pong·Diegeist처럼 유효 시도가 하나면 시간 블록으로 나누되, 마지막 학습 결과와 가장 이른 검증 문맥 사이에 12초를 비운다. 검증 조작은 그보다 2초 뒤부터 시작한다. 부분 구간이나 미래 결과가 양쪽을 넘지 않게 검사한다.

동일 이미지 해시의 학습·검증 중복은 0개다. 다만 같은 플레이어·스타일·이어지는 게임 상태라는 한계는 남는다. 특히 이 원본들은 앞선 정책1731 학습에 일부 사용됐다. 새로 독립된 정책 일반화 벤치마크나 공식 점수로 보고하면 안 된다. Hextris·Diegeist는 검증이 각각 1개여서 게임 성능 판단에 부족하다. 별도 녹화/새 시드 실제 플레이가 필요하다.

## 로더와 가중치

전용 로더는 `kaggle/game_unit_data.py`다. 명시적 관찰 시연 허용, manifest·파일 해시, 게임별 양쪽 split, 입력 상태·분할·미래 정보 검사를 거친다.

```python
from pathlib import Path
from game_unit_data import load_game_units

records, manifest = load_game_units(
    Path('/kaggle/input/your-dataset/actor'),
    allow_human_observed_inputs=True,
)
train_rows = records['train']
validation_rows = records['validation']
```

반환하는 `source_weight`는 일반 관찰 조작 1.0, 모호한 즉시 초점 이동 복원·Diegeist 국소 이동 0.5, Tower 관측 대기 0.25다. **학습기가 이 값을 실제 CE loss에 곱해야 한다.** 단순히 이전 로더로 바꾸거나 JSON 필드만 추가하면 적용되지 않는다. 응답 토큰만으로 행별 평균 CE를 구하고 `sum(weight * row_ce) / sum(weight)`로 계산한다. 게임별 균형 표집과 가중치를 중복 노출 증가로 대체하지 않는다. 기존 Tower의 무조건 3배 복습도 그대로 적용하지 않는다.

기존 37게임 native 시연 2,940행과 OCR·상대방 보조 자료는 별도 소스로 유지한다. 이번 것은 사람 actor 교체 자료이며, 이 자료만 사용하면 사람 녹화가 있는 10게임만 학습한다. 숨은 게임 상태·모델의 sampling 확률을 기록한 PPO 경험이 아니므로 `native_event_verified=false`, `ppo_eligible=false`를 유지한다.

## 파일과 재검사

- `game-outcomes-v4.zip`: 입력 화면·감사용 결과 화면·학습/검증·판독/분할 근거·원본 메타데이터·도구 코드. 원본 전체 영상과 전체 이미지, 모델, 게임 runtime, OCR 환경은 포함하지 않는다.
- `review.html`: 채택된 조작의 전후 화면과 실제 결과 근거.
- `actor/manifest.json`: SFT 행·이미지와 원본 메타데이터의 SHA256.
- `units.jsonl`, `review.jsonl`, `audit/`: 결과 판독·보류 사유·분할 근거. **학습 프롬프트에 이 파일을 통째로 넣지 않는다.**
- `preflight.json`: 원본 입력 재구성·문맥 시각·분할·토큰 검사 결과.
- `bundle-manifest.json`: ZIP의 파일별 해시. 별도 `.tools/package-game-outcomes-v4.json`에는 ZIP 크기·SHA·CRC 검사 결과를 기록한다.

원본·`human_play/annotations`·기존 runtime·로컬 OCR 환경이 있는 이 저장소에서 새 경로로 재생성한다. 이 코드의 판독 좌표·색상은 검토한 2880×1530 녹화에 맞춘 것으로, 다른 해상도·UI에 자동 일반화하지 않는다. 숫자 판독기는 공개 OCR의 일부를 보류해 확인했으며, 이 판독기 검사는 정책 검증과 별개다. 읽을 수 없는 수치를 0으로 바꾸지 않는다. 점수 증가와 행동 구간의 연관성은 반사실적 인과 기여도와 구분한다.

```powershell
python -m human_play.game_units --out human_play/sft/game-outcomes-next
python scripts/check_game_units.py human_play/sft/game-outcomes-next --tokenizer <local-processor>
python scripts/package_game_units.py human_play/sft/game-outcomes-next
```

관련 단위 검사는 `tests.test_game_units`, `tests.test_game_unit_loader`, `tests.test_tower_bursts`, `tests.test_human_mined_learning`, `tests.test_human_curation`이다. 실제 게임 성능 개선과 loss 변화는 이 새 자료로 학습한 뒤 같은 조건의 플레이로 별도 비교해야 한다.
