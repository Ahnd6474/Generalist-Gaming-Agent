# UI 교정과 독립 게임 학습 준비

코드 교정과 CPU 브라우저 검증, 성공 시연 수집, 전체 게임 학습 자료 패키징을 완료했다. **GPU SFT/PPO와 학습 모델의 성능 평가는 실행하지 않았다.**

## 사용 파일

- [전체 게임 SFT·평가 노트북](../kaggle/ui_expansion_learning.ipynb)
- 학습 자료 ZIP: `.tools/ui-expansion-training-v1.zip`
- 풀린 자료: `.tools/ui-expansion-training-v1/`
- [게임·행 수·검증 결과](../.tools/ui-expansion-training-v1/coverage.json)
- [채택·제외한 시연 전체 감사](../.tools/ui-expansion-training-v1/audit/episodes.json)
- [브라우저·리셋·시작 입력 검사](../.tools/ui-expansion-browser-v2/report.json)
- [교정 후 실제 화면 갤러리](../.tools/diversity-ui-audit-v3/index.html)
- [전체 ZIP·학습 정답 검증](../.tools/ui-expansion-training-v1-verification.json)

ZIP 크기는133,367,798바이트이고 SHA256은 `a817cf4e10e179ad14e344bc121fc3c26be690c7a5a42650d88b11aca22bba5e`다. 관련 테스트57개, bundle4,650개 파일 해시, train/validation 총3,712개 정답의 응답 형식·이미지 경로, 문맥/시드 분리, runtime 사전 검사, ZIP CRC와 내부 해시, 노트북의 폴더/ZIP 읽기를 통과했다. 실제 모델 tokenizer로 문맥 길이를 재계산하거나 GPU 역전파를 실행한 검사는 아니다.

노트북은 ZIP과 펼친 폴더 양쪽을 지원한다. Input의 새 bundle을 찾으면 그 안의 runtime·데이터·확장 설정을 사용한다. 여러 후보가 연결됐으면 `BUNDLE_INPUT`으로 정확한 ZIP/폴더를 지정한다. 기존 기본 노트북의15종 설정을 그대로 사용하는 경로와 구분한다.

Internet OFF / RTX Pro 6000, 로컬 **Qwen3-VL-4B-Thinking**을 사용한다. 의존성 wheel·브라우저·모델은 기존처럼 별도 Input으로 연결한다. 정책1110에서 이어가려면 실제 동일 모델의 adapter 경로를 `INITIAL_CHECKPOINT`에 지정한다. 없으면 fresh/base SFT이며, 기존 정책을 이어받았다고 표시하지 않는다. 기본 단계는 전체 게임을 함께 섞는 `sft_eval`이고 PPO는 켜지 않는다.

## 교정 내용과 실제 확인

| 문제 | 적용 | 확인 |
|---|---|---|
| `find_ui`의 테두리 의존 | 유일한 정확 일치 OCR이 신뢰도0.85 이상이면 테두리 없이 반환. 중복 정확 일치는 테두리 유무와 관계없이 모호함 유지. 반환에 선택 근거·전이 검증 필요를 표시 | 같은36게임·42개 텍스트 버튼에서 정답 위치 반환6→40, 잘못된 단일 반환0→0 |
| Painter 화면 잘림 | 기존v2와 좌표 정답은 보존하고 별도v3를1280×720으로 등록. 새 bundle에서v2를v3로 교체하고 정답 재수집 | 캔버스 가시 비율43.6%→100%, 서로 다른 셀·팔레트 선택으로3색 그리기 성공 |
| Tower 시작 준비 | Tower에 한해 클릭 가능한 Start Game 버튼을 연속 확인하고 최소4프레임 렌더 후 첫 관측 전달. 최대80프레임 내 준비되지 않으면 오류로 중단 | 자동 시작 입력0회. 수정된 `find_ui` 좌표를 클릭해 실제 `playing` 상태 진입. 같은 시드 재검사도 통과 |

UI 비교는 기존800×900의 기본 화면을 사용했다. 게임당 최대3개, 완전히 보이며 활성화된 짧은 DOM 텍스트 버튼이 분모다. **Canvas 버튼·아이콘·모델의 선택 능력·실제 게임 점수는 이 수치로 평가하지 않았다.** 남은2개는 미검출1개·모호함1개다. 단일 텍스트의 위치를 찾았다는 사실만으로 그 글자가 상호작용 가능하다고 보장하지 않으며, 요청 문맥과 입력 후 변화를 함께 확인해야 한다.

Tower 대기를 다른 자동 시작 게임에 적용하지 않는다. 기존 게임 자산과 원격 실행 소스는 수정하지 않았고, 환경 준비 코드만 새 runtime에 포함했다. 새 bundle에는 이전 Painter v2 이미지·정답·실행 환경을 포함하지 않아 화면 크기가 다른 좌표를 섞지 않는다.

## Diegeist·Phaser 통합

| 게임 | 판독 지표·종료 | 이번 시연 채택 기준 | 학습/검증 성공 궤적 | 채택 SFT/검증 행 |
|---|---|---|---|---|
| `independent_diegeist_v1` | 원래 run의 처치 수, HP·층·phase, 사망/승리 종료 | 실제 던전에 진입해 적2마리 이상 처치 후 생존 |3 / 2 |105 / 91 |
| `independent_phaser_platformer_v1` | 원래 점수·별 수, 원래 게임오버 | 별3개(150점) 이상·생존·실제 이동 입력5회 이상·관측된 수평 이동80px 이상 |3 / 2 |144 / 94 |
| `diverse_pixel_painter_v3` | 원래 미션의 사용 색 수 | 서로 다른3색을 그린 후 실제 판독3 이상 |3 / 2 |16 / 10 |

이는 **성공한 부분 과제 시연**이며 Diegeist 전체10층 클리어나 Phaser 전체 별 수집 완료를 뜻하지 않는다. 같은 시드의 반복 실행에서 두 독립 게임 모두 최종 화면 차이0, native 판독 결과 동일을 확인했고, 다른 시드에서는 실제 화면이 달라졌다. 네 환경의 실행·리셋·화면 크기 검사는4/4 통과했다. 페이지 오류와 외부 요청은 없었다.

Phaser는 초기 별이 카메라 위에 있어서 너무 이른 화면만 비교하면 시드 차이가 보이지 않는다. 검사는 별이 낙하해 화면에 들어온 뒤 비교했다. 또한 정지 상태에서도 별이 플레이어에게 떨어질 수 있으므로 점수만으로는 좋은 조작 시연이라고 판단하지 않는다. 별 수와 생존 외에 실제 입력·관측 이동을 추가로 요구한다.

교사는 공개된 화면·텍스트·렌더링된 DOM 기하만 사용한다. Diegeist 객체 구분에는 고정된 소스의 **정적인 스프라이트 그림**을 독립 페이지에서 렌더링한 템플릿을 썼다. 살아 있는 게임의 맵·적 위치·RNG·점수를 교사에게 주지 않았다. Phaser의 WebGL canvas readback은 비어 있을 수 있어 배우에게 제공되는 실제 스크린샷을 사용한다. native 지표는 결과 검증에만 쓰며 배우 요청에 포함하지 않는다. 이 자료는 스크립트 교사 SFT용이고 PPO의 on-policy 샘플로 표시하지 않는다.

게임 동작·물리·적·점수 규칙을 성공하기 쉽게 바꾸지 않았다. Diegeist는 원래 오디오 모듈을 받지 않고 무음 stub으로 빌드했으며 GPL3 원문·대응 소스를 포함했다. Phaser는 기존 번들에 RNG 시드와 읽기 전용 판독 함수를 추가했고 렌더러·물리는 유지했다. MIT 원문과 그래픽CC-BY3.0의 upstream 출처 표기를 보존했다. `package.json`의ISC와 LICENSE/README의MIT 표기 불일치도 출처 기록에 명시했다.

## 전체 학습 묶음

**실행38종·학습37종·SFT2,940행·검증772행(16종)**이다. Cavebots는 계속 평가 전용이다. 기존35종 중 Painter만 새 버전으로 교체하고, 두 독립 게임을 더했다. 기존 역할·하위 에이전트·도구 정답도 유지한다.

총20회 시도 중15개 성공 궤적을 채택했다. 첫 Painter5회는 성공 제어기 카운터가 올바르게 갱신되지 않아 보수적으로 제외됐으며, 그 오류를 고친 새5회를 채택했다. 실패한 기록은 `sources`와 감사 목록에 보존하고 학습 정답에는 넣지 않았다. 다른 시드라도 초기 메뉴가 같은 경우 공개 문맥이 중복될 수 있어서 중복 제거 후 train/validation 문맥 및 시드 분리를 검증했다. 행 수는 독립 플레이 판수가 아니며 도구 조회도 포함한다.

신규 시연은 train265행·validation195행이다. 기존 Painter v2의 학습7행을 제거하고 새 자료로 교체했다. 검증 정답은 train.jsonl에 넣지 않는다. 전체 시연은 `sources`에 보존하고 최종 데이터의 이미지는 내용 해시로 중복 제거했다.

## 재현

```powershell
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/prepare_ui_expansion.py
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/build_ui_teacher_assets.py
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/collect_ui_expansion.py --out .tools/ui-expansion-demonstrations-v3
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/check_ui_expansion.py --out .tools/ui-expansion-browser-v3
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/package_ui_expansion.py --collections .tools/ui-expansion-demonstrations-v3 --browser-check .tools/ui-expansion-browser-v3 --out .tools/ui-expansion-training-v3
.tools/lora-compat/venv/Scripts/python.exe -X utf8 scripts/verify_ui_training_bundle.py --bundle .tools/ui-expansion-training-v3
```

원본은 `external_games/candidate-review-v1`의 고정 manifest로 검사하며 새 다운로드를 자동 실행하지 않는다. 수집 코드·시드·게임 해시가 달라지면 기존 수집 경로를 이어 쓰지 않고 새 출력 경로를 지정한다. 최초 수집의 잠금 파일과 그때의 소스는 이미 보존돼 있어 현재 교사 코드와 다를 수 있다. 완전한 신규 실행에서는 새 수집·검사 경로를 사용하고 패키지의 `--collections`와 `--browser-check`를 그 경로로 지정한다.
