# 제공된 Mines trace 분석과 수정

이번 결론은 사용자가 첨부한 Mines 한 판의45개 결정에 한정한다. 전체32판의 원인 비율로 일반화하지 않는다. 원본 episode.json·이미지는 제공되지 않았으며 seed는 확정하지 않는다. 원문에 기록된 policy_version은258이다.

| 항목 | 확인된 값 |
|---|---:|
| 모델의 직접 skip 요청 | 0 |
| 반복 vision을 실행기가 skip으로 바꾼 결정 | 42 |
| 응답 잘림에 따른 fallback | 3 |
| 모델 호출 | 56 |
| 정상 파싱된 vision 요청 | 53 |
| 실제 수락된 비-skip 입력 | 0 |
| 서로 다른 공개 화면 SHA | 1 |
| 마지막 opened | 0 |

11회 새 vision 결과는 모두 빈 objects 목록이다. 나머지42회는 already_inspected/host_tool_duplicate_read_yield 경로다. GroundedToolbox는 요청된 vision을5초 동안 일반 관측에서 자동 갱신하고 해당 관측을 이미 조회한 것으로 표시한다. 모델이 다시 vision을 요청하면 같은 결과를 활용하게 하기보다 skip을 반환해 결정을 끝내고 있었다. 그래서 관측 갱신→vision 재요청→skip→같은 화면의 순환이 유지됐다.

이 게임은 시작부터 playing으로 판독됐다. 표의 시작 성공은 모델이 시작 입력을 한 결과가 아니다. 실제 첫 셀 reveal에도 도달하지 않았다. objects가 비었다는 사실만으로 게임 화면이 비었거나 유효한 행동이 없다고 판단할 수 없다. 기존 검출기는 모든 게임 UI를 포괄하지 않는다. 원본 이미지가 없으므로 화면 렌더링 상태 자체까지 확정하지 않는다.

3개 fallback 응답은 thinking block이 아니다. 모두 `{"game":{"description":...`로 관측 JSON을 복사하다128token에서 잘렸다. 따라서 이 trace만으로 token 예산을 늘리는 것은 우선 해결책이 아니다.

## 적용한 변경

- 같은 관측의 수동 재조회와 일반 관측에서 자동 갱신된 vision 모두 기존 결과를 반환하며, 반복 조회 자체를 skip으로 바꾸지 않는다.
- 이미 제공된 vision을 현재 도구 카드에서 제외하고 read count·중복 cache hit·남은 호출 예산을 모델에 보여준다.
- 빈 검출은 부분 휴리스틱의 실패임을 명시한다. 원래 화면에서 직접 입력하거나 특정 불확실 영역을 crop할 수 있게 안내한다.
- vision을 먼저 호출하는 예시를 제거했다. 공개 조작법의 시작/첫 reveal 힌트와 조회→결과 활용→입력→수락 확인 순서를 제공한다.
- 마지막 호출에 입력을 남기도록 안내하고, call→return→main 입력을 마칠 예산이 없는 advisory 호출을 광고하지 않는다.
- 관측 JSON을 답변으로 복사하지 말고 `{"op":`로 다음 연산만 출력하도록 화면 뒤에도 짧은 응답 계약을 제공한다.
- action_origin과 별도 원인 보고서를 추가했다. 정상 도구 대기·포인터 갱신·직접 skip·fallback은 구분하며 합법적인 대기는 유지한다.

기존 공개 도구 복습 라벨 중 현재 장면의 광고된 도구 범위와 맞지 않는2개는 별도 거절 보고서로 분리한다. 기존1,058개 중1,056개를 유지하며7게임 coverage는 유지한다. 원본 manifest나 이미지는 변경하지 않는다.

## 검증과 다음 확인

scripted backend와 실제 Chromium Pong으로 같은 화면에서 기존 중복 조회 경로는 시작하지 못하고, 수정 경로는 vision→vision(cache)→Enter로 실제 시작하는 것을 확인했다. 이는 실행기 회귀 검증이며 Qwen의 게임 능력 개선 결과는 아니다. 단위 테스트에는 자동 vision lease를 새 frame에서 재요청하는 이번 원문 패턴도 포함한다.

기존 학습 체크포인트를 INITIAL_CHECKPOINT로 연결해 짧게 Mines/Pong/Tower를 다시 플레이하는 것이 다음 확인이다. 먼저 재학습할 필요는 없다. 새 trace에서 실제 비-skip 입력, 반복 조회, 관측 복사, 메뉴→플레이 전환을 비교한다. 같은 코드의 정확한 optimizer 재개와 다른 하네스로 가중치를 불러오는 실행은 구분한다.

원본의 재현 가능한 집계는 `.tools/received-mines-audit/verified-findings.json`에, 결정별 근거와 원인 예시는 같은 폴더의 skip-audit.json에 기록한다. 분석기는 원본 trace를 수정하지 않는다.
