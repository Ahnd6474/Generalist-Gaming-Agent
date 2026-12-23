# 정책258·712·713의 고정 검증 loss 비교

[비공개 Kaggle 비교 노트북](https://www.kaggle.com/code/dannyahn/gga-policy-loss-comparison-v1) 버전2의 실제 GPU 평가를 완료했다. [정책별 실제 측정 결과](policy_loss_comparison_results.md)를 확인할 수 있다. 첫 버전은 자식 프로세스의 런타임 import 경로 누락으로 모델 평가 전에 실패했다. 수정 후 학습 당시의 Transformers5.24.0·PEFT0.22.0 wheel을 SHA 검증해 오프라인 설치하고 Torch2.11.0+cu130·bitsandbytes0.51.0을 유지했다.

## 고정 입력과 측정 정의

- 실제 정책258·SFT712·PPO713의 adapter를 같은 Qwen3-VL-4B-Thinking에 올린다. optimizer를 만들지 않고, 평가 전후 세 adapter tensor digest가 같은지 검사한다.
-15게임·106개 검증 입력이다. main80, coach9, skill3, perceive11, critic3개를 포함한다. 새 시드1892001·1892002의 성공 시연13게임과 시작 검증1892101의2게임을 사용한다. 학습 시드와 겹치지 않는다.
-78개 native 시연,26개 실제 public tool 결과를 붙인 continuation,2개 startup-only 사례다. continuation은 같은 관측에서 검증된 원본 행동을 보존한 재구성이다. 실제 조회 후 native trajectory라고 주장하지 않는다.
-30개 사례는 학습 자료와 동일한 public pixel이 있다. seed가 바뀌어도 메뉴나 카드 뒷면 등 화면은 같을 수 있다. 새 episode 검증이며 완전히 새로운 모든 시각 상태의 검증은 아니다.
- memory target13개는 실제 notes 도구에서 조회한 공개 controls 메모를 보존하는 과제다. memory CE는 이 메모의 재현 능력이며 장기 기억·Memory 게임 실력 그 자체가 아니다.
- 같은 원본 입력 token·이미지·목표 JSON으로 온도1의 전체 vocabulary teacher CE를 계산한다. 행동 선택(op/tool/agent 값), 좌표(x/y 등 숫자 값), memory 값, 기타 인자, 의사소통, JSON 문법/EOS를 각각 기록한다. token 경계가 value를 걸치면 해당 value에 배정한다.
- 항목별 `example_ce`는 해당 항목이 있는 사례들의 평균이고, `token_ce`는 항목 token의 평균이다. 서로 다른 길이 때문에 두 값이 다를 수 있다. 없는 좌표·memory 항목을0으로 채우지 않는다.
- skip은28개 고정 main 입력에서 정책별128회 실제 샘플링한다. 온도0.6·top_k0·top_p1·192token·기존 JSON schema decoder를 유지한다. 각 입력/draw의 RNG seed는 정책 간 같다. 게임·장면별 분모와 무효 응답도 기록한다. 표본 빈도이며 모델의 정확한 전체 skip 확률을 해석적으로 구한 값은 아니다.

검증 입력은 [비공개 Input](https://www.kaggle.com/datasets/dannyahn/gga-policy-loss-audit-v1)에 고정했다. manifest SHA256은 `434b5b86f5e5b49781c7519f0ec5a1de531956dc2fbf16142abc775b79b2627c`다. validation.jsonl로 분리했으며 학습 Dataset에 넣지 않았다. 평가 결과는 공식 Kaggle 점수가 아니다.

## 학습 loss 분리 구현

`kaggle/sft_loss.py`는 정답 token과 필드를 정렬하고 각 필드의 실제 NLL·token 수·사례 평균을 계산한다. `game_pipeline.py`의 SFT sample에 필드 정보를 연결하고, `pipeline_policy.py`·`sft_stage.py`는 batch별 실제 field CE를 저장한다. 기본값은 기존 mean-row/mean-token CE를 유지한다.

선택 설정 `sft_loss_weights`를 제공하면 포함된 필드들의 평균 CE를 가중 평균한다. 설정하지 않으면 기존 objective와 수치적으로 같으며, 가중치0인 항목은 해당 weighted objective에서 제외된다. 어떤 field 가중치가 성능을 높이는지는 이 비교만으로 확정하지 않았으며, 이번 평가에서는 재학습하거나 가중치를 바꾸지 않았다.

기본 CE 수치·필드 경계/Unicode·좌표·가중치별 gradient·실제 streaming optimizer의 field 통계·조회 후 행동 복구와 기존 inbox 보존·멀티라인 관측 파싱 등을 테스트했다. 관련 회귀 테스트65개가 통과했다.

## 조회 후 skip 정답 교정

원본5,415개와 이미 학습한 세 모델은 보존했다. 새 정제본은 **5,410개·15게임**이다.

- 조회 후 skip 정답113개를 원본 시연 ID·동일 screenshot·실제 public tool 결과로 추적했다.
-104개는 같은 화면의 원본 입력·도구·sub-agent 호출로 복구했다. main의 원래 task와 child advice를 보존하고, notes/effect의 실제 관측 memory는 유지했다.
-6개는 원본이 대기였으므로 유지했다. 두 고유 장면의 notes/vision/effect 변형이다. Memory는 두 장의 다른 카드가 공개된 뒤 뒤집힘을 기다리는 화면, Target은 표적이 없는 spawn 대기 화면임을 실제 public screenshot과 source advice로 확인했다.
-3개는 원본 track_paddle을 현재 scene에서 사용할 수 없어 격리했다. 기존의 잘못된 원본2개도 제외했다. 부족한 행동을 임의로 만들거나 skip으로 대체하지 않았다.
- 결과적으로 skip 정답은239→132개다. 타워 wave 대기 등 원래의 유효한 대기를 일괄 삭제하지 않았다.
- 재구성110개는 같은 관측에서 검증된 원본 행동을 재사용한 자료다. `native_after_query_verified=False`로 표시했으며, 실제 조회 후 native 실행 성공의 증거로 취급하지 않는다.
- 앞으로 생성하는 public tool replay도 조회 완료를 이유로 skip을 자동 정답화하지 않고, 원본 행동과 문맥을 보존하도록 고쳤다. 공개 관측의 vision 상태도 멀티라인 메시지 전체에 일관되게 반영한다.

새 자료는 `.tools/longtrain-data-v2-curated/final-data-v2/`와 `upload/curated-post-tool-data.zip`에 있다. [비공개 교정 Dataset](https://www.kaggle.com/datasets/dannyahn/gga-curated-post-tool-v2)도 업로드 완료했다. Input용 ZIP SHA256은 `cf9806466807759cf72c43e95c85b3950c82376b82e9fbd67f04d644c99bfc70`이다. 검증 시드1892001·1892002·1892101은 정제 학습 자료에 포함하지 않았다. 후속 SFT에서는 `DATA_INPUTS`를 이 교정본만 명시적으로 가리키게 하고 `ADD_TOOL_REPLAYS=False`로 설정한다. 옛 bundle과 함께 자동 병합해 교정 전 skip 정답을 다시 섞지 않는다.

## 파일

| 경로 | 용도 |
|---|---|
| `kaggle/sft_loss.py` | 분리한 supervised loss·실제 NLL 통계 |
| `kaggle/policy_loss_compare.py` | 가중치를 바꾸지 않는3정책 GPU 평가 |
| `scripts/prepare_loss_validation.py` | 새 seed의 성공 시연 생성 |
| `scripts/prepare_loss_audit_bundle.py` | 고정 검증 입력·세 adapter 패키지 |
| `scripts/prepare_kaggle_loss_audit.py` | Internet OFF 진단 노트북 생성 |
| `scripts/curate_post_tool_labels.py` | 조회 후 skip 추적·정답 복구·격리 |
| `.tools/loss-validation-v1/` | 준비 증거·노트북·로그·실제 비교 결과 |

원본 결과는 `.tools/loss-validation-v1/output/gga-policy-loss-results/`에 보존했다. 같은 case/정답/token/필드 수·고정 패키지·가중치 무변경 검증은 `.tools/loss-validation-v1/verified-comparison.json`에 있다. 정책별128개 응답은 모두 완결된 유효 JSON이었다. 실제 GPU 평가 소요 시간은 약685초였다.

최종 `.tools/loss-validation-v1/completion-verification.json`은 배포된 소스·비공개/Internet OFF 설정을 확인하고, GPU가 사용한 세 adapter의 tensor hash가 로컬 원본 safetensors의 tensor hash와 정확히 일치함을 추가 검증했다. 세 모델은 서로 다른 가중치이며 평가 전후 변하지 않았다.
