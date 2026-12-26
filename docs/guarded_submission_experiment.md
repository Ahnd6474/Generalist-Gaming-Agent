# 공식 제출 오류 교정 실험

목표는 공식 채점 실행이 서버 연결·요청 시간 초과 없이 끝나는지 확인하는 것이다. 사용자는 두 토큰이 본인과 프로젝트를 맡긴 팀원의 계정이라고 설명했고, 최대 두 번의 실험 기회로 사용하도록 요청했다. 같은 모델의 중복 제출을 목표로 하지 않는다. 계정별·팀별 허용 여부와 남은 횟수는 실제 API 응답을 확인한다.

## 첫 후보

[flowkite/gga-policy1110-official-guarded](https://www.kaggle.com/code/flowkite/gga-policy1110-official-guarded) version1을 사전 실행했다. 가중치는 기존 정책1110 그대로다. 45초 요청 제한, 늦은 응답 폐기, 작업 중첩·대기열 방지, 공개된 공식 서버·프로토콜1.3을 사용한다. 이 보호 장치가 이전 제출60389549의 원인을 해결했다고 미리 판단하지 않는다.

추론 패키지만 별도 비공개 Dataset에 올렸다. 게임 자산·학습 정답·optimizer·게임별 점수 판독기는 포함하지 않는다. 원래 베이스 모델은 별도 모델 Input을 연결한다. RTX Pro6000·Internet OFF, 기존 사전 검증과 동일한 Transformers5.24.0·PEFT0.22.0·bitsandbytes0.51.0을 사용한다.

- 추론 ZIP SHA256: `a40a4eff2a47e9b28b2901fd24ed02f098e11b2098450f8f8c0df47ad1ad69aa`
- manifest SHA256: `fd242bcf549785efeade46ddb52fb476749c94f82c6da6d16cdbafe2b3e46781`
- 기록 위치: `.tools/official-guarded-flowkite-v1/`
- 생성기: `scripts/prepare_guarded_official.py`

사전 실행 COMPLETE, 모델 main·skill 응답 검증, 원본 파일 SHA, 게시된 소스 일치, privacy/GPU/Internet 설정, placeholder 형식, 초기화850초 이내, 제출 한도를 모두 확인해야 공식 제출한다. 기존 요청 제한·기록 정리·프로토콜 단위 검사5개가 통과했다. 사전 검사와 정상 실행 로그는 실제 공식 채점 성공을 입증하지 않는다.

## 접수와 결과

**공식 제출60455702는 COMPLETE·public 점수0.026·오류 설명 없음으로 완료됐다.** 최초 점수 확인은2026-12-25 23:36 UTC이며23:38 UTC의 직접 API 조회에서도 확인했다. 첫 정상 점수이며, 이전60389549는 점수가 없어서 공식 점수 향상 폭을 계산하지 않는다. 제출 전체의 오류 메시지가 없다는 뜻이며 개별32게임의 모든 요청이 무오류였다는 근거는 아니다. 새 분기 SFT 모델의 점수와도 구분한다. 두 번째 공식 제출 기회는 아직 사용하지 않았다.

2026-12-25 17:32 UTC에 제출 **60455702**가 접수됐다. [게시된 버전1](https://www.kaggle.com/code/flowkite/gga-policy1110-official-guarded?scriptVersionId=388046516), [공식 제출 목록](https://www.kaggle.com/competitions/generalist-gaming-agent/submissions)에서 확인한다. 초기화142.14초, main·skill 응답 모두 유효한 click27token, 원본 패키지·게시 소스·설정·제출 파일 검사를 통과했다. 17:33 UTC 기준 PENDING이며 오류·점수는 아직 비어 있다. 이는 공식 채점 성공이나0점을 의미하지 않는다. 두 번째 제출은 아직 하지 않았다.

`submission-intent.json`을 먼저 기록하고, API 접수 후 `submission-receipt.json`을 저장한다. 요청 결과가 불명확하면 자동 재제출하지 않는다. 제출 후 `score-state.json`을 갱신하며, COMPLETE여도 오류 문구가 있거나 점수가 없으면 성공으로 표시하지 않는다.

```powershell
.tools/kaggle-cli/venv/Scripts/python.exe -X utf8 -u -m scripts.submit_and_watch_official --out .tools/official-guarded-flowkite-v1 --kernel flowkite/gga-policy1110-official-guarded --profile flowkite --version 1 --max-hours 12
```

이 명령은 이미 접수증이 있으면 그 제출을 감시한다. 학습 세션과 별도의 실행이며 기존 전체 게임 학습·평가를 중단하지 않는다. 두 번째 기회는 첫 공식 결과에 따라 추가 원인 교정 또는 새 SFT 가중치 비교에 사용한다. 접수와 점수는 실제 기록이 생긴 뒤 확인한다.
