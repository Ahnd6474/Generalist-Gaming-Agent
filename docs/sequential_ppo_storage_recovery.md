# 정책1224 저장 공간 복구와 남은3라운드

후속 결과: 버전7에서 남은3라운드와 고정4게임 평가를 모두 완료했다. 최종 정책1227·추가12라운드3,592회 업데이트와11개 체크포인트 파일 검증을 확인했다. Target·Asteroid는 개선됐지만 Tower·Memory는 퇴행했다. 아래는 복구 당시의 기록이며, 최종 비교는 [12라운드 결과](sequential_ppo_12_rounds_results.md)를 참조한다.

12라운드 버전6은9라운드·새2,687개 optimizer 단계를 완료해 정책1224와 `checkpoints/round-9`를 저장했다.10라운드29판을 정상 저장한 뒤30번째 Whack-a-Mole의 tensor를 `torch.save`하는 중 iostream/inline_container 오류가 발생했다. 이어지는 notebook 출력 저장에서도 `OSError: [Errno 28] No space left on device`가 확인돼 디스크 소진으로 판정했다. 확률 보정·KL 제한·GPU 메모리 오류와 구분한다.12라운드는 아직 완료되지 않았다.

정책1224의 checkpoint manifest와 가중치 digest `1213f3e56fb446dbf4a9c9e6f76109c79a53254720b17aaaef85749c2998d19f`를 검증했다.10라운드29개 파일도 원본 SHA로 검증했고976호출 중 유효955개를 복구했다.30번째 판의 불완전한 `.partial` tensor는 학습 자료로 간주하거나 재구성하지 않는다. 버전7은 기존29판을 재사용하고30번째부터 나머지8판을 다시 수집한다. 원본 버전6 Output과 로컬 회수 자료는 보존한다.

저장 관리 변경은 완료된 라운드의 raw tensor를 계속 누적하던 동작을 바꾼다. PPO가 끝나고 체크포인트·라운드 상태를 저장한 뒤 해당 라운드의 모든 시도 tensor를 gzip으로 무손실 보관한다. 압축 파일 SHA와 풀었을 때의 원본 SHA를 모두 검증하고 manifest를 동기화한 후, 그 정확한 원본 tensor 파일의 중복 표현만 제거한다. 임의의 학습 샘플·토큰·old 확률·이미지 tensor를 버리거나 dtype을 줄이지 않는다. 실패한 재시도 tensor도 같은 형식으로 보존한다. 진행 중인 라운드는 raw 형식으로 유지한다.

실제 회수 파일1개는56,020,331바이트에서3,708,224바이트(원래의6.62%)로 줄었고,38호출을 원래 tensor로 복원해 검증했다. 이는 단일 파일 표본이며 전체 압축률 보장은 아니다. 압축 도중 오류가 나면 원본과 이전 manifest가 남는지, archive/payload 훼손을 거부하는지, checkpoint 저장 이후에만 압축하는지 검사했다. 원본 로컬 회수 파일은 건드리지 않고 `.tools`의 별도 복사본으로 시험했다.

쓰기 전에는 예상 tensor 크기와1GiB 여유 공간을 검사한다. 부족하면 불완전한 파일을 완료로 표시하지 않고 저장된 on-policy 자료와 paused checkpoint를 보존한다. 완료된 버퍼를 압축하다 I/O 오류가 나도 이미 학습한 checkpoint를 유지한다. 초기/압축 후 여유 공간을 `CALL_PPO_STORAGE`, 사전 차단을 `CALL_PPO_STORAGE_GUARD`로 남겨 모니터링한다.

PPO 수식·rollout correction·clip0.1·LR5e-7·IS 상한2·두 epoch·37게임·시드·12라운드 목표는 유지한다.87개 사전 검사와44개 Input 파일 SHA, 런타임 계약 일치를 검증했다. 원래 모델·optimizer·RNG와 완료 이력2,687회·round9 커서도 유지했다. 새 GPU에서 실제 재수집/학습이 시작됐는지는 별도 로그로 확인한다.

준비 도구는 `scripts/resume_sequential_parity.py --storage`, 새 배포·검증·실행 자료는 `.tools/sequential-ppo-dannyahn-v7/`이다. 사용자 지정 C드라이브 작업 공간과 원래 Kaggle Output을 보존하며 기존 로컬 `data` 디렉터리는 변경하지 않는다.
