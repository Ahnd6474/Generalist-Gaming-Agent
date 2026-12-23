# 정책712 압축 피드백 하네스 실제64판 결과

정책 가중치 고정·RTX Pro6000·Internet OFF. 같은 시드1905001·1905002에서 기존/압축 피드백 하네스를 비교했다. 공식 Kaggle 점수가 아니다.

| 게임 | 기존 원점수 | 압축 원점수 | 기존→압축 model skip | 시작(각2판) |
|---|---|---|---:|---|
|asteroid_capitalist|미측정 · 미측정|90 · 210|65→4|0→2|
|blarglike|1 · 1|1 · 1|64→0|2→2|
|cavebots|미측정 · 미측정|미측정 · 미측정|74→1|0→0|
|external_2048_v2|12 · 4|84 · 52|25→0|2→2|
|general_breakout_v1|40 · 10|180 · 40|62→0|2→2|
|general_dive_v1|0 · 0|0 · 0|20→0|2→2|
|general_gravity_v1|29 · 47|29 · 29|5→0|2→2|
|general_invaders_v1|50 · 50|230 · 220|14→0|2→2|
|general_laser_v1|미측정 · 미측정|0 · 미측정|76→0|0→1|
|general_maze_v1|0 · 0|1 · 1|30→0|2→2|
|general_memory_v1|0 · 4|4 · 5|45→7|2→2|
|general_mines_v1|0 · 0.5211267605633803|0.7746478873239436 · 0.8450704225352113|53→0|2→2|
|general_pong_v1|0 · 0|1 · 0|11→0|2→2|
|general_target_v1|미측정 · 2264|423 · 1861|25→0|1→2|
|general_tower_v2|미측정 · 미측정|미측정 · 미측정|144→0|0→0|
|off_line|60 · 60|46 · 46|0→0|2→2|

피드백 세부 조건의 같은 입력 재생성이다. 각 kind는4개 상태×4draw=16회다. invalid는 잘림/불완전 응답이며 skip 감소와 별도로 확인한다.

| 입력 종류 | 조건 | skip / 전체 | 완료 응답 |
|---|---|---:|---:|
|first_skip|full|13/16|16/16|
|first_skip|drop_history|9/16|15/16|
|first_skip|drop_ack|13/16|16/16|
|first_skip|drop_error|13/16|16/16|
|first_skip|drop_action_feedback|11/16|16/16|
|first_skip|drop_effect|9/16|16/16|
|first_skip|drop_flow|5/16|15/16|
|first_skip|drop_feedback|3/16|15/16|
|first_skip|prompt_only|13/16|16/16|
|first_skip|compact|6/16|16/16|
|repeated_skip|full|16/16|16/16|
|repeated_skip|drop_history|16/16|16/16|
|repeated_skip|drop_ack|15/16|16/16|
|repeated_skip|drop_error|15/16|16/16|
|repeated_skip|drop_action_feedback|16/16|16/16|
|repeated_skip|drop_effect|16/16|16/16|
|repeated_skip|drop_flow|16/16|16/16|
|repeated_skip|drop_feedback|4/16|16/16|
|repeated_skip|prompt_only|16/16|16/16|
|repeated_skip|compact|4/16|16/16|

모델 자체 기억/전략 능력 향상이나 새 학습의 결과가 아니다. 공개 화면 기반 controller가 두 조건 모두에서 활성화돼 있다. 두 시드만으로 통계적 일반화를 주장하지 않는다.

전체32개 대응 episode 중 원점수를 양쪽에서 읽은23쌍은 개선13·동일6·퇴행4다. 나머지9쌍은 어느 한쪽의 원점수가 없어 이 집계에서 제외했다. 서로 다른 게임 점수를 합산한 지표가 아니다. 시작은23/32→27/32, 실행 감사기의 model skip 합계는713→12였다.

Gravity 두 번째 시드47→29, Target 두 번째 시드2264→1861, off_line 두 시드60→46의 퇴행이 남았다. Tower와 Cavebots는 두 조건 모두 시작0/2다. Tower는 skip이 없어져도 설치·처치점수는0이며 실행 행동의 정확성은 해결되지 않았다. 따라서 압축 후보를 완성된 범용 게임 하네스로 확정하지 않는다.

같은 반복 실패 입력에서 개별 피드백 필드만 제거하면 skip15–16/16, 전체 피드백 제거와 압축 후보는4/16이었다. 프롬프트만 추가한 조건도16/16이었다. 어느 단일 필드만의 문제라고 단정할 수 없으며 중복된 피드백 정보·상호작용을 함께 처리해야 한다는 결과다. 최초 skip 입력에서는 항목별 효과가 달라 누적 반복과 구분한다.

실제 GPU는 `NVIDIA RTX PRO 6000 Blackwell Server Edition`, torch2.11.0+cu130·transformers5.24.0·peft0.22.0·bitsandbytes0.51.0이었다. probe320회와 실제64판 모두 optimizer 없이 정책712를 사용했고 전후 adapter digest `c9f176a23216edf1da6744fcb0d57053208f2eac84c244510a6d396ceb05e3e4`가 같았다.

원본은 `.tools/context-feedback-v1/output-v1/gga-context-feedback-results/`, 검증·요약은 `.tools/context-feedback-v1/analysis-v1/`에 있다. 별도 [병렬 평가128판](evaluation_throughput.md)은 속도 요인을 분리하기 위해 기존 하네스를 고정하며, 이64판 결과와 섞지 않는다.
