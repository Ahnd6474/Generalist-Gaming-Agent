"""Produce the paired report from the continuation's verified final outputs."""
import argparse
from scripts.prepare_realtime_resume import OUT


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    import scripts.report_realtime_repair_sft as base
    base.OUT=OUT
    original=base.report
    def report():
        value=original();value.update(resumed_optimizer_steps=75,new_optimizer_steps=9,baseline_evaluations_reused=48,
            comparison_baseline_policy=1110,resume_checkpoint_policy=1185)
        from scripts.watch_branch_sft_round import dump
        dump(OUT/'result-summary.json',value)
        with (base.ROOT/'docs/realtime_repair_sft_results.md').open('a',encoding='utf-8') as f:
            f.write('\n\n75단계 정책1185의 optimizer·난수 상태에서9단계만 이어가 총84단계를 완료했다. '
                '학습 전 비교는 기존 정책1110의48판을 재사용했다. 정책1185의 별도 사전 평가와 혼동하지 않는다.\n')
        return value
    base.report=report
    base.wait() if a.wait else base.report()
