"""Check exact resume state, all image paths and unchanged baseline conditions."""
import json
from scripts.prepare_realtime_resume import OUT,dump
from human_play.paths import configure_runtime
configure_runtime()


def check():
    from scripts.preflight_game_outcome_sft import check as base
    from realtime_repair_data import load_records
    from realtime_resume import verify_reuse
    from target_motion_mse import image_path
    cfg=json.loads((OUT/'startup-config.json').read_text());records,validation,_=load_records(cfg)
    # The same verifier runs inside the pinned standalone worker. Its inference
    # source root is the isolated bundle, not the mutable local controller dir.
    import realtime_resume
    previous=realtime_resume.__file__;realtime_resume.__file__=str(OUT/'isolated-controller/realtime_resume.py')
    try:spec=verify_reuse(cfg,records,validation)
    finally:realtime_resume.__file__=previous
    root=OUT/'input/motion-data';count=0
    for split in ['train','validation']:
        for line in (root/(split+'.jsonl')).read_text().splitlines():
            row=json.loads(line)
            for key in ['current_image','previous_image']:
                name=row['input'].get(key)
                if name and not image_path(root,name).is_file():raise ValueError('missing portable motion image')
                count+=bool(name)
    base(OUT,data_loader=load_records,entrypoint='realtime_repair_cycle.py')
    p=OUT/'preflight.json';proof=json.loads(p.read_text());proof.update(resume_completed_batches=75,
        new_optimizer_steps_planned=9,planned_optimizer_steps=9,total_optimizer_steps_after_completion=84,
        reused_baseline_episodes=48,reused_loss_rows=236,portable_image_references_checked=count,
        resume_optimizer_and_rng_verified=True,schedule_sha256=spec['schedule_sha256'])
    dump(p,proof);print('REALTIME_RESUME_PREFLIGHT_PASSED',json.dumps({k:proof[k] for k in ['passed','new_optimizer_steps_planned','reused_baseline_episodes','portable_image_references_checked']}))


if __name__=='__main__':check()
