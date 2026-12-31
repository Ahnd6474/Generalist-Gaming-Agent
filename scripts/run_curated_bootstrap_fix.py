"""Submit version3 only after its exact clean-child startup and data checks."""
import json
from scripts.kaggle_identity import api_for
from scripts.repair_curated_bootstrap import OUT
from scripts.continue_curated_followup import parse_followup


def main():
    startup=json.loads((OUT/'startup-command-check.json').read_text())
    proof=json.loads((OUT/'preflight.json').read_text())
    deployment=json.loads((OUT/'deployment.json').read_text())
    if (not startup['passed'] or not startup['fresh_process'] or startup['returncode']!=0
            or startup['notebook_sha256']!=deployment['notebook_sha256']
            or startup['entrypoint_sha256']!=deployment['source_files_sha256']['curated_followup_cycle.py']
            or not proof['passed'] or proof['rejected']):
        raise ValueError('concrete clean worker and final preflight must pass')
    import scripts.run_human_mixed_sft as runner
    runner.OUT=OUT
    if not (OUT/'run-upload.json').exists():
        api=api_for('flowkite')
        state=json.loads(str(api.kernels_status('flowkite/gga-curated-human-opponent-sft')))
        if state.get('status')!='ERROR':raise RuntimeError('latest followup is not the failed run; no duplicate launch')
        runner.submit()
    runner.parse_log=parse_followup;runner.monitor()


if __name__=='__main__':main()
