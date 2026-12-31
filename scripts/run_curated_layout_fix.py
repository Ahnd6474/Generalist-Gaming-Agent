"""Submit the verified input-layout repair once, then monitor its exact version."""
import json

from scripts.kaggle_identity import api_for
from scripts.repair_curated_followup_layout import OUT
from scripts.continue_curated_followup import parse_followup


def main():
    layout=json.loads((OUT/'configuration-cell-test.json').read_text())
    proof=json.loads((OUT/'preflight.json').read_text())
    if not layout['passed'] or not proof['passed'] or proof['rejected']:
        raise ValueError('verified expanded-layout and final preflight required')
    import scripts.run_human_mixed_sft as runner
    runner.OUT=OUT
    if not (OUT/'run-upload.json').exists():
        api=api_for('flowkite')
        previous=json.loads(str(api.kernels_status('flowkite/gga-curated-human-opponent-sft')))
        if previous.get('status')!='ERROR':raise RuntimeError('latest followup is not the failed run; no duplicate GPU launched')
        runner.submit()
    runner.parse_log=parse_followup
    runner.monitor()


if __name__=='__main__':main()
