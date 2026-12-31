"""Launch the tested continuation once and persist read-only result monitoring."""
import json
import os
import subprocess
import sys
from scripts.prepare_realtime_resume import ROOT,OUT,dump


def main():
    proof=json.loads((OUT/'preflight.json').read_text());deployment=json.loads((OUT/'deployment.json').read_text())
    if not proof['passed'] or proof['notebook_sha256']!=deployment['notebook_sha256'] or proof['new_optimizer_steps_planned']!=9 or proof['reused_baseline_episodes']!=48:
        raise ValueError('exact continuation preflight required')
    dump(OUT/'continuation-state.json',{'phase':'upload-and-submit','ppo_enabled':False,'resume_policy':1185,'resume_steps':75})
    from scripts.run_realtime_resume import run
    run(False)
    receipt=json.loads((OUT/'run-upload.json').read_text());children=[]
    for label,module,flag in [('monitor','scripts.run_realtime_resume','--monitor'),('report','scripts.report_realtime_resume','--wait')]:
        with (OUT/(label+'.log')).open('a',encoding='utf-8') as log:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u','-m',module,flag],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        children.append({'role':label,'pid':child.pid,'read_only_network':True})
    dump(OUT/'continuation-state.json',{'phase':'submitted-and-monitoring','kernel':receipt['kernel'],'version':receipt['version'],
        'helpers':children,'ppo_enabled':False,'resume_steps':75,'remaining_sft_steps':9,'baseline_episodes_reused':48})


if __name__=='__main__':
    try:main()
    except Exception as error:
        dump(OUT/'continuation-state.json',{'phase':'blocked','type':type(error).__name__,'reason':str(error).split('https://')[0][:500],
            'automatic_mutation_retry':False});raise
