"""Execute the generated browser-check cell under a live notebook-like loop."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_branch_sft_round import configuration


def main():
    work=ROOT/'.tools/branch-sft-round-v1/notebook-loop-smoke';work.mkdir(parents=True,exist_ok=True)
    runtime=ROOT/'.tools/ui-expansion-training-v1/game-runtime'
    os.environ['GGA_HARNESS_ROOT']=str(runtime/'generalist-gaming-agent')
    os.environ['PYTHONPATH']=os.pathsep.join(map(str,[ROOT/'.tools/official-relay-check/site',ROOT/'kaggle',ROOT,runtime]))
    selection=json.loads((ROOT/'.tools/branch-sft-round-v1/selection.json').read_text())
    cfg=configuration(selection);cfg.update(train_games=['general_target_v1'],eval_games=['general_target_v1'],
        initial_checkpoint=selection['checkpoint'])
    config=work/'config.json';config.write_text(json.dumps(cfg))
    nb=json.loads((ROOT/'kaggle/branch_sft_learning.ipynb').read_text(encoding='utf-8'))
    cell=next(''.join(c['source']) for c in nb['cells'] if c['id']=='branch-sft-smoke')
    async def execute():
        assert asyncio.get_running_loop().is_running()
        exec(cell,{'sys':sys,'subprocess':subprocess,'CONTROL':ROOT/'kaggle',
                   'CONFIG':config,'RUNTIME':runtime,'WORK':work})
    asyncio.run(execute())
    result=json.loads((work/'environment-check/environment-smoke.json').read_text())
    assert result['status']=='passed' and len(result['games'])==1
    print('NOTEBOOK_EVENT_LOOP_SMOKE_PASSED',json.dumps(result))


if __name__=='__main__':main()
