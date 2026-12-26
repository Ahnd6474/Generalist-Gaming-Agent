"""Frozen weights, repaired harness/readers, public per-decision traces.

Prepares private offline notebooks only. Upload/run is a separate CLI action.
"""
import argparse,copy,json
from pathlib import Path
from scripts.prepare_score_comparison import ROOT,prepare,cell

PATCH_FILES={'agent_runtime.py':'kaggle/agent_runtime.py','training/tool_agent.py':'training/tool_agent.py',
    'training/motor_agent.py':'training/motor_agent.py','submission/public_tools.py':'submission/public_tools.py'}

def build(out,minutes,gemma_timeout,qwen_timeout):
    out=out.resolve();prepare(out,gemma_timeout)
    trace=(ROOT/'kaggle/comparison_trace.py').read_text(encoding='utf-8')
    sources={name:(ROOT/path).read_text(encoding='utf-8') for name,path in PATCH_FILES.items()}
    trace_cell=cell('public-decision-trace',trace)
    published=json.loads((ROOT/'.tools/score-calibration-v2/gemma-direct-paths-unpublished/public-score-comparison.ipynb').read_text(encoding='utf-8'))
    direct=next(c for c in published['cells'] if c.get('id')=='original-setup')
    for name in ['gemma','qwen']:
        folder=out/(name+'-deploy');path=folder/'public-score-comparison.ipynb'
        notebook=json.loads(path.read_text(encoding='utf-8'))
        guard=next(c for c in notebook['cells'] if c.get('id')=='guard')
        guard['source']+=['os.environ["GGA_MINUTES"]='+repr(str(minutes))+'\n']
        guard['source']+=['os.environ["GGA_GAMES"]="asteroid_capitalist,blarglike,cavebots,off_line"\n']
        notebook['cells'].insert(-1,copy.deepcopy(trace_cell))
        text=''.join(notebook['cells'][-1]['source'])
        if name=='gemma':
            setup=next(c for c in notebook['cells'] if c.get('id')=='original-setup')
            setup['source']=direct['source']
            text=text.replace('server=GGAInferenceServer()',"Agent=traced_agent(Agent,Path('/kaggle/working/calibration/trace'))\nserver=GGAInferenceServer()")
            text=text.replace("run_public_benchmark(server,'gemma4-31b-starter-v4',Path('/kaggle/working/calibration'))",
                f"run_public_benchmark(server,'gemma4-31b-starter-v4',Path('/kaggle/working/calibration'),minutes={minutes},condition='original Gemma Agent; repaired independent readers; trace enabled')")
        else:
            overlay='PATCH_SOURCES='+repr(sources)+'''
import shutil
PATCHED=WORK/'gga1110-repaired'
assert not PATCHED.exists(),'fresh isolated comparison required'
shutil.copytree(PACKAGE,PATCHED,ignore=shutil.ignore_patterns('checkpoint','__pycache__'))
for name,source in PATCH_SOURCES.items():
    module=name[:-3].replace('/','.')
    assert module not in sys.modules,'runtime imported before patch: '+module
    path=PATCHED/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source,encoding='utf-8')
sys.path.insert(0,str(PATCHED))
(WORK/'calibration').mkdir(exist_ok=True)
(WORK/'calibration/harness-patch.json').write_text(json.dumps({
    'original_package_manifest_sha256':sha(PACKAGE/'submission-manifest.json'),
    'checkpoint_unchanged':True,'checkpoint_files_sha256':json.loads((PACKAGE/'inference.json').read_text())['checkpoint_files_sha256'],
    'patch_files_sha256':{name:hashlib.sha256(text.encode()).hexdigest() for name,text in PATCH_SOURCES.items()},
    'training':False},indent=2))
print('REPAIRED_RUNTIME_READY',sorted(PATCH_SOURCES),flush=True)
'''
            notebook['cells'].insert(-1,cell('repaired-runtime-overlay',overlay))
            text=text.replace("(WORK/'agent.py').write_text('from official_agent import Agent\\n')",
                "(WORK/'agent.py').write_text(\"from official_agent import Agent as Base\\nfrom __main__ import traced_agent\\nAgent=traced_agent(Base,'/kaggle/working/calibration/trace')\\n\")")
            text=text.replace("run_public_benchmark(server,'qwen3-vl-4b-policy1110',WORK/'calibration')",
                f"run_public_benchmark(server,'qwen3-vl-4b-policy1110',WORK/'calibration',minutes={minutes},condition='same policy1110 weights; repaired start/restart and static pointer timing; trace enabled')")
        compile(text,name+'-play','exec');notebook['cells'][-1]['source']=text.splitlines(keepends=True)
        notebook['cells'][0]=cell('info',f'# Frozen-weight repaired comparison\n{minutes} minute(s) per public game. Same weights and seeds; explicit repaired local readers and trace. No official submission or training.\n','markdown')
        for c in notebook['cells']:
            if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plan=json.loads((out/'plan.json').read_text(encoding='utf-8'))
    plan.update(minutes=minutes,max_runtime_per_job_s={'gemma4':gemma_timeout,'policy1110':qwen_timeout},
        max_reserved_gpu_s=gemma_timeout+qwen_timeout,
        comparison='same frozen weights, revised Qwen harness vs original Gemma harness; same revised readers',
        trace='public observations, exact model replies, returned actions and next-observation execution acknowledgements',
        validity_gate='reader loss/None blocks score interpretation; short run cannot calibrate the ten-minute official anchor')
    if minutes!=10:plan['estimate_protocol']=None
    (out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('REPAIRED_COMPARISON_PREPARED',out,'minutes',minutes,'reserved_gpu_s',plan['max_reserved_gpu_s'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--minutes',type=int,choices=[1,10],default=1)
    p.add_argument('--gemma-timeout',type=int,default=960);p.add_argument('--qwen-timeout',type=int,default=480)
    a=p.parse_args();build(a.out,a.minutes,a.gemma_timeout,a.qwen_timeout)
