"""Prepare matched official-public-game runs; never submits to competition."""
import argparse,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASELINE='https://www.kaggle.com/code/martynaplomecka/gga-starter-gemma-4-31b-on-transformers?scriptVersionId=371132987'

def cell(name,text,kind='code'):
    result={'id':name,'cell_type':kind,'metadata':{},'source':text.splitlines(keepends=True)}
    if kind=='code':compile(text,name,'exec');result.update(execution_count=None,outputs=[])
    return result

def save(folder,notebook,meta):
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/'public-score-comparison.ipynb';meta['code_file']=file.name
    file.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (folder/'kernel-metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def prepare(out,max_runtime):
    out=out.resolve()
    assert out.is_relative_to(ROOT)
    helper=(ROOT/'kaggle/public_score_comparison.py').read_text(encoding='utf-8')
    original_baseline=ROOT/'.tools/score-calibration-v1/baseline-source'
    reader_source=(ROOT/'training/readers.py').read_text(encoding='utf-8')
    wasm_source=(ROOT/'training/wasm.py').read_text(encoding='utf-8')
    reader_setup='READER_SOURCE='+repr(reader_source)+'\nWASM_SOURCE='+repr(wasm_source)+'\n'+(ROOT/'kaggle/public_reader_setup.py').read_text(encoding='utf-8')
    common={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{
        'display_name':'Python 3','language':'python','name':'python3'}}}
    guard='import os\nassert not os.getenv("KAGGLE_IS_COMPETITION_RERUN"), "public comparison only"\nos.environ["GGA_HEADLESS"]="0"\n'
    source=original_baseline/'gga-starter-gemma-4-31b-on-transformers.ipynb'
    baseline=json.loads(source.read_text(encoding='utf-8'))
    gemma={**common,'cells':[cell('info','# Frozen Gemma4 starter comparison\nSource: '+BASELINE+
        '\nApache2.0 original starter setup and Agent are unchanged. Four public games,10minutes,one paired seed. '
        'Local benchmark; no official score or submission.\n','markdown'),cell('guard',guard),
        cell('original-setup',''.join(baseline['cells'][1]['source'])),
        cell('original-agent',''.join(baseline['cells'][3]['source'])),cell('measurement',helper),
        cell('local-readers',reader_setup),
        cell('public-play',"from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer\n"
            "install_public_readers(harness,READER_SOURCE,WASM_SOURCE,Path('/kaggle/working/calibration'))\n"
            "preflight_public_readers(Path('/kaggle/working/calibration'))\n"
            "Path('/kaggle/working/agent.py').write_text('from __main__ import Agent\\n')\n"
            "server=GGAInferenceServer()\nrun_public_benchmark(server,'gemma4-31b-starter-v4',Path('/kaggle/working/calibration'))\n")]}
    meta=json.loads((original_baseline/'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.pop('id_no',None);meta.update(id='dannyahn/gga-score-calibration-gemma4',title='GGA Score Calibration Gemma4',is_private=True)
    save(out/'gemma-deploy',gemma,meta)
    original=ROOT/'.tools/official-submission-v3/deploy'
    qwen=json.loads((original/'official-policy1110.ipynb').read_text(encoding='utf-8'))
    qwen['cells'][0]=cell('info','# Frozen policy1110 comparison\nOriginal submitted Qwen3-VL-4B-Thinking '
        'plus SFT1110 package. No45second guard, no training, four public games,10minutes,one paired seed. '
        'Local benchmark; no official score or submission.\n','markdown')
    qwen['cells'].insert(1,cell('guard',guard));qwen['cells'].insert(-1,cell('measurement',helper))
    qwen['cells'].insert(-1,cell('local-readers',reader_setup))
    final=qwen['cells'][-1];text=''.join(final['source'])
    assert '    server.run()' in text
    text=text.replace('    server.run()',"    display=prepare_browser(OFFICIAL_ROOT)\n"
        "    install_public_readers(OFFICIAL_ROOT,READER_SOURCE,WASM_SOURCE,WORK/'calibration')\n"
        "    preflight_public_readers(WORK/'calibration')\n"
        "    run_public_benchmark(server,'qwen3-vl-4b-policy1110',WORK/'calibration')")
    final['source']=text.splitlines(keepends=True);compile(text,'qwen-play','exec')
    meta=json.loads((original/'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id='dannyahn/gga-score-calibration-policy1110',title='GGA Score Calibration Policy1110')
    save(out/'qwen-deploy',qwen,meta)
    plan={'anchor_url':BASELINE,'anchor_public_score':.093,'anchor_notebook_version':4,
        'baseline_notebook_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'baseline_model':'google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2',
        'own_model':'qwen-lm/qwen-3-vl/Transformers/4b-thinking/1','own_policy':1110,
        'games':['asteroid_capitalist','blarglike','cavebots','off_line'],'minutes':10,'seeds_per_game':1,
        'public_seed_salt':'public-score-comparison-2026-12-24-v1','gpu':'NvidiaRtxPro6000',
        'max_runtime_per_job_s':max_runtime,'max_reserved_gpu_s':2*max_runtime,'comparison':'deployed model plus its original harness',
        'reader_kind':'independent-local-v1, not withheld host readers',
        'reader_source_sha256':hashlib.sha256(reader_source.encode()).hexdigest(),
        'wasm_source_sha256':hashlib.sha256(wasm_source.encode()).hexdigest(),
        'pause_handling':'ordinary public-build passthrough; withheld host suppression not reproduced',
        'validity_gate':'all four readers must pass native-state preflight; None score blocks estimation',
        'official_submission':False,'training':False,'published_games_only':True,
        'estimate_protocol':{'anchor':.093,'sample_games':4,'public_leaderboard_games':16,
            'unchanged_remaining_games':'.093 + sum(ours_i-baseline_i)/16',
            'uniform_delta_transfer':'sum(ours)/16 + .75*clip(inferred_other12_mean + mean_delta,0,1)',
            'multiplicative_sensitivity':'sum(ours)/16 + .75*clip(inferred_other12_mean * sum(ours)/sum(baseline),0,1), baseline sum>0 only',
            'calibration_gate':'refuse projections if four baseline scores cannot fit the16-game anchor within rounding',
            'range':'scenario sensitivity, not a calibrated confidence interval',
            'assumption':'sample results transfer across evaluation seeds and to undistributed games; unverified'}}
    (out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('PREPARED',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=ROOT/'.tools/score-calibration-v2')
    parser.add_argument('--max-runtime',type=int,default=3600);args=parser.parse_args();prepare(args.out,args.max_runtime)
