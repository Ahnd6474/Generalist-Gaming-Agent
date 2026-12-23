"""Prepare an offline Pro6000 profiling and 1/2/4-environment notebook."""
import argparse,ast,hashlib,json
from pathlib import Path
from scripts.build_game_pipeline import ROOT


def prepare(refresh=False):
    previous=ROOT/'.tools/context-ablation-v1';out=ROOT/'.tools/eval-throughput-v1';deploy=out/'deploy'
    if deploy.exists() and not refresh:raise FileExistsError(deploy)
    nb=json.loads((previous/'deploy/context-ablation.ipynb').read_text(encoding='utf-8'))
    sources=ast.literal_eval(ast.parse(''.join(nb['cells'][3]['source'])).body[0].value)
    for name in ('structured_actions.py','context_experiment.py','eval_inference.py',
            'inference_profile.py','parallel_evaluation.py','eval_throughput.py'):
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    tree=ast.parse(''.join(nb['cells'][6]['source']))
    oldcfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EXPERIMENT')
    config={'base_config':oldcfg['base_config'],'benchmark_games':oldcfg['base_config']['eval_games'],
        'benchmark_seeds':[1915001,1915002],'benchmark_sampling_seed':1921000,'benchmark_harness':'baseline'}
    for i,cell in enumerate(nb['cells']):
        text=''.join(cell['source']).replace('/gga-context-ablation','/gga-eval-throughput').replace('/gga-context-results','/gga-eval-throughput-results')
        if i==0:text='# 정책712 병목 측정·게임 병렬 실행 비교\n\nRTX Pro6000·Internet OFF. 같은 모델·하네스·게임·시드에서 기존 평가1환경과 평가 전용1·2·4환경을 비교합니다. CPU/CUDA 구간별 profiling 후 전체16게임×2시드×4조건=128판을 중단 없는 실제 게임으로 평가합니다. 학습·optimizer 갱신 없음.\n'
        if i==3:
            text='SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n"
        if i==6:
            start=text.index('EXPERIMENT=');end=text.index('config_path=',start)
            text=text[:start]+'EXPERIMENT='+repr(config)+"\nCONFIG={**EXPERIMENT,'input':str(AUDIT_INPUT),'model':str(MODEL_DIR),'runtime':str(RUNTIME)}\n"+text[end:]
            text=text.replace("print('FROZEN_LOSS_AUDIT',EXPECTED['rows'],'cases',EXPECTED['draws_per_policy'],'draws/policy')",
                "print('THROUGHPUT_PLAN',len(CONFIG['benchmark_games'])*len(CONFIG['benchmark_seeds'])*4,'live games; serial legacy / eval1 / eval2 / eval4')")
        if i==7:
            text=text.replace('context_experiment.py','eval_throughput.py').replace('loss audit failed','throughput benchmark failed')
        if i==8:
            text="state=json.loads((OUTPUT/'status.json').read_text())\nassert state['status']=='complete' and state['weights_unchanged']\nprint('EVAL_THROUGHPUT_COMPLETE',state)\n"
        cell['source']=text.splitlines(keepends=True)
        if cell['cell_type']=='code':compile(text,'throughput notebook','exec')
    deploy.mkdir(parents=True,exist_ok=True)
    notebook=deploy/'eval-throughput.ipynb';notebook.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    metadata=json.loads((previous/'deploy/kernel-metadata.json').read_text())
    metadata.update(id='dannyahn/gga-eval-throughput-policy712',title='GGA Eval Throughput Policy712',code_file=notebook.name)
    (deploy/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    proof={'kernel':metadata['id'],'private':metadata['is_private'],'internet':metadata['enable_internet'],
        'machine_shape':metadata['machine_shape'],'policy':712,'training':False,'live_cases':128,
        'conditions':['legacy_1','eval_1','eval_2','eval_4'],'same_harness':'baseline',
        'seeds':config['benchmark_seeds'],'notebook_sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),
        'sources_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}}
    (out/'deployment.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps({k:v for k,v in proof.items() if k!='sources_sha256'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');prepare(p.parse_args().refresh)
