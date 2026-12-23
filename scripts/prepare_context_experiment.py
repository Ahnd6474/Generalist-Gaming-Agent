"""Build the read-only realtime policy712 context ablation notebook."""
import hashlib,json
from pathlib import Path
from scripts.build_game_pipeline import ROOT,CONTROLLERS


def prepare(refresh=False):
    root=ROOT/'.tools/context-ablation-v1';root.mkdir(exist_ok=True)
    source=ROOT/'.tools/loss-validation-v1/deploy/gga-loss-audit.ipynb'
    nb=json.loads(source.read_text(encoding='utf-8'))
    base=json.loads((ROOT/'.tools/kaggle-gga-v1/v4-output/gga-longtrain-results/before.json').read_text())['identity']['config']
    experiment={'base_config':base,'diagnostic_games':['general_tower_v2','general_memory_v1'],
        'diagnostic_seeds':[1775001,1775002],'snapshot_draws':2}
    names=CONTROLLERS+['frozen_policy.py','context_interventions.py','context_experiment.py']
    sources={n:(ROOT/'kaggle'/n).read_text(encoding='utf-8') for n in names}
    for c in nb['cells']:
        text=''.join(c['source'])
        text=text.replace('gga-policy-loss-audit','gga-context-ablation').replace('gga-policy-loss-results','gga-context-results')
        if text.startswith('# 정책258'):
            text='# 정책712 실제 게임 문맥 제거 실험\n\nTower·Memory의 실시간 플레이에서 memory·도구/하위에이전트 결과·행동 피드백을 하나씩 제거합니다. 실제 실패 입력의8조건 replay도 수행합니다. 학습·optimizer 갱신 없음. Internet OFF / RTX Pro 6000.\n'
        elif text.startswith('SOURCES ='):
            text='SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n"
        elif text.startswith('EXPECTED='):
            start=text.index('CONFIG=');end=text.index('config_path=',start)
            text=text[:start]+'EXPERIMENT='+repr(experiment)+"\nCONFIG={**EXPERIMENT,'input':str(AUDIT_INPUT),'model':str(MODEL_DIR),'runtime':str(RUNTIME)}\n"+text[end:]
        elif text.startswith('import shlex'):
            text=text.replace('policy_loss_compare.py','context_experiment.py')
        elif text.startswith('import zipfile'):
            text="state=json.loads((OUTPUT/'status.json').read_text())\nassert state['status']=='complete' and state['weights_unchanged']\nprint('CONTEXT_ABLATION_COMPLETE',state)\n"
        c['source']=text.splitlines(keepends=True)
        if c['cell_type']=='code':compile(text,'context notebook','exec')
    deploy=root/'deploy'
    if deploy.exists() and not refresh:raise FileExistsError(deploy)
    deploy.mkdir(exist_ok=True)
    output=deploy/'context-ablation.ipynb';output.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    meta=json.loads((ROOT/'.tools/loss-validation-v1/deploy/kernel-metadata.json').read_text())
    meta.update(id='dannyahn/gga-context-ablation-policy712',title='GGA Context Ablation Policy712',code_file=output.name)
    (deploy/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    proof={'kernel':meta['id'],'private':meta['is_private'],'internet':meta['enable_internet'],
        'live_cases':16,'policy':712,'training':False,'sources_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},
        'notebook_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    (root/'deployment.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps({k:v for k,v in proof.items() if k!='sources_sha256'},indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');prepare(p.parse_args().refresh)
