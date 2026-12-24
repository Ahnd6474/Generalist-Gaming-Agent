"""Freeze an Internet-OFF, serial Pro6000 harness comparison notebook."""
from __future__ import annotations
import argparse,ast,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def prepare(refresh=False,version=1):
    previous=ROOT/'.tools/context-ablation-v1/deploy'
    out=ROOT/'.tools/interaction-harness-v1';deploy=out/('deploy' if version==1 else f'deploy-v{version}')
    if deploy.exists() and not refresh:raise FileExistsError('keep published sources pinned; use --refresh only before publication')
    nb=json.loads((previous/'context-ablation.ipynb').read_text(encoding='utf-8'))
    sources=ast.literal_eval(ast.parse(''.join(nb['cells'][3]['source'])).body[0].value)
    for name in ('agent_runtime.py','structured_actions.py','action_audit.py','context_feedback.py','context_interventions.py',
            'scene_tools.py','goal_skills.py','skill_runtime.py','offline_ocr.py','interaction_evaluation.py'):
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    oldtree=ast.parse(''.join(nb['cells'][6]['source']))
    old=next(ast.literal_eval(n.value) for n in oldtree.body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EXPERIMENT')
    perception=ROOT/'.tools/perception/linux-input/perception-input.json'
    archive=ROOT/'.tools/perception/perception-offline-linux-py313.zip'
    perception_sha=hashlib.sha256(perception.read_bytes()).hexdigest()
    archive_sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    config={'base_config':old['base_config'],'interaction_games':old['base_config']['eval_games'],
        'interaction_seeds':[1935001,1935002],'perception_manifest_sha256':perception_sha}
    for i,cell in enumerate(nb['cells']):
        text=''.join(cell['source']).replace('/gga-context-ablation','/gga-interaction-harness').replace('/gga-context-results','/gga-interaction-results')
        if i==0:
            text='# 정책712 범용 상호작용 하네스 비교\n\nRTX Pro6000·Internet OFF. 게임마다 독립 에이전트로 순차 실행하며 모델 요청을 공유 배치에 넣지 않습니다. 같은 정책과 시드에서 compact baseline과 actor-defined probe/plan/replay 하네스를 비교합니다. 16게임×2시드×2조건=64판. 학습 없음.\n'
        if i==3:
            text='SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n"
        if i==6:
            start=text.index('EXPERIMENT=');end=text.index('config_path=',start)
            setup="PERCEPTION_SEARCH=INPUT_ROOT\nif not list(INPUT_ROOT.rglob('perception-input.json')):\n    archives=list(INPUT_ROOT.rglob('perception-offline-linux-py313.zip'))\n    assert len(archives)==1, 'Connect the private perception offline Dataset'\n    assert sha(archives[0])=="+repr(archive_sha)+"\n    PERCEPTION_SEARCH=unpack(archives[0],WORK/'perception-input-cache')\n"
            text=text[:start]+setup+'EXPERIMENT='+repr(config)+"\nCONFIG={**EXPERIMENT,'input':str(AUDIT_INPUT),'model':str(MODEL_DIR),'runtime':str(RUNTIME),'input_root':str(PERCEPTION_SEARCH)}\n"+text[end:]
            text=text.replace("print('FROZEN_LOSS_AUDIT',EXPECTED['rows'],'cases',EXPECTED['draws_per_policy'],'draws/policy')",
                "print('INTERACTION_PLAN',len(CONFIG['interaction_games'])*len(CONFIG['interaction_seeds'])*2,'serial live games; no shared-model queue')")
        if i==7:
            text=text.replace('context_experiment.py','interaction_evaluation.py').replace('loss audit failed','interaction evaluation failed')
        if i==8:
            text="state=json.loads((OUTPUT/'status.json').read_text())\nassert state['status']=='complete' and state['weights_unchanged']\nprint('INTERACTION_EVALUATION_COMPLETE',state)\n"
        cell['source']=text.splitlines(keepends=True)
        if cell['cell_type']=='code':compile(text,'interaction evaluation notebook','exec')
    deploy.mkdir(parents=True,exist_ok=True)
    notebook=deploy/'interaction-evaluation.ipynb'
    notebook.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    meta=json.loads((previous/'kernel-metadata.json').read_text())
    meta.update(id='dannyahn/gga-interaction-harness-policy712',title='GGA Interaction Harness Policy712',code_file=notebook.name)
    meta['dataset_sources']+=["dannyahn/gga-perception-offline-v1/1"]
    (deploy/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    proof={'version':version,'kernel':meta['id'],'private':meta['is_private'],'internet':meta['enable_internet'],
        'machine_shape':meta['machine_shape'],'policy':712,'training':False,'live_cases':64,'concurrency':1,
        'conditions':['compact_baseline','interaction'],'seeds':config['interaction_seeds'],
        'notebook_sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),
        'perception_manifest_sha256':perception_sha,'perception_archive_sha256':archive_sha,
        'sources_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}}
    (out/('deployment.json' if version==1 else f'deployment-v{version}.json')).write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps({k:v for k,v in proof.items() if k!='sources_sha256'},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true');parser.add_argument('--version',type=int,default=1)
    args=parser.parse_args();prepare(args.refresh,args.version)
