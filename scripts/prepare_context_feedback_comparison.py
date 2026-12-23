"""Freeze a follow-up Pro6000 feedback probe and all-game paired evaluation."""
import ast,base64,copy,hashlib,json,zlib
from pathlib import Path
from scripts.build_game_pipeline import ROOT


def prepare(refresh=False):
    previous=ROOT/'.tools/context-ablation-v1'
    out=ROOT/'.tools/context-feedback-v1';deploy=out/'deploy'
    if deploy.exists() and not refresh:raise FileExistsError(deploy)
    nb=json.loads((previous/'deploy/context-ablation.ipynb').read_text(encoding='utf-8'))
    sources=ast.literal_eval(ast.parse(''.join(nb['cells'][3]['source'])).body[0].value)
    for name in ('context_freshness.py','context_compare.py','context_feedback.py','context_feedback_probe.py'):
        sources[name]=(ROOT/'kaggle'/name).read_text(encoding='utf-8')
    oldtext=''.join(nb['cells'][6]['source']);tree=ast.parse(oldtext)
    oldcfg=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='EXPERIMENT')
    captures=json.loads((previous/'output-v2/gga-context-results/frozen-inputs.json').read_text())
    frozen=json.loads((previous/'output-v2/gga-context-results/frozen-results.json').read_text())
    for case in captures:
        for message in case['request']['messages']:
            if not isinstance(message['content'],list):continue
            for part in message['content']:
                if part.get('type')!='image':continue
                path=(previous/'evidence-v2/gga-context-results'/part['path']).resolve()
                assert path.is_relative_to((previous/'evidence-v2/gga-context-results').resolve())
                image=path.read_bytes();assert hashlib.sha256(image).hexdigest()==path.stem
                part.clear();part.update(type='image_url',image_url={'url':'data:image/jpeg;base64,'+base64.b64encode(image).decode()})
        digest=hashlib.sha256(json.dumps(case['request'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        expected=next(r['request_sha256'] for r in frozen if r['case_id']==case['case_id'] and r['condition']=='full')
        assert digest==expected,'hydrated request differs from actual baseline input'
    experiment={'base_config':oldcfg['base_config'],'diagnostic_seeds':oldcfg['diagnostic_seeds'],
        'comparison_games':oldcfg['base_config']['eval_games'],'comparison_seeds':[1905001,1905002],
        'comparison_sampling_seed':1910000,'fix_features':{'memory':False,'results':False,'feedback':True},
        'fix_kind':'compact_feedback','feedback_snapshots':captures,'feedback_probe_draws':4,
        'diagnosis_evidence':{'notebook':'dannyahn/gga-context-ablation-policy712/2',
            'live_results_sha256':hashlib.sha256((previous/'output-v2/gga-context-results/live-results.json').read_bytes()).hexdigest(),
            'live_pairs':8,'result':'feedback channel removal reduces repeated skip; tower construction remains zero'}}
    for i,cell in enumerate(nb['cells']):
        text=''.join(cell['source']).replace('/gga-context-ablation','/gga-context-feedback').replace('/gga-context-results','/gga-context-feedback-results')
        if i==0:text='# 정책712 피드백 세부 진단·수정안 실제 게임 비교\n\nRTX Pro6000, Internet OFF, 가중치 고정. 실제 실패 입력8개×10조건×4회 재생성 후, 새 시드2개·전체16게임에서 기존/압축 피드백 하네스를64판 비교합니다. 학습과 optimizer 갱신 없음.\n'
        if i==3:
            text='SOURCES = '+repr(sources)+"\nfor name,content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n"
        if i==6:
            start=text.index('EXPERIMENT=');end=text.index('config_path=',start)
            # Captured prompts/images repeat heavily. Lossless compression keeps
            # the notebook upload small without changing the actual requests.
            compact={k:v for k,v in experiment.items() if k!='feedback_snapshots'}
            packed=base64.b64encode(zlib.compress(json.dumps(captures).encode(),9)).decode()
            text=text[:start]+'EXPERIMENT='+repr(compact)+"\nimport base64,zlib\nEXPERIMENT['feedback_snapshots']=json.loads(zlib.decompress(base64.b64decode("+repr(packed)+")))\nCONFIG={**EXPERIMENT,'input':str(AUDIT_INPUT),'model':str(MODEL_DIR),'runtime':str(RUNTIME)}\n"+text[end:]
            text=text.replace("print('FROZEN_LOSS_AUDIT',EXPECTED['rows'],'cases',EXPECTED['draws_per_policy'],'draws/policy')",
                "print('FROZEN_FEEDBACK_PLAN',len(CONFIG['feedback_snapshots'])*10*CONFIG['feedback_probe_draws'],'replay samples',len(CONFIG['comparison_games'])*len(CONFIG['comparison_seeds'])*2,'live games')")
        if i==7:
            text="""import shlex
for worker,destination in [('context_feedback_probe.py',OUTPUT/'probe'),('context_compare.py',OUTPUT)]:
    command=[sys.executable,'-u',str(CONTROL/worker),'--config',str(config_path),'--out',str(destination)]
    print(shlex.join(command),flush=True)
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
        try:
            for line in child.stdout:print(line,end='',flush=True)
            result=child.wait()
        except KeyboardInterrupt:
            child.terminate();raise
    if result:raise RuntimeError(f'{worker} failed {result}; partial results remain in {destination}')
"""
        if i==8:
            text="probe=json.loads((OUTPUT/'probe/status.json').read_text())\nstate=json.loads((OUTPUT/'status.json').read_text())\nassert probe['status']==state['status']=='complete'\nassert probe['weights_unchanged'] and state['weights_unchanged']\nassert probe['adapter_digest']==state['adapter_digest']\nprint('CONTEXT_FEEDBACK_COMPLETE',state)\n"
        cell['source']=text.splitlines(keepends=True)
        if cell['cell_type']=='code':compile(text,'feedback notebook','exec')
    deploy.mkdir(parents=True,exist_ok=True)
    notebook=deploy/'context-feedback.ipynb';notebook.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    meta=json.loads((previous/'deploy/kernel-metadata.json').read_text())
    meta.update(id='dannyahn/gga-context-feedback-policy712',title='GGA Context Feedback Policy712',code_file=notebook.name)
    (deploy/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    proof={'kernel':meta['id'],'private':meta['is_private'],'internet':meta['enable_internet'],
        'machine_shape':meta['machine_shape'],'policy':712,'training':False,'replay_samples':320,'live_cases':64,
        'notebook_sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),
        'sources_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()}}
    (out/'deployment.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps({k:v for k,v in proof.items() if k!='sources_sha256'},indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');prepare(p.parse_args().refresh)
