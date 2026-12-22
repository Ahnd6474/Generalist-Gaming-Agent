"""Prepare a private, offline all-game replay from the preserved policy258 input."""
from __future__ import annotations

import ast
import base64
import hashlib
import json
from pathlib import Path

from scripts.build_game_pipeline import CONTROLLERS, ROOT


def prepare():
    root = ROOT / '.tools/kaggle-gga-v1'
    deploy = root / 'deploy-v3'
    deploy.mkdir(exist_ok=False)
    nb = json.loads((root/'deploy-v2/gga-v1.ipynb').read_text(encoding='utf-8'))
    nb['cells'][0]['source'] = ['# GGA V1 · 정책258 · 하네스 v3 전체 게임 평가\n',
        '\nQwen3-VL-4B-Thinking과 기존 정책258을 유지하고16게임×2시드를 평가합니다. 추가 학습 없음. Internet OFF / RTX Pro 6000.\n',
        '현재 화면의 사각형 경계에 근거한 클릭 보정과 역할·도구별 JSON Schema 제약 생성을 사용합니다. 원래 게임·sampling seed와 실시간 예산을 유지합니다. 응답 예산은128→192토큰입니다. 공식 Kaggle 점수가 아닙니다.\n']
    for cell in nb['cells']:
        text = ''.join(cell['source'])
        text = text.replace('gga-v2-evaluation', 'gga-v3-evaluation').replace('gga-harness-v2-eval', 'gga-harness-v3-eval')
        if text.startswith('from pathlib import Path'):
            text = text.replace('MAX_SECONDS = 1800', 'MAX_SECONDS = 4200')
            text = text[:text.index('EVALUATION_SUBSET=')] + 'EVALUATION_SUBSET=None # all16 games, original two seeds\n'
        elif text.startswith('SOURCES ='):
            sources = {name: (ROOT/'kaggle'/name).read_text(encoding='utf-8') for name in CONTROLLERS}
            text = 'SOURCES = ' + repr(sources) + "\nfor name, content in SOURCES.items():\n    (CONTROL/name).write_text(content,encoding='utf-8')\nsys.path.insert(0,str(CONTROL))\n"
        elif text.startswith('CFG ='):
            text = text.replace('evaluation_subset=EVALUATION_SUBSET,', "evaluation_subset=EVALUATION_SUBSET or CFG['eval_games'],\n           agent_harness='tool_contract_v3',structured_decoding=True,max_tokens=192,")
            text = text.replace("CONFIG=CONTROL/", "CFG['rollout']['runtime']['max_tokens']=192\nCONFIG=CONTROL/")
        if cell['cell_type']=='markdown':
            if '## 1 → 2 → 3.' in text:
                text = '## 기존 정책258으로 전체 실플레이 평가\n\n모델 업데이트는 수행하지 않습니다. 각 판의 EVAL_RESULT와 원본 transitions·화면을 저장합니다.\n'
            if '## 지도 데이터:' in text:
                text = '## 평가 전용 실행\n\n기존 지도 데이터는 변경하거나 재학습하지 않습니다.\n'
        cell['source'] = text.splitlines(keepends=True)

    wheels = {}
    for path in sorted((ROOT/'.tools/kaggle-structured-wheels').glob('*.whl')):
        raw = path.read_bytes()
        wheels[path.name] = {'sha256':hashlib.sha256(raw).hexdigest(),
                             'base64':base64.b64encode(raw).decode('ascii')}
    if len(wheels)!=2:
        raise ValueError('prepare exactly lm-format-enforcer0.11.3 and interegular0.3.3 wheels')
    installer = '''
import base64,hashlib,importlib,importlib.metadata as meta
for dependency in ['packaging','pydantic','yaml']:
    importlib.import_module(dependency)
WHEEL_ROOT=WORK/'structured-wheels';WHEEL_ROOT.mkdir(parents=True,exist_ok=True)
paths=[]
for name,item in EMBEDDED_JSON_WHEELS.items():
    raw=base64.b64decode(item['base64'],validate=True)
    assert hashlib.sha256(raw).hexdigest()==item['sha256'],name
    path=WHEEL_ROOT/name;path.write_bytes(raw);paths.append(str(path))
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',*paths],check=True)
assert meta.version('lm-format-enforcer')=='0.11.3' and meta.version('interegular')=='0.3.3'
print('Verified offline JSON decoder wheels; Torch/Transformers/PEFT unchanged')
'''
    nb['cells'].insert(3, {'cell_type':'code','execution_count':None,'outputs':[], 'metadata':{},
        'source':('EMBEDDED_JSON_WHEELS = '+repr(wheels)+'\n'+installer).splitlines(keepends=True)})
    comparison = '''
from collections import Counter
before=json.loads((BUNDLE_ROOT/'baseline/evaluation.json').read_text())['episodes']
after=json.loads((OUTPUT/'evaluation.json').read_text())['episodes']
b={(e['game'],e['seed']):e for e in before};a={(e['game'],e['seed']):e for e in after}
assert len(a)==32 and a.keys()==b.keys()
assert all(e['policy_version']==258 and e['status']=='complete' for e in after)
rows=[]
for game in sorted({key[0] for key in a}):
    keys=sorted(key for key in a if key[0]==game)
    old=[b[key] for key in keys];new=[a[key] for key in keys]
    rows.append({'game':game,'seeds':[key[1] for key in keys],
        'before_raw':[e['raw_score'] for e in old],'after_raw':[e['raw_score'] for e in new],
        'before_started':sum(e['started'] for e in old),'after_started':sum(e['started'] for e in new),
        'before_non_skip':sum(e['non_skip_steps'] for e in old),'after_non_skip':sum(e['non_skip_steps'] for e in new),
        'after_model_calls':sum(e['model_calls'] for e in new),
        'after_categories':dict(sum((Counter(e['action_audit']['categories']) for e in new),Counter()))})
comparison={'source_kernel':'dannyahn/gga-v1','before_version':1,'after_version':3,'policy_version':258,
    'training_executed':False,'official_kaggle_score':False,
    'same_game_seeds_and_sampling_seed_assignment':True,'response_budget_change':'128 to192 tokens',
    'limits':['two seeds per game','raw scores remain game-specific','None is not zero','inputs include bounded pixel skills'],
    'games':rows}
(OUTPUT/'baseline-comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2)+'\\n')
display(__import__('pandas').DataFrame(rows).drop(columns=['after_categories']))
'''
    nb['cells'].append({'cell_type':'code','execution_count':None,'outputs':[],'metadata':{},
                         'source':comparison.splitlines(keepends=True)})
    for i, cell in enumerate(nb['cells']):
        cell['id']='gga-v3-full-eval-'+str(i)
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),'deployment cell '+str(i),'exec')
    # Verify embedded controller content is the currently reviewed source.
    sources_cell=next(c for c in nb['cells'] if ''.join(c['source']).startswith('SOURCES ='))
    sources=ast.literal_eval(ast.parse(''.join(sources_cell['source'])).body[0].value)
    assert all(sources[n]==(ROOT/'kaggle'/n).read_text(encoding='utf-8') for n in CONTROLLERS)
    output=deploy/'gga-v1.ipynb'
    output.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    metadata=json.loads((root/'published-v2/kernel-metadata.json').read_text())
    metadata.update(is_private=True,enable_internet=False,enable_gpu=True,machine_shape='NvidiaRtxPro6000')
    (deploy/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    proof={'notebook_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
        'policy_version':258,'episodes':32,'evaluation_only':True,'internet':False,
        'response_tokens':192,'wheels':{n:v['sha256'] for n,v in wheels.items()},
        'controller_sha256':{n:hashlib.sha256(v.encode()).hexdigest() for n,v in sources.items()}}
    (root/'v3-deployment-preparation.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


if __name__=='__main__':
    print(json.dumps(prepare(),indent=2))
