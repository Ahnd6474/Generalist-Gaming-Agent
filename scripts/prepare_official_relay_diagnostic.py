"""Prepare a bounded private GPU diagnostic, never a competition submission."""
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def prepare():
    source=ROOT/'.tools/official-submission-v3/deploy'
    out=ROOT/'.tools/official-relay-gpu-v1/deploy'
    if out.exists():raise ValueError('diagnostic deployment already exists')
    out.mkdir(parents=True)
    notebook=json.loads((source/'official-policy1110.ipynb').read_text(encoding='utf-8'))
    notebook['cells'][0]['source']=['# Policy1110 official relay diagnostic\n',
        'Original submitted package and model, RTX Pro6000, Internet OFF. '
        'Recorded public training screenshots only; actions are not executed in games. '
        'No training, competition submission or score. Maximum session15minutes.\n']
    first=notebook['cells'][1]
    first['source']=['import os\nassert not os.getenv("KAGGLE_IS_COMPETITION_RERUN"), "diagnostic only"\n',*first['source']]
    helper=(ROOT/'kaggle/official_relay_diagnostic.py').read_text(encoding='utf-8')
    notebook['cells'].insert(-1,{'id':'relay-helper','cell_type':'code','metadata':{},'execution_count':None,
        'outputs':[],'source':helper.splitlines(keepends=True)})
    final=notebook['cells'][-1]
    text=''.join(final['source']);assert '    server.run()' in text
    text=text.replace('    server.run()',"    run_diagnostic(server,official._agent,probes,WORK/'relay-diagnostic.json')")
    final['source']=text.splitlines(keepends=True)
    for cell in notebook['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')
    file=out/'relay-diagnostic.ipynb'
    file.write_text(json.dumps(notebook,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    meta=json.loads((source/'kernel-metadata.json').read_text(encoding='utf-8'))
    meta.update(id='dannyahn/gga-policy1110-relay-diagnostic',title='GGA Policy1110 Relay Diagnostic',code_file=file.name)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plan={'kernel':meta['id'],'policy':1110,'original_package_unchanged':True,'internet':False,
        'hardware':meta['machine_shape'],'max_runtime_s':900,'competition_submission':False,
        'notebook_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
        'model_real':True,'frames':'recorded public training screenshots','inputs_executed':False,
        'purpose':'check original Agent.step and official RPC on approved GPU; not a reproduction of hidden scoring'}
    (out.parent/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(out)

if __name__=='__main__':prepare()
