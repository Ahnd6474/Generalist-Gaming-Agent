"""Rehearse real successful tracking decisions; never relabel failed clicks."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'.tools/human-mixed-sft-v1/pong-review/before-human-general_pong_v1-2895001'
OUT=ROOT/'.tools/human-input-repair-v1/rehearsal'


def prepare():
    from scripts.kaggle_identity import api_for
    from scripts.fetch_ui_training_result import fetch
    OUT.mkdir(parents=True,exist_ok=False)
    rows=[];files={};api=None
    source_rows=[json.loads(s) for s in (SOURCE/'transitions.jsonl').read_text().splitlines()]
    episode=json.loads((SOURCE/'episode.json').read_text())
    if episode['raw_best']!=1 or source_rows[-1]['reading_after']['details']['opponent']!=0:
        raise ValueError('source tracking episode outcome differs')
    for transition in source_rows:
        for call in transition.get('calls',[]):
            target=json.loads(call['response']['choices'][0]['message']['content'])
            if target.get('name')!='track_paddle' or call['role']!='main':continue
            if transition['execution'].get('ok') is not True:continue
            messages=copy.deepcopy(call['messages'])
            user=next(m for m in reversed(messages) if m['role']=='user')
            user['content']=[{'type':'text','text':user['content']}] if isinstance(user['content'],str) else user['content']
            for ref in call['images']:
                src=SOURCE/ref
                if not src.is_file():
                    if api is None:api=api_for('flowkite')
                    time.sleep(2)
                    fetch(api,'flowkite',1,SOURCE.name+'/'+ref,src,Path(ref).stem,
                          slug='gga-human-mixed-sft',prefix='gga-human-mixed-results/')
                digest=hashlib.sha256(src.read_bytes()).hexdigest()
                if digest!=Path(ref).stem:raise ValueError('original request image differs')
                dst=OUT/ref;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst);files[ref]=digest
                user['content'].append({'type':'image','path':ref})
            identity=hashlib.sha256(('paddle-rehearsal:'+str(call['sample_id'])).encode()).hexdigest()
            rows.append({'id':identity,'game':'general_pong_v1','seed':episode['seed'],'role':'main','split':'train',
                'kind':'executed_model_tracking_rehearsal','messages':messages,'target':target,
                'interaction_harness':True,'response_schema':call['response_schema'],
                'request_metadata':{'agent_role':'main','agent_harness':'original-executed-model-request'},
                'model_observed_input':True,'native_event_verified':False,'ppo_eligible':False,
                'source_episode':SOURCE.name,'source_step':transition['step'],
                'supervision':{'actual_model_response':True,'failed_click_relabelled':False,
                    'counterfactual_winner_claimed':False,'future_results_in_prompt':False}})
    path=OUT/'train.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    spec={'schema':'gga-observed-model-rehearsal-v1','rows':len(rows),'files_sha256':files,
        'source_seed':episode['seed'],'source_policy':episode['policy_version'],
        'source_trace_sha256':hashlib.sha256((SOURCE/'transitions.jsonl').read_bytes()).hexdigest(),
        'source_evaluation_seed_now_training_only':True,'source_raw_score':1,'source_opponent_score':0,
        'no_new_gameplay_or_counterfactual_labels':True}
    (OUT/'manifest.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8')
    print('MODEL_TRACKING_REHEARSAL',len(rows),flush=True)
    return spec


if __name__=='__main__':prepare()
