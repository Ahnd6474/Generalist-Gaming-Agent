"""Explicit provenance, weighted examples, canonical live recall requests."""
import base64
import copy
import hashlib
import json
from pathlib import Path


def load(root):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text())
    if manifest['schema']!='gga-human-repair-curriculum-v1':raise ValueError('wrong curriculum schema')
    for n,h in manifest['files_sha256'].items():
        path=(root/n).resolve()
        if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=h:raise ValueError('curriculum file hash mismatch: '+n)
    data={s:[json.loads(l) for l in (root/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation']}
    if {r['source_id'] for r in data['train']}&{r['source_id'] for r in data['validation']}:raise ValueError('source row split leakage')
    if {r['split_group'] for r in data['train']}&{r['split_group'] for r in data['validation']}:raise ValueError('episode split leakage')
    for split,rows in data.items():
        for r in rows:
            if r['split']!=split or r['native_verified'] or r['ppo_eligible'] or r['human_used_agent_tools']:raise ValueError('invalid human/derived provenance')
            if r['proof']['capture_completed_s']>r['proof']['action_start_s'] or r['proof']['future_results_in_prompt']:raise ValueError('future actor context')
            available={f['frame'] for f in r['archive']}
            if any(f['frame']>=r['source_view_seq'] or f['elapsed_s']>r['proof']['capture_completed_s'] for f in r['archive']):raise ValueError('future archive')
            if any(f['frame'] not in available for f in r['recalled']):raise ValueError('unobserved recalled frame')
            if r['target'].get('name')=='recall_observation' and not set(r['target']['args']['frame_ids'])<=available:raise ValueError('unobserved recall answer')
    return data,manifest


def request(row,root):
    from agent_runtime import format_request
    from skill_runtime import extend_request,tool_cards
    from observation_recall import card,decorate,NAME
    root=Path(root);state=copy.deepcopy(row['state'])
    if row['recalled']:
        state['remaining_internal_calls']=max(2,state.get('remaining_internal_calls',4)-1)
        state['returned_results']=[{'tool':NAME,'result':{'status':'recalled','frames':[{'frame':r['frame'],'elapsed_s':r['elapsed_s'],
            'image_sha256':hashlib.sha256((root/r['path']).read_bytes()).hexdigest()} for r in row['recalled']],
            'source':'previously observed public screenshots','input_executed':False,'semantic_matching_performed':False}}]
    image=(root/row['current_image']).read_bytes()
    msg=[{'role':'user','content':[{'type':'text','text':json.dumps(state,ensure_ascii=False)},
        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(image).decode()}}]}]
    req=format_request({'messages':msg,'metadata':{'agent_role':'main'},'max_tokens':512})
    cards=tool_cards(state['game'],ocr=True,options={},snapshots={},experiments=[],tracks=[],results=[],object_kinds=[])
    req=extend_request(req,{**cards,NAME:card()},public_state={})
    recalled=[{**r,'image':(root/r['path']).read_bytes()} for r in row['recalled']]
    return decorate(req,row['archive'],recalled)
