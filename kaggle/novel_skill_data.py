"""New end-to-end region choice lessons, not successful-play/PPO experience."""
import base64
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root):
    root=Path(root).resolve();manifest=json.loads((root/'manifest.json').read_text())
    if manifest['schema']!='gga-novel-region-sft-v1':raise ValueError('wrong novel curriculum')
    for name,digest in manifest['files_sha256'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError('novel data changed: '+name)
    data={s:[json.loads(l) for l in (root/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation']}
    for field in ['source_id','episode','current_image']:
        if {r[field] for r in data['train']}&{r[field] for r in data['validation']}:raise ValueError('novel split overlap: '+field)
    for split,rows in data.items():
        for row in rows:
            if row['split']!=split or row['ppo_eligible'] or row['proof']['actual_play_success_claimed']:raise ValueError('snapshot provenance')
            if row['proof']['native_truth_in_prompt']:raise ValueError('oracle actor input')
            state=row['state']
            image=(root/row['current_image']).resolve()
            if not image.is_relative_to(root) or row['current_image'] not in manifest['files_sha256']:raise ValueError('unverified image path')
            if {'public_selected_region','box','native_target_id','label','xy'}&state.keys():raise ValueError('oracle preselection')
            target=row['target']
            if row['kind']=='use_prediction':
                result=state['returned_results'][0]['result']
                if result['status']!='prediction' or result['uncertain']:raise ValueError('unusable tool result')
                if [target['args']['x'],target['args']['y']]!=result['xy']:raise ValueError('click must use actual tool output')
            elif state['returned_results']:raise ValueError('query/direct prompt has tool hint')
    return data,manifest


def request(row,root):
    from agent_runtime import format_request
    from skill_runtime import extend_request,tool_cards
    from learned_pointer_tool import NAME,card
    from observation_recall import NAME as RECALL,card as recall_card,decorate
    image=(Path(root)/row['current_image']).read_bytes()
    messages=[{'role':'user','content':[{'type':'text','text':json.dumps(row['state'],ensure_ascii=False)},
        {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(image).decode()}}]}]
    req=format_request({'messages':messages,'metadata':{'agent_role':'main'},'max_tokens':512})
    cards=tool_cards(row['state']['game'],ocr=True,options={},snapshots={},experiments=[],tracks=[],results=[],object_kinds=[])
    req=extend_request(req,{**cards,NAME:card(),RECALL:recall_card()},public_state={})
    # Same general recall decoration as the unchanged live harness; no old frames
    # are supplied to the language model by this snapshot dataset.
    return decorate(req,[],[])


def materialize(cfg):
    root=Path(cfg['novel_data']);data,manifest=load(root)
    return {s:[{**r,'request':request(r,root),'panel':'novel-'+s} for r in rows] for s,rows in data.items()},manifest
