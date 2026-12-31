"""Budget public context structurally; never slice token IDs, memory or images."""
from __future__ import annotations
import copy,hashlib,json

VERSION='public-context-budget-v3'
READ_RESULTS={'vision','track_objects','scene_snapshot','find_ui','verify_transition','effect','skill_library','inspect_experiment'}
EVIDENCE_RESULTS=READ_RESULTS|{'run_skill','remember_skill','cancel_skill'}
LATEST_RESULTS={'vision','track_objects','effect','skill_library'}
GEOMETRY={'box','center','velocity_px_s','predicted_center','age_s','last_seen_s',
    'displacement_px','prior_velocity_prediction_px','prediction_residual_px'}
BOILERPLATE='approximate association, not semantic certainty'


class ContextOverflow(ValueError):
    """A pre-inference budget failure; no model action was sampled."""
    def __init__(self,audit):
        self.audit=copy.deepcopy(audit)
        super().__init__('irreducible public context exceeds budget: '+json.dumps({
            'code':'context_overflow','prompt_tokens':min(audit['prompt_tokens_by_level']),
            'reserved_tokens':audit['reserved_tokens'],'limit':audit['limit']},separators=(',',':')))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def numeric(value):
    if isinstance(value,float):return round(value,2)
    if isinstance(value,list):return [numeric(v) for v in value]
    return value


def pack_visual(result,level,changes,path):
    if not isinstance(result,dict):return
    for key in ('tracks','objects','movements'):
        objects=result.get(key)
        if not isinstance(objects,list) or not all(isinstance(o,dict) for o in objects):continue
        for obj in objects:
            if obj.get('identity')==BOILERPLATE:obj.pop('identity');changes.add(path+'.'+key+'.repeated_identity')
            for field in GEOMETRY & obj.keys():
                before=obj[field];obj[field]=numeric(before)
                if before!=obj[field]:changes.add(path+'.'+key+'.geometry_precision_0.01')
        if level>=2 and objects:
            columns=sorted(set().union(*(o.keys() for o in objects)))
            # Presence is explicit: a missing property is not a null observation.
            result[key+'_table']={'encoding':'columns-and-rows','columns':columns,
                'rows':[[o.get(k) for k in columns] for o in objects],
                'present':[''.join('1' if k in o else '0' for k in columns) for o in objects]}
            result.pop(key);changes.add(path+'.'+key+'.lossless_table')
    for key,item in list(result.items()):
        if isinstance(item,dict):pack_visual(item,level,changes,path+'.'+key)


def page_effect(result,available,changes):
    if not isinstance(result,dict) or result.get('experiment_id') not in available:return
    effect=result.get('effect')
    if not isinstance(effect,dict) or len(json.dumps(effect))<400:return
    result['effect']={'representation':'paged original public evidence',
        'retrieve':{'tool':'inspect_experiment','args':{'experiment_id':result['experiment_id'],'section':'effect','offset':0,'limit':4}},
        'scope':'full original effect remains in current-episode result store; read budget applies',
        'summary':{k:effect[k] for k in ('status','snapshot_id','elapsed_s','mean_pixel_change','source') if k in effect}}
    changes.add('experiment.effect.paged_public_evidence')


def compact(request,level=1):
    """Keep all visual entities/child returns; collapse superseded read results."""
    value=copy.deepcopy(request);changes=set()
    for message in value['messages']:
        if message.get('role')!='user' or not isinstance(message.get('content'),list):continue
        for part in message['content']:
            if part.get('type')!='text':continue
            try:state=json.loads(part.get('text',''))
            except (ValueError,TypeError):continue
            if not isinstance(state,dict):continue
            original=copy.deepcopy(state)
            results=state.get('returned_results')
            if isinstance(results,list):
                kept=[];seen=set()
                for entry in reversed(results):
                    tool=entry.get('tool') if isinstance(entry,dict) else None
                    key=('latest',tool) if tool in LATEST_RESULTS else ('identical',fingerprint(entry))
                    if tool in READ_RESULTS and key in seen:
                        changes.add('returned_results.superseded_'+tool);continue
                    if tool in READ_RESULTS:seen.add(key)
                    kept.append(entry)
                state['returned_results']=list(reversed(kept))
                for entry in state['returned_results']:
                    if entry.get('tool') in EVIDENCE_RESULTS:
                        pack_visual(entry.get('result'),level,changes,'returned_results.'+entry['tool'])
            recent=state.get('interaction_state',{}).get('recent_experiments')
            if isinstance(recent,list):
                canonical={r.get('result',{}).get('experiment_id'):(i,r['result'])
                    for i,r in enumerate(state.get('returned_results',[]))
                    if isinstance(r.get('result'),dict) and r['result'].get('experiment_id')}
                for i,experiment in enumerate(recent):
                    pack_visual(experiment,level,changes,'interaction_state.recent_experiments')
                    if not isinstance(experiment,dict):continue
                    match=canonical.get(experiment.get('experiment_id'))
                    if match and experiment==match[1]:
                        recent[i]={'experiment_id':experiment['experiment_id'],
                            'result_ref':f'returned_results[{match[0]}].result'}
                        changes.add('interaction_state.duplicate_experiment_reference')
            # Current public vision leases can duplicate the returned vision.
            if isinstance(state.get('public_tool_state'),dict):
                pack_visual(state['public_tool_state'],level,changes,'public_tool_state')
            if level>=3:
                store=state.get('interaction_state',{}).get('experiment_result_store',{})
                available=set(store.get('available_ids',[])) if store.get('tool')=='inspect_experiment' else set()
                for entry in state.get('returned_results',[]):
                    if entry.get('tool')=='run_skill':page_effect(entry.get('result'),available,changes)
                for result in state.get('interaction_state',{}).get('recent_experiments',[]):page_effect(result,available,changes)
            if state!=original:
                state['context_representation']={'version':VERSION,'geometry_decimal_places':2,
                    'tables':'columns/rows/present preserve every entity; present bit0 means absent property'}
                part['text']=json.dumps(state,ensure_ascii=False,separators=(',',':'))
    if value.get('response_schema')!=request.get('response_schema'):raise AssertionError('context changed action support')
    return value,sorted(changes)


def encode_with_budget(request,encode,limit,*,thinking_reserve=8):
    """Re-encode explicit representations; commit the exact effective request."""
    reserve=int(request.get('max_tokens',128))+thinking_reserve
    if limit<=reserve:raise ValueError('context limit leaves no room for the public prompt')
    original_schema=copy.deepcopy(request.get('response_schema'))
    encoded=encode(request);before=int(encoded['input_ids'].shape[-1])
    if before+reserve<=limit:return encoded
    attempts=[before];all_changes=[]
    for level in (1,2,3):
        candidate,changes=compact(request,level)
        encoded=encode(candidate);size=int(encoded['input_ids'].shape[-1]);attempts.append(size)
        all_changes=changes
        if size+reserve>limit:continue
        if candidate.get('response_schema')!=original_schema:raise AssertionError('context changed JSON support')
        audit={'version':VERSION,'before_tokens':before,'after_tokens':size,'reserved_tokens':reserve,
            'limit':limit,'representation_level':level,'changes':all_changes,
            'images_removed':0,'memory_truncated':False,'token_ids_sliced':False}
        audit['public_evidence_paged']='experiment.effect.paged_public_evidence' in all_changes
        request['messages']=candidate['messages']
        request.setdefault('metadata',{})['context_budget']=audit
        return encoded
    raise ContextOverflow({
        'prompt_tokens_by_level':attempts,'reserved_tokens':reserve,'limit':limit,
        'changes':all_changes,'memory_and_images_preserved':True})
