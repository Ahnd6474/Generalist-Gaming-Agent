"""Public-control key bindings and bounded idle decisions; never chooses an input."""
import copy,json,string


def scene_view(image):
    import io,numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(image)).convert('L').resize((96,64)),dtype=np.float32)/255


def same_scene(a,b):
    # JPEG/hover raster noise is not progress. Compare against the beginning
    # of the idle interval, so slow cumulative changes cannot disappear.
    return a is not None and a.shape==b.shape and float(abs(a-b).mean())<=.0005


def pointer_ready(obs,objects):
    point=obs.held.get('pointer')
    if point is None:return False
    x,y=point
    return not any(o.get('selectable') is False and len(o.get('box',[]))==4
        and o['box'][0]<=x<=o['box'][2] and o['box'][1]<=y<=o['box'][3] for o in objects)


def keys_for(controls):
    from gga.protocol import NAMED_KEYS,normalize_key
    from submission.public_tools import documented_key
    return sorted({normalize_key(k) for k in [*NAMED_KEYS,*string.ascii_letters,*string.digits]
        if documented_key(normalize_key(k),controls)})


def guard(request,obs,*,idle_streak,visible_objects):
    value=copy.deepcopy(request);documented=keys_for(obs.info.get('controls',''))
    held=set(obs.held.get('keys',[]));removed=set();idle_blocked=set()
    actionable=[o for o in visible_objects if o.get('selectable',True) and o.get('state') not in {'matched','revealed','open'}]
    # A visible unresolved board with no running input cannot change by saving
    # another snapshot. Keep ordinary waiting during motion/animation/leases.
    resolving=idle_streak<4 and sum(o.get('state') in {'revealed','open'} for o in visible_objects)>=2 and 'wait' in obs.info.get('controls','').lower()
    # The protocol keeps a neutral watchdog tail in program even after all
    # timed input has ended. Its presence alone is not a pending action.
    running=obs.program_left_s>0
    # Empty heuristic detections do not imply that documented keyboard input
    # or screenshot-grounded clicks are unavailable (e.g. a visible menu).
    commit=idle_streak>=2 and not resolving and not running and not held and not obs.held.get('buttons')
    if commit:idle_blocked={'skip','wait','wait_change','scene_snapshot','verify_transition','skill_library','find_ui','track_objects','vision','crop','help','effect','notes','release_inputs','cancel_skill','remember_skill'}
    if commit and request.get('metadata',{}).get('agent_role')=='main':
        # After repeated unproductive waiting, main must execute or explicitly
        # delegate its uncertainty, rather than launch another private probe.
        # A focused skill child retains the experimental executor.
        idle_blocked.add('run_skill')

    def restrict(schema):
        if 'oneOf' in schema:
            kept=[]
            for branch in schema['oneOf']:
                name=branch.get('properties',{}).get('name',{}).get('enum',[None])[0]
                if name in idle_blocked:removed.add(name);continue
                if name in {'sequence','input_program'} and not documented and not pointer_ready(obs,visible_objects):
                    removed.add(name);continue
                if name in {'press_key','key_down','hold_keys'} and not documented:removed.add(name);continue
                args=branch.get('properties',{}).get('args',{})
                props=args.get('properties',{})
                if name=='object_action':
                    targets=[o['id'] for o in visible_objects if isinstance(o.get('id'),str)]
                    selectable=[o['id'] for o in actionable if isinstance(o.get('id'),str)]
                    variants=[]
                    for mode,identifiers in [('click',selectable),('move',targets)]:
                        if not identifiers:continue
                        variant=copy.deepcopy(args)
                        variant['properties']['object_id']={'enum':identifiers}
                        variant['properties']['mode']={'enum':[mode]}
                        variant['required']=sorted(set(variant.get('required',[]))|({'mode'} if mode=='move' else set()))
                        variants.append(variant)
                    if not variants:removed.add(name);continue
                    branch['properties']['args']={'oneOf':variants}
                if name in {'press_key','key_down','key_up'} and 'key' in props:
                    allowed=sorted(set(documented)|(held if name=='key_up' else set()))
                    if not allowed:removed.add(name);continue
                    props['key']={'enum':allowed}
                if name in {'hold_keys','input_program'} and 'keys' in props:
                    if documented:props['keys']['items']={'enum':documented}
                    else:props.pop('keys')
                if name=='sequence' and 'steps' in props:
                    step=props['steps'].get('items',{}).get('properties',{})
                    if 'keys' in step:
                        if documented:step['keys']['items']={'enum':documented}
                        else:step.pop('keys')
                    if 'duration_ms' in step and 'duration_frames' in step:
                        original=props['steps']['items'];variants=[]
                        for unit,other in [('duration_ms','duration_frames'),('duration_frames','duration_ms')]:
                            variant=copy.deepcopy(original);variant['properties'].pop(other)
                            variant['required']=sorted((set(variant.get('required',[]))-{other})|{unit})
                            variant['additionalProperties']=False;variants.append(variant)
                        props['steps']['items']={'oneOf':variants}
                restrict(branch);kept.append(branch)
            schema['oneOf']=kept
        for child in schema.get('properties',{}).values():restrict(child)
        if isinstance(schema.get('items'),dict):restrict(schema['items'])
    restrict(value['response_schema'])
    remaining={b.get('properties',{}).get('name',{}).get('enum',[None])[0] for b in value['response_schema']['oneOf']}
    for message in value['messages']:
        if message.get('role')!='user' or not isinstance(message.get('content'),list):continue
        for part in message['content']:
            if part.get('type')!='text':continue
            try:state=json.loads(part['text'])
            except (ValueError,TypeError):continue
            if 'response_contract' not in state:continue
            state['response_contract']['allowed_tools']=[n for n in state['response_contract']['allowed_tools'] if n in remaining]
            state['tool_capabilities']=[n for n in state.get('tool_capabilities',[]) if n in remaining]
            state['current_decision']={'documented_keys':documented,'actionable_objects':len(actionable),'idle_decisions':idle_streak,
                'pointer_known':obs.held.get('pointer') is not None,
                'pointer_target_usable':pointer_ready(obs,visible_objects),
                'input_or_delegate_required':commit,'wait_eligible':not commit}
            part['text']=json.dumps(state,ensure_ascii=False,separators=(',',':'))
    value['messages'][0]['content']+='\nCURRENT DECISION: Follow response_contract.allowed_tools, which overrides generic tool examples. A stored snapshot is only a measurement. If input_or_delegate_required is true, choose a useful input or a focused child call from existing evidence. Do not restart an unresolved task. UI queries use literal visible text, not geometry phrases.\n'
    value.setdefault('metadata',{})['decision_guard']={'idle_commitment':commit,'removed_tools':sorted(removed)}
    return value
