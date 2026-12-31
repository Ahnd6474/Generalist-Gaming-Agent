"""Prioritize actual query loops, idle returns and failed/stagnant inputs."""
import hashlib
import json

READS = {'vision', 'scene_snapshot', 'find_ui', 'track_objects', 'crop', 'effect',
         'verify_transition', 'help', 'skill_library', 'inspect_experiment','predict_point','recall_observation'}


def decoded(call):
    try:
        return json.loads(call['response']['choices'][0]['message']['content'])
    except (ValueError, KeyError, TypeError):
        return {}


def failure_rank(factual, index):
    from agent_runtime import payloads
    call = factual['calls'][index]
    state, images, _ = payloads(call['request']['messages'])
    value = decoded(call)
    step = factual['steps'][call['step']]
    before = step['before']['reading']
    previous = [decoded(c) for c in factual['calls'][max(0, index-4):index]]
    repeated_read = value.get('name') in READS and any(v.get('name') in READS for v in previous[-2:])
    running = state.get('program_left_s', 0) > 0 or state.get('held', {}).get('keys') or state.get('held', {}).get('buttons')
    returns = state.get('returned_results', [])
    after_return = any(r.get('agent') not in {None, 'host_tool'} for r in returns)
    if call['response']['choices'][0].get('finish_reason') != 'stop':
        return None
    if repeated_read:
        kind, score = 'repeated_query', 100
    elif value.get('name') in {'skip', 'wait', 'wait_change'} and not running:
        kind, score = ('idle_after_return', 95) if after_return else ('unproductive_wait', 90)
    elif before.get('state') in {'menu', 'setup'} and step.get('after',{}).get('reading',{}).get('state') not in {'playing','terminal'} and index > 0:
        kind, score = 'start_failure', 85
    elif step['trace'].get('status') != 'complete' or step.get('unexecuted'):
        kind, score = 'invalid_or_late', 80
    else:
        recent = factual['steps'][max(0, call['step']-3):call['step']+1]
        values = [r['before']['reading'].get('value') for r in recent]
        kind, score = ('stagnant_input', 70) if len(values) >= 3 and len(set(values)) == 1 else ('coverage', 10)
    role = call['request'].get('metadata', {}).get('agent_role', 'main')
    # Cosmetic timestamps do not create new failure contexts. Public screenshot,
    # memory, tool results and held input do. No reward data enters proposals.
    signature = {'images': images, 'controls': state.get('game', {}).get('controls'),
                 'memory': state.get('memory'), 'held': state.get('held'), 'role': role,
                 'choice': value, 'kind': kind}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    return {'index': index, 'kind': kind, 'priority': score, 'role': role, 'context_key': key}


def select_failures(factual, count, cfg):
    if factual.get('source', 'policy') != 'policy':
        raise ValueError('counterfactual decision points must come from actual policy trajectories')
    rows = []
    limit = round((cfg['branch']['train_seconds']-cfg['branch']['horizon_seconds'])*20)
    for index, call in enumerate(factual['calls']):
        if factual.get('game')=='general_tower_v2' and cfg['branch'].get('tower_wave_episode'):
            reading=(call.get('clock_before') or factual['steps'][call['step']]['before'])['reading']
            if reading.get('state')!='playing' or reading.get('details',{}).get('phase')!='prep':continue
        frame = (call.get('clock_before') or factual['steps'][call['step']]['before'])['frame']
        if frame > limit:
            continue
        row = failure_rank(factual, index)
        if row and cfg['branch'].get('main_only') and row['role']!='main':continue
        if row and row['priority']<cfg['branch'].get('min_failure_priority',0):continue
        if row:
            row['frame']=frame
            rows.append(row)
    rows.sort(key=lambda r: (-r['priority'], r['index']))
    selected, keys, strata = [], set(), set()
    for diverse in (True, False):
        for row in rows:
            stratum = row['kind'], row['role']
            if row['context_key'] in keys or (diverse and stratum in strata):
                continue
            if any(abs(row['frame']-r['frame'])<cfg['branch'].get('min_node_gap_frames',0) for r in selected):continue
            selected.append(row)
            keys.add(row['context_key'])
            strata.add(stratum)
            if len(selected) >= count:
                return selected
    return selected
