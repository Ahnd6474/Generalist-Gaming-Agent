"""Candidate proposals from actor-visible pixels, object results and controls.

No game identifier, native reward/DOM, uniform coordinates, invented UI strings,
or generic JSON-schema instantiation. Evidence is proposal metadata, never a
substitute for native outcome validation.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import math
import random
import re
import unicodedata
from types import SimpleNamespace


def tool(name, **args):
    return {'op': 'tool', 'name': name, 'args': args}


def public_evidence(request, ocr=None):
    from agent_runtime import payloads
    state, images, _ = payloads(request['messages'])
    info = state.get('game', {})
    width, height = info.get('width', 0), info.get('height', 0)
    frame = state.get('frame', 0)
    objects, labels, rectangles, raw = [], [], [], None
    # Consume only explicitly current observation result fields. Old snapshots,
    # recent requested coordinates and opaque track IDs are not fresh targets.
    def visit(value, inherited_frame=None):
        if isinstance(value, dict):
            observed = value.get('observed_frame', value.get('frame', inherited_frame))
            if observed is not None and observed != frame:
                return
            if value.get('visible') is False:
                return
            box = value.get('box')
            if isinstance(box, (list, tuple)) and len(box) == 4 and all(type(x) in (int, float) and math.isfinite(x) for x in box):
                if 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height:
                    if value.get('kind') or 'selectable' in value:
                        objects.append({**copy.deepcopy(value), 'observed_frame': frame})
                    if isinstance(value.get('text'), str) and value.get('score', value.get('ocr_score', 1)) >= .8:
                        labels.append({'text': value['text'], 'box': list(box), 'center': [(box[0]+box[2])/2, (box[1]+box[3])/2]})
            for child in value.values():
                if isinstance(child, (dict, list)):
                    visit(child, observed)
        elif isinstance(value, list):
            for child in value:
                visit(child, inherited_frame)
    visit(state.get('returned_results', []))
    ui = state.get('public_ui', {})
    if ui.get('frame') == frame:
        rectangles = copy.deepcopy(ui.get('rectangles', []))
    from PIL import Image
    for part in images:
        url = part.get('image_url', {}).get('url', '')
        if not url.startswith('data:image/'):
            continue
        candidate = base64.b64decode(url.split(',', 1)[1], validate=True)
        with Image.open(io.BytesIO(candidate)) as image:
            if image.size == (width, height):
                raw = candidate  # Latest full viewport; never treat a crop as it.
    if raw is not None:
        from submission.grounded_tools import GroundedToolbox
        obs = SimpleNamespace(image=raw, frame=frame, elapsed_s=state.get('elapsed_s', 0), info=info,
                              held=state.get('held', {}), last_action=state.get('last_action', {}))
        toolbox = GroundedToolbox()
        toolbox.observe(obs)
        # Freshly inferred IDs do not belong to the actor's tool cache. Geometry
        # may be proposed as a direct click; object_action uses supplied IDs only.
        objects.extend({**obj, 'id': None, 'observed_frame': frame} for obj in toolbox.objects)
        if ocr is not None:
            for item in ocr(raw):
                box = item.get('box', [])
                if item.get('score', 0) >= .8 and len(box) == 4:
                    labels.append({'text': item['text'], 'box': box,
                                   'center': [(box[0]+box[2])/2, (box[1]+box[3])/2]})
    # Keep supplied identity/state when the same current geometry is rediscovered.
    unique = {}
    for obj in objects:
        key = (obj.get('kind'), tuple(round(v, 1) for v in obj['box']))
        if key not in unique or (obj.get('id') and not unique[key].get('id')):
            unique[key] = obj
    return {'state': state, 'info': info, 'frame': frame, 'objects': list(unique.values()),
            'labels': labels, 'rectangles': rectangles,
            'image_sha256': hashlib.sha256(raw).hexdigest() if raw else None}


def proposal_pool(request, *, seed=0, ocr=None):
    import training  # noqa: F401 -- Registers the official protocol import path.
    from structured_actions import validate_target, order_required
    from decision_guard import keys_for
    from agent_runtime import start_hint
    evidence = public_evidence(request, ocr)
    state, info = evidence['state'], evidence['info']
    controls = info.get('controls', '')
    rng = random.Random(seed)
    proposals = []
    def add(value, reason, category, priority=0):
        try:
            value = order_required(value, request['response_schema'])
            validate_target(value, request['response_schema'])
        except (ValueError, TypeError, KeyError):
            return
        proposals.append({'value': value, 'reason': reason, 'category': category, 'priority': priority})
    visible = [o for o in evidence['objects'] if o.get('selectable', True)
               and o.get('state') not in {'matched', 'revealed', 'open'}]
    live_targets = [o for o in visible if o.get('kind') in {'target', 'card', 'ball', 'controlled_paddle'}]
    start_labels = [t for t in evidence['labels'] if re.match(
        r'^(start|play|begin|continue|new game|power up|launch|resume)\b',
        unicodedata.normalize('NFKC', t['text']).strip(), re.I) or (
            re.search(r'\bclick\s+play\b', controls, re.I) and
            re.fullmatch(r'pla[y9g]', unicodedata.normalize('NFKC', t['text']).strip(), re.I))]
    hint = start_hint(controls) or {}
    if hint.get('candidate'):
        add(hint['candidate'], 'documented start key; heuristic moving objects do not exclude menus', 'start',
            100 if start_labels else (35 if live_targets else 70))
    if start_labels:
        for label in start_labels[:4]:
            point = label['center']
            containing = [r for r in evidence['rectangles'] if r['box'][0] <= point[0] <= r['box'][2]
                          and r['box'][1] <= point[1] <= r['box'][3]]
            if len(containing) == 1:
                point = containing[0]['center']
            add(tool('click', x=round(point[0]), y=round(point[1]), button='left'),
                'center of currently visible literal UI label: '+label['text'], 'start', 95)
            add(tool('find_ui', query=label['text'][:64]), 'literal current UI text', 'query', 30)
    rng.shuffle(visible)  # Opaque object ordering never determines preference.
    for obj in visible:
        kind = obj.get('kind')
        if kind not in {'card', 'target', 'mirror', 'cell', 'tile', 'button'} or not re.search(r'\b(click|tap|mouse|flip|toggle)\b', controls, re.I):
            continue
        x0, y0, x1, y1 = obj['box']
        add(tool('click', x=round((x0+x1)/2), y=round((y0+y1)/2), button='left'),
            'current selectable '+str(kind)+' center; public pixels only', 'object', 80)
        if obj.get('id'):
            add(tool('object_action', object_id=obj['id'], mode='click'),
                'current supplied selectable object ID', 'object', 78)
    keys = keys_for(controls)
    # Continuous fire uses the observed pointer or current visible target,
    # never guessed uniform coordinates. Movement is explicitly documented.
    if re.search(r'\b(hold|holding)\b.*\b(left|mouse|button)\b.*\b(fire|shoot)\b', controls, re.I):
        points = [(o['box'][0]+o['box'][2], o['box'][1]+o['box'][3]) for o in visible
                  if o.get('kind') in {'target', 'enemy', 'asteroid', 'hostile'}]
        points = [(x/2, y/2) for x,y in points[:2]]
        pointer = state.get('held', {}).get('pointer')
        if isinstance(pointer, (list,tuple)) and len(pointer)==2:
            if all(type(v) in (int,float) and math.isfinite(v) for v in pointer):
                if 0<=pointer[0]<info.get('width',0) and 0<=pointer[1]<info.get('height',0):
                    points.append(tuple(pointer))
        movement = [k for k in keys if k.startswith('Arrow') or k in {'w','a','s','d','W','A','S','D'}]
        for x,y in points[:3]:
            for held_keys in [[], *[[k] for k in movement[:2]]]:
                add(tool('hold_pointer', x=round(x), y=round(y), button='left', keys=held_keys, duration_ms=1000),
                    'documented continuous fire at current public target/pointer with optional movement', 'input', 75)
    for key in keys:
        if any(
            p['category']=='start' and p['value'].get('name')=='press_key'
            and p['value'].get('args',{}).get('key')==key for p in proposals
        ):
            # Different short holds of the same menu key are not useful extra
            # alternatives to a literal-label start action already proposed.
            continue
        if key in {'Enter', 'Space', 'Escape'} and (not start_labels or live_targets):
            if not (key == 'Space' and re.search(r'\b(fire|shoot)\b', controls, re.I)):
                continue
        for duration in (100, 250):
            add(tool('press_key', key=key, hold_ms=duration), 'documented public key '+key,
                'input', 45 if key.startswith('Arrow') else 40)
    for cells in (8, 16):
        add(tool('navigate_maze', max_cells=cells), 'advertised public-pixel navigation controller', 'controller', 85)
    for duration in (1000, 3000):
        if any(o.get('kind') in {'ball', 'controlled_paddle'} for o in evidence['objects']):
            add(tool('track_paddle', duration_ms=duration), 'visible paddle/ball and advertised controller', 'controller', 85)
    if not visible:
        add(tool('vision'), 'one acquisition of uncertain current objects', 'query', 15)
    if visible and any(o.get('kind') in {'target', 'ball'} for o in visible):
        add(tool('track_objects', horizon_s=.2), 'current moving object needs fresh tracking', 'query', 20)
    # Bounded useful zoom: real current geometry + padding, never a1-pixel strip.
    for obj in evidence['objects'][:4]:
        x0, y0, x1, y1 = obj['box']
        x, y = max(0, math.floor(x0)-12), max(0, math.floor(y0)-12)
        w, h = min(info.get('width', 0)-x, max(32, math.ceil(x1)-x+12)), min(info.get('height', 0)-y, max(32, math.ceil(y1)-y+12))
        if w >= 32 and h >= 32:
            add(tool('crop', x=x, y=y, width=w, height=h), 'zoom around a current object with context', 'query', 5)
    if state.get('program_left_s', 0) > 0 or state.get('held', {}).get('buttons') or state.get('held', {}).get('keys'):
        add(tool('skip'), 'allow an acknowledged running input to finish', 'wait', 65)
        add(tool('release_inputs'), 'stop currently held input', 'input', 35)
    if (not live_targets and re.search(r'\b(moving|bouncing|falling)\b', controls+' '+info.get('description',''), re.I)) or (
        any(o.get('state') in {'open','revealed'} for o in evidence['objects']) and re.search(r'\b(wait|flip)\b', controls, re.I)):
        add(tool('skip'), 'bounded observation of documented motion or unresolved flip animation', 'wait', 60)
    role = request.get('metadata', {}).get('agent_role', 'main')
    if role in {'main', 'skill'}:
        add({'op': 'call', 'agent': 'skill', 'task': 'Execute one input grounded in current objects and public controls, then return the observed result.', 'context': {}},
            'focused executable delegation with return', 'delegate', 10)
    else:
        description = ', '.join(sorted({str(o.get('kind')) for o in visible}))[:100] or 'no supported current objects'
        add({'op': 'return', 'result': {'summary': 'Visible evidence: '+description+'. Use documented controls; uncertain objects need observation.'}},
            'return observed public evidence to caller', 'return', 90)
    # Stable random tie-breaking, then prefer actual execution over generic reads.
    rng.shuffle(proposals)
    proposals.sort(key=lambda p: p['priority'], reverse=True)
    return proposals, evidence


def grounded_pool(request, *, seed=0, ocr=None):
    proposals, evidence = proposal_pool(request, seed=seed, ocr=ocr)
    return proposals, {'source': 'actor public observation and documented controls',
                       'frame': evidence['frame'], 'image_sha256': evidence['image_sha256'],
                       'objects': len(evidence['objects']), 'literal_labels': [t['text'] for t in evidence['labels']]}
