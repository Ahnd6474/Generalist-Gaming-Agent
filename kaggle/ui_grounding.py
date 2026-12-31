"""Conservative rectangle geometry from public pixels; no game/DOM lookup."""
from __future__ import annotations

import io
import math

GUIDANCE = ('Match each unlabeled rectangle to the screenshot before using its center. '
            'For a visible Start button, prefer its detected center over an edge. Geometry alone does not identify a Start button. '
            'Choose the intended coordinate explicitly; the host does not snap clicks to a rectangle.')


def public_ui(image_bytes, frame):
    return {'frame':frame,'rectangles':rectangles(image_bytes),'instruction':GUIDANCE}


def rectangles(image_bytes):
    import numpy as np
    from PIL import Image, ImageFilter
    from submission.visual_motor import components

    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    width, height = image.size
    scale = max(1, round(width / 400))
    a = np.asarray(image.resize((width // scale, height // scale))).astype(float)
    gradient = np.maximum(
        abs(np.diff(a, axis=0, prepend=a[:1])).max(-1),
        abs(np.diff(a, axis=1, prepend=a[:, :1])).max(-1),
    )
    mask = np.asarray(Image.fromarray((gradient > 12).astype('uint8') * 255).filter(ImageFilter.MaxFilter(3))) > 0
    result = []
    for box in components(mask, scale, minimum=20):
        x0, y0, x1, y1 = box[:4]
        w, h = x1 - x0, y1 - y0
        if not (45 <= w <= min(300, width * .55) and 28 <= h <= 90 and 2 <= w / h <= 6):
            continue
        x, y, xx, yy = [int(v // scale) for v in box[:4]]
        patch = mask[y:yy, x:xx]
        side = min(3, patch.shape[0] // 3, patch.shape[1] // 3)
        supports = [patch[:side].any(0).mean(), patch[-side:].any(0).mean(),
                    patch[:, :side].any(1).mean(), patch[:, -side:].any(1).mean()]
        if min(supports[:2]) < .8 or min(supports[2:]) < .7:
            continue
        result.append({'id': 'rect-' + '-'.join(map(str, box[:4])),
                       'box': list(box[:4]), 'center': [round((x0+x1)/2), round((y0+y1)/2)],
                       'kind': 'bordered_rectangle', 'semantic_label': None,
                       'evidence': 'four supported visual edges; not proof of interactivity'})
    return sorted(result, key=lambda r: (r['box'][1], r['box'][0]))[:24]


def refine_click(action, observation):
    """Only refine MAIN's near-edge tap to one unambiguous visible rectangle."""
    if action.tool != 'click' or action.params.get('button', 'left') != 'left':
        return action
    x, y = action.params['x'], action.params['y']
    candidates = []
    for item in rectangles(observation.image):
        x0, y0, x1, y1 = item['box']
        margin = min(10, max(3, (y1-y0) * .2))
        distance = math.hypot(max(x0-x, 0, x-x1), max(y0-y, 0, y-y1))
        near_edge = min(abs(x-x0), abs(x-x1), abs(y-y0), abs(y-y1)) <= margin
        if distance <= margin and near_edge:
            candidates.append(item)
    if len(candidates) != 1:
        return action
    item = candidates[0]
    action.params = {**action.params, 'x': item['center'][0], 'y': item['center'][1]}
    action.meta['ui_grounding'] = {'requested': [x, y], 'executed': item['center'],
                                  'box': item['box'], 'frame': observation.frame,
                                  'source': 'current_public_pixels',
                                  'reason': 'unique bordered rectangle near requested tap edge'}
    return action
