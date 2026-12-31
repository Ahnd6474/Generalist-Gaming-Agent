"""Assistant JSON field attribution and separately normalized supervised losses."""
from __future__ import annotations

import json
import math

FIELDS = ('action_selection', 'coordinates', 'memory', 'arguments', 'communication', 'syntax_eos')


def field_name(path):
    if path[:2] == ('args', 'box'):
        return 'coordinates'
    if path[:2] == ('args', 'frame_ids'):
        return 'memory'
    if path == ('memory',):
        return 'memory'
    if path in {('op',), ('name',), ('agent',)} or (
        path[:2] == ('result', 'action') and path[-1] in {'op', 'name', 'agent'}
    ):
        return 'action_selection'
    if ('args' in path or 'params' in path) and path[-1] in {'x', 'y', 'x2', 'y2', 'cx', 'cy'}:
        return 'coordinates'
    if 'args' in path or 'params' in path:
        return 'arguments'
    return 'communication'


def render_target(value):
    """Return the exact training serialization and character spans for leaf values."""
    chunks, spans, position = [], [], 0

    def put(text):
        nonlocal position
        chunks.append(text)
        position += len(text)

    def walk(item, path):
        if isinstance(item, dict):
            put('{')
            for i, (key, child) in enumerate(item.items()):
                if i:
                    put(',')
                put(json.dumps(key, ensure_ascii=False) + ':')
                walk(child, path + (key,))
            put('}')
        elif isinstance(item, list):
            put('[')
            for i, child in enumerate(item):
                if i:
                    put(',')
                walk(child, path + (i,))
            put(']')
        else:
            start = position
            put(json.dumps(item, ensure_ascii=False, separators=(',', ':')))
            spans.append((start, position, field_name(path)))
    walk(value, ())
    text = ''.join(chunks)
    if text != json.dumps(value, ensure_ascii=False, separators=(',', ':')):
        raise ValueError('field attribution changed the teacher serialization')
    return text, spans


def encode_fields(tokenizer, target):
    """Align field labels to the exact assistant tokens, including the Qwen EOS."""
    text, spans = render_target(target)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, labels = encoded['input_ids'], []
    for start, end in encoded['offset_mapping']:
        overlap = [(max(0, min(end, b)-max(start, a)), field) for a, b, field in spans]
        size, name = max(overlap, default=(0, 'syntax_eos'))
        labels.append(FIELDS.index(name if size else 'syntax_eos'))
    eos = tokenizer.convert_tokens_to_ids('<|im_end|>')
    if eos is None or eos == tokenizer.unk_token_id:
        raise ValueError('assistant end token missing')
    ids = list(ids) + [eos]
    labels.append(FIELDS.index('syntax_eos'))
    if ids != tokenizer.encode(text, add_special_tokens=False) + [eos]:
        raise ValueError('field tokenizer differs from training tokenizer')
    return ids, labels


def terms(logps, labels=None, weights=None):
    """Return row objective and actual detached field NLL sums/counts.

    None weights preserves legacy mean-token CE. Explicit weights normalize field
    means over present, positively weighted fields, independently of field length.
    """
    import torch
    if logps.ndim != 1 or not logps.numel() or not torch.isfinite(logps).all():
        raise ValueError('finite assistant token log-probabilities required')
    if labels is None:
        if weights is not None:
            raise ValueError('field-weighted SFT requires token field labels')
        return -logps.mean(), {}
    labels = torch.as_tensor(labels, device=logps.device, dtype=torch.long)
    if labels.shape != logps.shape or (labels < 0).any() or (labels >= len(FIELDS)).any():
        raise ValueError('assistant field labels do not match target tokens')
    if weights is not None and (set(weights)-set(FIELDS) or any(
        not math.isfinite(float(w)) or float(w) < 0 for w in weights.values()
    )):
        raise ValueError('nonnegative finite known field weights required')
    stats, pieces = {}, []
    denominator = 0.
    for index, name in enumerate(FIELDS):
        selected = -logps[labels == index]
        if not selected.numel():
            continue
        total = selected.sum()
        mean = total / selected.numel()
        stats[name] = {'nll_sum':float(total.detach()), 'tokens':selected.numel(),
            'examples':1, 'example_mean_sum':float(mean.detach())}
        weight = float(weights.get(name, 0)) if weights is not None else 0
        if weight > 0:
            pieces.append(weight * mean)
            denominator += weight
    if weights is not None:
        if not pieces:
            raise ValueError('no positively weighted supervised field in this row')
        objective = sum(pieces) / denominator
    else:
        objective = -logps.mean()
    return objective, stats


def merge_stats(items):
    result = {}
    for item in items:
        for name, stat in item.items():
            dest = result.setdefault(name, dict(nll_sum=0., tokens=0, examples=0, example_mean_sum=0.))
            for key in dest:
                dest[key] += stat[key]
    return result


def summarize(items):
    return {name:{**value, 'token_ce':value['nll_sum']/value['tokens'],
        'example_ce':value['example_mean_sum']/value['examples']} for name,value in merge_stats(items).items()}
