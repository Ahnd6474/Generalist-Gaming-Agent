"""Inference-only compatibility for ms-swift's Qwen3.5 cache wrapper.

Swift 4.6.2's non-SP wrapper forwards cache_params but discards kwargs['cache'].
Transformers 5.24.0 calls the layer using cache=..., losing DeltaNet state.
Restore the native layer forward on these instances, retaining Accelerate hooks.
This does not patch installed packages, class methods, or training forward paths.
"""
from __future__ import annotations
import inspect
import types

def enable_qwen35_cached_inference(model):
    """Return patched layer indices; call only on an eval-mode inference model.

    Fail before mutation if a wrapped layer has an unfamiliar signature or uses
    sequence parallelism. Already native/restored instances are left alone.
    """
    if model.training:
        raise ValueError('Cache compatibility is inference-only; call model.eval() first')
    pending = []
    for layer in model.modules():
        if layer.__class__.__name__ != 'Qwen3_5GatedDeltaNet':
            continue
        wrapper = layer.__class__.forward
        if wrapper.__name__ != 'sp_linear_forward':
            continue
        closure = inspect.getclosurevars(wrapper)
        origin = closure.nonlocals.get('origin_forward')
        sequence_parallel = closure.globals.get('sequence_parallel')
        if sequence_parallel is None or sequence_parallel.enabled():
            raise RuntimeError('Only non-sequence-parallel inference is supported')
        if origin is None or 'cache' not in inspect.signature(origin).parameters:
            raise RuntimeError('Unknown native cache API; refusing compatibility patch')
        if 'cache_params' not in inspect.signature(wrapper).parameters:
            raise RuntimeError('Unknown Swift wrapper API; refusing compatibility patch')
        attr = '_old_forward' if hasattr(layer, '_old_forward') else 'forward'
        current = getattr(layer, attr)
        if getattr(current, '__func__', None) is origin:
            continue
        if getattr(current, '__func__', None) is not wrapper:
            raise RuntimeError('Another instance patch is installed; refusing to overwrite it')
        pending.append((layer, attr, origin))
    for layer, attr, origin in pending:
        setattr(layer, attr, types.MethodType(origin, layer))
    return [layer.layer_idx for layer, _, _ in pending]
