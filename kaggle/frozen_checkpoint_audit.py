"""Verify the legacy Qwen training fingerprint without enabling gradients."""
import hashlib
import json
from pathlib import Path
import re


def saved_manifest(checkpoint):
    from safetensors.torch import load_file
    root=Path(checkpoint);policy=json.loads((root/'policy.json').read_text())
    values=load_file(root/'adapter/adapter_model.safetensors')
    modules=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']
    layers=sorted({int(re.search(r'language_model.layers\.(\d+)',n)[1]) for n in values})
    names=[];used=[];h=hashlib.sha256();count=0
    for layer in layers:
        for module in modules:
            for ab in ['A','B']:
                key=f'base_model.model.model.language_model.layers.{layer}.{module}.lora_{ab}.weight'
                if key not in values:continue
                name=key.replace('.weight','.default.weight');tensor=values[key]
                names.append(name);used.append(key);count+=tensor.numel()
                h.update(name.encode());h.update(tensor.float().numpy().tobytes())
    if set(used)!=set(values):raise ValueError('unrecognized legacy adapter scope/order')
    if h.hexdigest()!=policy['trainable_sha256']:raise ValueError('saved adapter does not match training fingerprint')
    return {'names':names,'parameters':count,'digest':h.hexdigest(),'policy':policy['policy_version']}


def loaded_digest(model,manifest):
    h=hashlib.sha256();found=[];count=0;expected=set(manifest['names'])
    for name,tensor in model.named_parameters():
        if tensor.requires_grad:raise ValueError('read-only model has trainable parameters')
        if '.lora_' not in name:continue
        if name not in expected:raise ValueError('unregistered loaded adapter: '+name)
        found.append(name);count+=tensor.numel();h.update(name.encode());h.update(tensor.detach().float().cpu().numpy().tobytes())
    if found!=manifest['names'] or count!=manifest['parameters'] or h.hexdigest()!=manifest['digest']:
        raise ValueError('loaded frozen adapter differs from verified training fingerprint')
    return h.hexdigest()


def attach_training_digest(policy,checkpoint):
    manifest=saved_manifest(checkpoint)
    policy.training_trunk_digest=lambda:loaded_digest(policy.model,manifest)
    policy.training_trunk_digest()
    policy.stats['frozen_training_fingerprint']={k:v for k,v in manifest.items() if k!='names'}
    return manifest
