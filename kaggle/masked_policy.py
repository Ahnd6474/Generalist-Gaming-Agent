"""Replay the exact behavior JSON support for current/old/reference PPO policies."""
from __future__ import annotations

import json
from pathlib import Path


def enforcer_for(policy, schema):
    from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser, TokenEnforcer
    from structured_actions import tokenizer_data

    if not hasattr(policy, '_json_tokenizer_data'):
        tokenizer = policy.processor.tokenizer
        size = min(len(tokenizer), policy.model.get_output_embeddings().weight.shape[0])
        policy._json_tokenizer_data = tokenizer_data(tokenizer, size)
    parser = JsonSchemaParser(schema, config=CharacterLevelParserConfig(
        max_consecutive_whitespaces=1, force_json_field_order=True, max_json_array_length=8))
    return TokenEnforcer(policy._json_tokenizer_data, parser)


def mask_distribution(policy, sample, logd):
    """No persistent full-vocabulary masks/cache: rebuild one response at a time."""
    import torch

    schema = getattr(sample, 'response_schema', None)
    if schema is None:
        return logd  # Ordinary temperature-adjusted SFT/unrestricted policy.
    enforcer = enforcer_for(policy, schema)
    prefix = sample.inputs['input_ids'][0].tolist()
    mask = torch.zeros_like(logd, dtype=torch.bool)
    if logd.shape[0] != sample.tokens.numel():
        raise ValueError('schema distribution/token positions differ')
    for index, token in enumerate(sample.tokens.tolist()):
        ids = enforcer.get_allowed_tokens(prefix).allowed_tokens
        if not ids or min(ids) < 0 or max(ids) >= logd.shape[1] or token not in ids:
            raise ValueError('behavior token is outside its recorded JSON support')
        mask[index, ids] = True
        prefix.append(token)
    return logd.masked_fill(~mask, -torch.inf).log_softmax(-1)


def categorical_kl(logp, logq):
    """Exact KL on identical masked support, including deterministic positions."""
    import torch

    if logp.shape != logq.shape:
        raise ValueError('KL distributions have different shapes')
    support = torch.isfinite(logp)
    if not torch.equal(support, torch.isfinite(logq)):
        raise ValueError('KL distributions have different schema supports')
    if not support.any(-1).all():
        raise ValueError('empty JSON probability support')
    left = logp.masked_fill(~support, 0)
    right = logq.masked_fill(~support, 0)
    return (logp.exp() * (left-right)).sum(-1)


def restore_contracts(samples, folder):
    """Old runtime saves tensors; reconstruct immutable contracts from raw traces."""
    by_id = {}
    for line in (Path(folder)/'transitions.jsonl').read_text(encoding='utf-8').splitlines():
        for call in json.loads(line).get('calls', []):
            schema = call.get('response_schema') or call.get('request', {}).get('response_schema')
            if schema is None or not call.get('structured_decoding'):
                raise ValueError('rollout lacks its actual behavior schema/probabilities')
            by_id[call['sample_id']] = schema
    for sample in samples:
        if sample.id not in by_id:
            raise ValueError('cached model sample has no recorded JSON schema')
        sample.response_schema = by_id[sample.id]
    return samples
