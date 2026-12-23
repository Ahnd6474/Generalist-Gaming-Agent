"""Schema-constrained generation; PPO replays the identical recorded support."""
from __future__ import annotations

import time


def order_required(value, schema):
    """Preserve label meaning while matching the decoder's required field order."""
    if 'oneOf' in schema:
        for branch in schema['oneOf']:
            if isinstance(value,dict) and all(
                key not in value or 'enum' not in spec or value[key] in spec['enum']
                for key,spec in branch.get('properties',{}).items()
            ):
                return order_required(value,branch)
        raise ValueError('teacher does not match a permitted operation branch')
    if isinstance(value,dict):
        keys=[k for k in schema.get('required',[]) if k in value]
        keys.extend(k for k in value if k not in keys)
        return {key:order_required(value[key],schema.get('properties',{}).get(key,{})) for key in keys}
    if isinstance(value,list):
        return [order_required(item,schema.get('items',{})) for item in value]
    return value


def validate_target(value, schema):
    """Validate known tool-schema features without running a token decoder on labels."""
    import math
    import re

    for union in ['oneOf','anyOf']:
        if union in schema:
            successes=0
            for branch in schema[union]:
                try:validate_target(value,branch)
                except ValueError:continue
                successes+=1
            if successes==0 or union=='oneOf' and successes!=1:
                raise ValueError('teacher label does not match a permitted JSON branch')
            return
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError('teacher enum value is unavailable')
    kind=schema.get('type')
    valid={'object':isinstance(value,dict),'array':isinstance(value,list),
           'integer':type(value) is int,'number':type(value) in {int,float} and math.isfinite(value),
           'string':isinstance(value,str),'boolean':type(value) is bool,'null':value is None}
    if kind and not valid.get(kind,False):raise ValueError('teacher JSON type differs: '+str(kind))
    if kind=='object':
        properties=schema.get('properties',{})
        if not set(schema.get('required',[]))<=value.keys():raise ValueError('missing teacher JSON field')
        if schema.get('additionalProperties') is False and set(value)-properties.keys():
            raise ValueError('unknown teacher JSON field')
        for key,item in value.items():validate_target(item,properties.get(key,{}))
    elif kind=='array':
        if not schema.get('minItems',0)<=len(value)<=schema.get('maxItems',len(value)):
            raise ValueError('teacher array length differs')
        for item in value:validate_target(item,schema.get('items',{}))
    elif kind in {'integer','number'}:
        if not schema.get('minimum',value)<=value<=schema.get('maximum',value):
            raise ValueError('teacher numeric value is outside the tool bounds')
    elif kind=='string':
        if not schema.get('minLength',0)<=len(value)<=schema.get('maxLength',len(value)):
            raise ValueError('teacher string length differs')
        if 'pattern' in schema and re.search(schema['pattern'],value) is None:
            raise ValueError('teacher string format differs')


def operation_schema(cards, callees, role, advice_cards=None):
    from agent_runtime import obj

    branches = [obj({'op': {'enum': ['tool']}, 'name': {'enum': [name]},
                     'args': card['parameters']}, ('op', 'name', 'args'))
                for name, card in cards.items()]
    if callees:
        branches.append(obj({'op': {'enum': ['call']}, 'agent': {'enum': list(callees)},
                             'task': {'type': 'string', 'minLength': 1, 'maxLength': 120},
                             'context': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
                            ('op', 'agent', 'task', 'context')))
    if role != 'main':
        result = {'summary': {'type': 'string', 'maxLength': 180}}
        recommendations = advice_cards if advice_cards is not None else cards
        if recommendations:
            result['action'] = {'oneOf': [obj({'op': {'enum': ['tool']},
                'name': {'enum': [name]}, 'args': card['parameters']}, ('op','name','args'))
                for name,card in recommendations.items()]}
        branches.append(obj({'op': {'enum': ['return']}, 'result': obj(result, ('summary',))}, ('op', 'result')))
    for branch in branches:
        branch['properties']['memory'] = {'type': 'string', 'maxLength': 300}
    if not branches:
        raise ValueError('no permitted operation for the current role')
    return {'oneOf': branches}


def close_thinking(inputs, tokenizer, torch):
    """Qwen3-VL-Thinking's template ignores enable_thinking=False; close its prefix."""
    tail = tokenizer.decode(inputs['input_ids'][0, -80:].tolist(), skip_special_tokens=False)
    if tail.rfind('<think>') <= tail.rfind('</think>') or not tail.endswith('<think>\n'):
        return inputs, False
    extra = torch.tensor([tokenizer.encode('\n</think>\n', add_special_tokens=False)],
                         dtype=inputs['input_ids'].dtype, device=inputs['input_ids'].device)
    inputs['input_ids'] = torch.cat([inputs['input_ids'], extra], 1)
    inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones_like(extra)], 1)
    if 'mm_token_type_ids' in inputs:
        inputs['mm_token_type_ids'] = torch.cat([inputs['mm_token_type_ids'], torch.zeros_like(extra)], 1)
    return inputs, True


def complete(policy, request):
    from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser, TokenEnforcer
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList
    from submission.json_boundary import complete_json_object
    from training.joint_policy import Sample

    torch = policy.torch
    started = time.monotonic()
    profiling = bool(getattr(policy, 'profile_inference', False))
    profile = {'allowed_s': 0., 'boundary_s': 0., 'allowed_calls': 0} if profiling else None
    stamp = time.monotonic()
    schema = request.get('response_schema')
    if not schema:
        raise ValueError('structured generation requires the current role/tool response schema')
    tokenizer = policy.processor.tokenizer
    if not hasattr(policy, '_json_tokenizer_data'):
        vocab_size = min(len(tokenizer), policy.model.get_output_embeddings().weight.shape[0])
        policy._json_tokenizer_data = tokenizer_data(tokenizer, vocab_size)
        print('STRUCTURED_DECODER_READY', 'vocab', vocab_size, flush=True)
    parser = JsonSchemaParser(schema, config=CharacterLevelParserConfig(
        max_consecutive_whitespaces=1, force_json_field_order=True, max_json_array_length=8))
    enforcer = TokenEnforcer(policy._json_tokenizer_data, parser)

    def allowed(batch, sent):
        if not profiling:return enforcer.get_allowed_tokens(sent.tolist()).allowed_tokens
        tick = time.monotonic()
        result = enforcer.get_allowed_tokens(sent.tolist()).allowed_tokens
        profile['allowed_s'] += time.monotonic()-tick
        profile['allowed_calls'] += 1
        return result
    if profiling:profile['schema_setup_s'] = time.monotonic()-stamp
    stamp = time.monotonic()
    inputs, closed = close_thinking(policy.encode(request), tokenizer, torch)
    if profiling:profile['encode_s'] = time.monotonic()-stamp
    stamp = time.monotonic()
    cpu_inputs = {k: v.detach().cpu().clone() for k, v in inputs.items()}
    if profiling:profile['experience_copy_s'] = time.monotonic()-stamp
    stamp = time.monotonic()
    inputs = inputs.to(policy.model.device)
    if profiling:profile['h2d_enqueue_s'] = time.monotonic()-stamp
    n = inputs['input_ids'].shape[1]

    class Boundary(StoppingCriteria):
        def __call__(self, ids, scores, **kwargs):
            tick = time.monotonic() if profiling else 0
            result = torch.tensor([complete_json_object(tokenizer.decode(row[n:], skip_special_tokens=True))
                                  for row in ids], device=ids.device, dtype=torch.bool)
            if profiling:profile['boundary_s'] += time.monotonic()-tick
            return result

    generation = GenerationConfig(max_new_tokens=request.get('max_tokens', 128), do_sample=True,
        temperature=policy.temperature, top_k=0, top_p=1., repetition_penalty=1.,
        eos_token_id=policy.model.generation_config.eos_token_id,
        pad_token_id=policy.model.generation_config.pad_token_id,
        use_cache=True, return_dict_in_generate=True, output_scores=True, disable_compile=True)
    policy.model.eval()
    stamp = time.monotonic()
    with torch.inference_mode():
        result = policy.model.generate(**inputs, generation_config=generation,
            prefix_allowed_tokens_fn=allowed, stopping_criteria=StoppingCriteriaList([Boundary()]))
    if profiling:profile['generate_wall_s'] = time.monotonic()-stamp
    stamp = time.monotonic()
    tokens = result.sequences[0, n:].detach().cpu().clone()
    if not len(tokens):
        raise ValueError('empty schema-constrained response')
    logps = torch.stack([score[0].float().log_softmax(-1)[int(token)].detach().cpu()
                         for score, token in zip(result.scores, tokens)])
    if profiling:profile['score_and_token_copy_s'] = time.monotonic()-stamp
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    valid = complete_json_object(text)
    policy.next_id += 1
    role = request.get('metadata', {}).get('agent_role', 'main')
    sample = Sample(policy.next_id, policy.version, role, cpu_inputs, tokens, logps)
    sample.response_schema = schema
    policy.samples.append(sample)
    response = {'_sample_id': sample.id, 'choices': [{'message': {'content': text},
                'finish_reason': 'stop' if valid else 'length'}],
                'usage': {'completion_tokens': len(tokens), 'prompt_tokens': n}}
    policy.calls.append({'request': request, 'response': response, 'sample_id': sample.id,
        'response_schema': schema,
        'policy_version': policy.version, 'role': role, 'generated_token_ids': tokens.tolist(),
        'behavior_logps': logps.tolist(), 'latency_s': time.monotonic()-started,
        'structured_decoding': {'library': 'lm-format-enforcer==0.11.3',
            'complete_json': valid, 'thinking_prefix_closed': closed,
            'mask_replay': True, 'probabilities': 'identical JSON support for sampling/current/old/reference PPO'}})
    if profiling:policy.calls[-1]['inference_profile'] = profile
    return response


def tokenizer_data(tokenizer, vocab_size):
    """Use LMFE's core API: its optional integration imports a removed HF symbol.

    Same prefix-decoding convention as upstream's MIT-licensed HF integration:
    https://github.com/noamgat/lm-format-enforcer/blob/main/lmformatenforcer/integrations/transformers.py
    """
    from lmformatenforcer import TokenEnforcerTokenizerData

    zero = tokenizer.encode('0', add_special_tokens=False)[-1]
    special = set(tokenizer.all_special_ids)
    pieces = []
    for token in range(vocab_size):
        if token in special:
            continue
        decoded = tokenizer.decode([zero, token])[1:]
        pieces.append((token, decoded, len(decoded) > len(tokenizer.decode([token]))))

    def decode(tokens):
        return tokenizer.decode(tokens).rstrip('\ufffd')

    return TokenEnforcerTokenizerData(pieces, decode, tokenizer.eos_token_id, False, vocab_size)
