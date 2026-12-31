"""Inference-only batched Qwen decoding; no training tensors or vocabulary scores.

Each request owns its sampler RNG and JSON parser. Environment concurrency never
shares the main/sub-agent stack or permits multiple outstanding calls per game.
"""
from __future__ import annotations


class EvaluationPolicyView:
    """Read-only decoder state sharing learner weights, with no PPO experience."""
    supports_tool_ppo=False

    def __init__(self,parent,seed):
        self.parent=parent;self.torch=parent.torch;self.model=parent.model;self.processor=parent.processor
        self.temperature=parent.temperature;self.version=parent.version;self.next_id=0
        self.samples=[];self.calls=[];self.seed=seed;self.call_index=0
        self.context_recovery_enabled=bool(getattr(parent,'context_recovery_enabled',False))
        if hasattr(parent,'_json_tokenizer_data'):self._json_tokenizer_data=parent._json_tokenizer_data
        self.model.eval()

    def encode(self,request):return self.parent.encode(request)

    def complete(self,request):
        import hashlib
        self.call_index+=1
        seed=int.from_bytes(hashlib.sha256(f'{self.seed}:{self.call_index}'.encode()).digest()[:8],'little')%(2**63-1)
        return complete_batch(self,[request],[seed])[0][0]

import time
from dataclasses import dataclass


@dataclass
class EvaluationSample:
    id: int
    version: int
    role: str
    tokens: object
    inputs: object = None
    old_logps: object = None


def merge_inputs(items, torch, pad_id):
    """Left-pad text and concatenate Qwen image patches in request order."""
    keys=set().union(*(set(x) for x in items))
    supported={'input_ids','attention_mask','mm_token_type_ids','token_type_ids',
               'pixel_values','image_grid_thw','pixel_values_videos','video_grid_thw'}
    if keys-supported:raise ValueError('unhandled multimodal batch fields: '+str(keys-supported))
    width=max(x['input_ids'].shape[1] for x in items);out={}
    for key in keys:
        if key in {'input_ids','attention_mask','mm_token_type_ids','token_type_ids'}:
            rows=[]
            for x in items:
                v=x.get(key)
                if v is None:
                    v=torch.zeros_like(x['input_ids']) if key!='attention_mask' else torch.ones_like(x['input_ids'])
                rows.append(torch.nn.functional.pad(v,(width-v.shape[1],0),value=pad_id if key=='input_ids' else 0))
            out[key]=torch.cat(rows,dim=0)
        else:
            values=[x[key] for x in items if key in x]
            if any(not torch.is_tensor(v) for v in values):raise ValueError('non-tensor image processor field: '+key)
            out[key]=torch.cat(values,dim=0)
    return out


def complete_batch(policy, requests, seeds):
    import torch
    from transformers import GenerationConfig,LogitsProcessor,LogitsProcessorList,StoppingCriteria,StoppingCriteriaList
    from lmformatenforcer import CharacterLevelParserConfig,JsonSchemaParser,TokenEnforcer
    from structured_actions import close_thinking,tokenizer_data
    from submission.json_boundary import complete_json_object

    if getattr(policy,'supports_tool_ppo',False):raise ValueError('evaluation decoder cannot capture PPO experience')
    if not requests or len(requests)!=len(seeds):raise ValueError('one sampling seed per request required')
    start=time.monotonic();tokenizer=policy.processor.tokenizer;device=policy.model.device
    profile={'allowed_s':0.,'allowed_calls':0,'boundary_s':0.,'sampler_enqueue_s':0.}
    tick=time.monotonic()
    if not hasattr(policy,'_json_tokenizer_data'):
        policy._json_tokenizer_data=tokenizer_data(tokenizer,min(len(tokenizer),policy.model.get_output_embeddings().weight.shape[0]))
    enforcers=[]
    for request in requests:
        if not request.get('response_schema'):raise ValueError('current JSON schema required')
        enforcers.append(TokenEnforcer(policy._json_tokenizer_data,JsonSchemaParser(request['response_schema'],
            config=CharacterLevelParserConfig(max_consecutive_whitespaces=1,force_json_field_order=True,max_json_array_length=8))))
    profile['schema_setup_s']=time.monotonic()-tick;tick=time.monotonic()
    encoded=[];closed=[];lengths=[]
    for request in requests:
        value,was_closed=close_thinking(policy.encode(request),tokenizer,torch)
        encoded.append(value);closed.append(was_closed);lengths.append(value['input_ids'].shape[1])
    profile['encode_s']=time.monotonic()-tick;tick=time.monotonic()
    pad=policy.model.generation_config.pad_token_id
    if pad is None:pad=tokenizer.eos_token_id
    inputs=merge_inputs(encoded,torch,pad);profile['batch_merge_s']=time.monotonic()-tick;tick=time.monotonic()
    inputs={k:v.to(device) for k,v in inputs.items()}
    profile['h2d_enqueue_s']=time.monotonic()-tick;n=inputs['input_ids'].shape[1]
    limits=[r.get('max_tokens',128) for r in requests];finished=[False]*len(requests);sizes=[None]*len(requests)
    generators=[torch.Generator(device=device).manual_seed(int(seed)) for seed in seeds]
    eos=policy.model.generation_config.eos_token_id
    stop_id=eos[0] if isinstance(eos,list) else eos
    if stop_id is None:stop_id=pad

    def allowed(batch,sent):
        tick=time.monotonic()
        result=[stop_id] if finished[batch] else enforcers[batch].get_allowed_tokens(sent.tolist()).allowed_tokens
        profile['allowed_s']+=time.monotonic()-tick;profile['allowed_calls']+=1
        return result

    class IndependentSampling(LogitsProcessor):
        def __call__(self,ids,scores):
            tick=time.monotonic();forced=torch.full_like(scores,float('-inf'))
            for row,generator in enumerate(generators):
                if finished[row]:forced[row,stop_id]=0.;continue
                probabilities=(scores[row].float()/policy.temperature).softmax(-1)
                chosen=torch.multinomial(probabilities,1,generator=generator)
                forced[row].scatter_(0,chosen,0.)
            profile['sampler_enqueue_s']+=time.monotonic()-tick
            return forced

    class Boundary(StoppingCriteria):
        def __call__(self,ids,scores,**kwargs):
            tick=time.monotonic()
            # One batched transfer, retaining each row's first completion length.
            generated=ids[:,n:].tolist()
            for row,tokens in enumerate(generated):
                if finished[row]:continue
                if complete_json_object(tokenizer.decode(tokens,skip_special_tokens=True)) or len(tokens)>=limits[row]:
                    finished[row]=True;sizes[row]=len(tokens)
            profile['boundary_s']+=time.monotonic()-tick
            return torch.tensor(finished,device=ids.device,dtype=torch.bool)

    # Sampling is performed above with independent generators, then argmax selects
    # that exact sampled token. This is evaluation-only, not PPO log-prob capture.
    generation=GenerationConfig(max_new_tokens=max(limits),do_sample=False,
        eos_token_id=eos,pad_token_id=pad,use_cache=True,return_dict_in_generate=False,
        output_scores=False,disable_compile=True)
    tick=time.monotonic();policy.model.eval()
    with torch.inference_mode():
        output=policy.model.generate(**inputs,generation_config=generation,prefix_allowed_tokens_fn=allowed,
            logits_processor=LogitsProcessorList([IndependentSampling()]),stopping_criteria=StoppingCriteriaList([Boundary()]))
    profile['generate_wall_s']=time.monotonic()-tick;tick=time.monotonic()
    generated=output[:,n:].detach().cpu();responses=[];records=[]
    for row,request in enumerate(requests):
        tokens=generated[row,:(sizes[row] or limits[row])].clone()
        text=tokenizer.decode(tokens,skip_special_tokens=True);valid=complete_json_object(text)
        policy.next_id+=1;role=request.get('metadata',{}).get('agent_role','main')
        sample=EvaluationSample(policy.next_id,policy.version,role,tokens)
        policy.samples.append(sample)
        response={'_sample_id':sample.id,'choices':[{'message':{'content':text},'finish_reason':'stop' if valid else 'length'}],
            'usage':{'completion_tokens':len(tokens),'prompt_tokens':lengths[row]}}
        record={'request':request,'response':response,'sample_id':sample.id,'policy_version':policy.version,
            'context_budget':request.get('metadata',{}).get('context_budget'),
            'role':role,'generated_token_ids':tokens.tolist(),'behavior_logps':None,
            'response_schema':request['response_schema'],'evaluation_only':True,'sampling_seed':int(seeds[row]),
            'structured_decoding':{'complete_json':valid,'thinking_prefix_closed':closed[row],
                'sampling':'schema masked; per-request multinomial; top_p=1, top_k=0',
                'mask_replay':False},'batch_size':len(requests)}
        responses.append(response);records.append(record)
    profile['decode_and_copy_s']=time.monotonic()-tick;profile['total_s']=time.monotonic()-start
    profile['batch_size']=len(requests);profile['generated_tokens']=sum(r['usage']['completion_tokens'] for r in responses)
    for record in records:record.update(latency_s=profile['total_s'],inference_profile=dict(profile))
    policy.calls.extend(records)
    return responses,records
