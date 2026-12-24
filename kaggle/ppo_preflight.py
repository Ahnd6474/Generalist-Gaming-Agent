"""Check real generation/PPO probability and gradient paths without updating weights."""
from __future__ import annotations

import base64
import copy
import math


def request_from_row(row, root):
    from agent_runtime import format_request
    from train_multigame import inside

    messages=copy.deepcopy(row['messages'])
    for message in messages:
        if not isinstance(message['content'],list):
            continue
        for part in message['content']:
            if part.get('type')=='image':
                raw=inside(root,part['path']).read_bytes()
                part.clear()
                part.update(type='image_url',image_url={'url':'data:image/jpeg;base64,'+base64.b64encode(raw).decode()})
    if row.get('interaction_harness'):
        from structured_actions import validate_target
        validate_target(row['target'],row['response_schema'])
        return {'messages':messages,'metadata':copy.deepcopy(row['request_metadata']),
            'response_schema':copy.deepcopy(row['response_schema']),'max_tokens':192,
            'chat_template_kwargs':{'enable_thinking':False}}
    return format_request({'messages':messages,'metadata':{'agent_role':row['role']},'max_tokens':192})


def verify(policy, request):
    from masked_policy import categorical_kl
    from submission.json_boundary import complete_json_object
    from training.joint_policy import parameter_digest

    torch=policy.torch
    before=parameter_digest(policy.model)
    rng=(torch.get_rng_state(),torch.cuda.get_rng_state_all())
    saved_id=policy.next_id
    start_samples,start_calls=len(policy.samples),len(policy.calls)
    results=[]
    try:
        policy.anchor.snapshot()
        for _ in range(2):
            response=policy.complete(copy.deepcopy(request))
            sample=policy.samples[-1]
            if not complete_json_object(response['choices'][0]['message']['content']):
                raise ValueError('preflight response did not complete JSON')
            old=policy.anchor.distribution(sample,training=True)
            ref=policy.reference.distribution(sample)
            current=policy.log_distribution(sample,training=True)
            selected=old.gather(-1,sample.tokens.to(old.device)[:,None]).squeeze(-1).detach().cpu()
            delta=(selected-sample.old_logps).abs()
            if delta.mean().item()>.15 or delta.max().item()>1:
                raise ValueError('GPU masked behavior/old-policy probability mismatch')
            kl=categorical_kl(current,ref.to(current.device)).mean()
            token_logp=current.gather(-1,sample.tokens.to(current.device)[:,None]).squeeze(-1)
            # Gradient plumbing only: no synthetic reward and no optimizer step.
            loss=-token_logp.mean()+.02*kl
            policy.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([p for p in policy.model.parameters() if p.requires_grad],1,error_if_nonfinite=True)
            if not math.isfinite(float(norm)):
                raise ValueError('nonfinite schema-masked gradient')
            results.append({'tokens':sample.tokens.numel(),'mean_logp_error':delta.mean().item(),
                            'max_logp_error':delta.max().item(),'reference_kl':kl.detach().item(),
                            'gradient_norm':float(norm)})
            del old,ref,current,loss
        policy.reference.verify()
    finally:
        policy.optimizer.zero_grad(set_to_none=True)
        policy.reference.activate_default()
        torch.set_rng_state(rng[0]);torch.cuda.set_rng_state_all(rng[1])
        policy.next_id=saved_id
        del policy.samples[start_samples:]
        del policy.calls[start_calls:]
    if parameter_digest(policy.model)!=before:
        raise ValueError('probability preflight changed weights')
    return {'status':'passed','calls':results,'weights_sha256':before,
            'no_optimizer_update':True,'synthetic_rewards_used':False,'source':'fresh training screenshot'}
