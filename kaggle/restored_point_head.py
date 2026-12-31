"""Independent continuous-coordinate MSE head on frozen post-SFT Qwen features."""
import copy
import json
from pathlib import Path
import random
import types


def as_action(value):
    if value.get('op')=='act':return {'op':'act','tool':value['tool'],'params':copy.deepcopy(value.get('params',{}))}
    if value.get('op')=='tool' and value.get('name') in {'click','move','drag','scroll','sequence'}:
        return {'op':'act','tool':value['name'],'params':copy.deepcopy(value['args'])}
    return None


def attach(policy,cfg):
    from transformers import AutoProcessor
    from training.point_head import PointHead
    from training.grounded_policy import GroundedQwenPolicy
    hidden=policy.model.config.text_config.hidden_size
    policy.point_head=PointHead(hidden).to(policy.model.device)
    policy.point_pixels=cfg.get('point_pixels',262144)
    policy.point_processor=AutoProcessor.from_pretrained(cfg['model'],local_files_only=True,
        max_pixels=policy.point_pixels,min_pixels=3136)
    policy.point_trained=False;policy.point_enabled=False;policy.point_updates=0;policy.point_calibration={}
    policy.point_features=types.MethodType(GroundedQwenPolicy.features,policy)
    policy.stats.update(point_head={'architecture':'visual-attention-offset-v1','initialization':'fresh-compatible-head; legacy weights unavailable',
        'trained':False,'enabled':False,'pixels':policy.point_pixels,'objective':'continuous normalized coordinate MSE',
        'trunk_gradient_from_mse':False,'automatic_tracking_coordinates_overridden':False})
    checkpoint=Path(cfg.get('initial_checkpoint',''))
    if (checkpoint/'point_head.json').is_file():
        from safetensors.torch import load_file
        from training.point_head import state_digest
        from training.joint_policy import parameter_digest
        from pipeline_common import sha
        meta=json.loads((checkpoint/'point_head.json').read_text())
        trunk_digest=policy.training_trunk_digest() if callable(getattr(policy,'training_trunk_digest',None)) else parameter_digest(policy.model)
        if meta['trunk_sha256']!=trunk_digest or meta['file_sha256']!=sha(checkpoint/'point_head.safetensors') or meta['pixels']!=policy.point_pixels or meta['language_pixels']!=policy.stats['max_pixels']:
            raise ValueError('coordinate head/trunk/preprocessing mismatch')
        policy.point_head.load_state_dict(load_file(checkpoint/'point_head.safetensors'))
        if state_digest(policy.point_head)!=meta['head_sha256']:raise ValueError('coordinate head state differs')
        policy.point_trained=meta['trained'];policy.point_enabled=meta.get('enabled',False)
        policy.point_updates=meta['updates'];policy.point_calibration=meta.get('calibration',{})
        policy.stats['point_head'].update(initialization='verified checkpoint restore',trained=policy.point_trained,enabled=policy.point_enabled)
    policy.motion_head_enabled=False
    if (checkpoint/'target_motion_head.json').is_file():
        from target_motion_mse import TargetMotionHead
        from safetensors.torch import load_file
        from pipeline_common import sha
        meta=json.loads((checkpoint/'target_motion_head.json').read_text())
        if meta['file_sha256']!=sha(checkpoint/'target_motion_head.safetensors'):raise ValueError('motion head checkpoint changed')
        policy.motion_head=TargetMotionHead().to(policy.model.device)
        policy.motion_head.load_state_dict(load_file(checkpoint/'target_motion_head.safetensors'))
        policy.motion_head_enabled=meta['enabled'];policy.stats['target_motion_mse']=meta['stats']
    return policy


def train_head(policy,records,validation,cfg,out):
    import torch
    from training.point_head import pack_features,point_loss,state_digest,viewport
    from human_sft_cycle import row_record
    from pipeline_common import dump
    from training.joint_policy import parameter_digest
    trunk_before=parameter_digest(policy.model);policy.optimizer.zero_grad(set_to_none=True)
    data=Path(cfg['outcome_input'])/'head-data'
    def read(split,limit):
        rows=[json.loads(l) for l in (data/(split+'.jsonl')).read_text().splitlines()]
        random.Random(cfg['sampling_seed']+20).shuffle(rows)
        result=[]
        for row in rows[:limit]:
            record=row_record(row,data);action=as_action(record['target']);slot=(('params',),'x','y')
            w,h=viewport(record['request']);params=action['params']
            feature=policy.point_features(record['request'],action,slot)
            result.append({**feature,'target':torch.tensor([params['x']/(w-1),params['y']/(h-1)]),
                'size':torch.tensor([w-1,h-1]),'id':row['id']})
            if len(result)%20==0:print('POINT_FEATURE_PROGRESS',split,len(result),min(limit,len(rows)),flush=True)
        return result
    training=read('train',cfg.get('point_train_limit',128));held=read('validation',cfg.get('point_validation_limit',48))
    if len(training)<32 or len(held)<12:raise ValueError('insufficient actually verified placement labels')
    device=policy.model.device;head=policy.point_head;initial=state_digest(head)
    def assess(items):
        head.eval()
        with torch.no_grad():
            xy,prob=head(*pack_features(items,device));truth=torch.stack([r['target'] for r in items]).to(device)
            size=torch.stack([r['size'] for r in items]).to(device);error=((xy-truth)*size).square().sum(-1).sqrt()
            return {'mse':float((xy-truth).square().mean()),'median_pixel_error':float(error.median()),
                'mean_pixel_error':float(error.mean()),'rows':len(items)}
    before=assess(held);best=before['mse'];best_state=copy.deepcopy(head.state_dict());history=[]
    optimizer=torch.optim.AdamW(head.parameters(),lr=cfg.get('point_learning_rate',.0005),weight_decay=.001)
    for epoch in range(cfg.get('point_epochs',150)):
        order=list(range(len(training)));random.Random(cfg['sampling_seed']+epoch).shuffle(order);losses=[]
        head.train()
        for offset in range(0,len(order),16):
            items=[training[i] for i in order[offset:offset+16]];packed=pack_features(items,device)
            xy,prob=head(*packed);truth=torch.stack([r['target'] for r in items]).to(device)
            loss,stats=point_loss(xy,prob,packed[2],truth,torch.ones(len(items),dtype=torch.bool,device=device),heatmap_weight=.005)
            if not torch.isfinite(loss):raise ValueError('non-finite coordinate head loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step();policy.point_updates+=1;losses.append(stats['mse'])
        score=assess(held);report={'epoch':epoch+1,'training_mse':sum(losses)/len(losses),'validation':score,'updates':policy.point_updates}
        history.append(report)
        if score['mse']<best:best=score['mse'];best_state=copy.deepcopy(head.state_dict())
        if epoch%10==0:print('POINT_MSE_PROGRESS',json.dumps(report),flush=True)
    head.load_state_dict(best_state);after=assess(held)
    changed=state_digest(head)!=initial
    policy.point_trained=changed and after['mse']<before['mse']
    policy.point_enabled=policy.point_trained and after['median_pixel_error']<=cfg.get('point_enable_median_px',48)
    policy.point_calibration={'maximum_adjustment_px':64,'minimum_max_patch_probability':.005,
        'ui_result_coordinates_preserved':True,'baseline_before':before,'validation_after':after}
    policy.stats['point_head'].update(trained=policy.point_trained,enabled=policy.point_enabled,updates=policy.point_updates,
        validation_before=before,validation_after=after,head_weights_changed=changed,calibration=policy.point_calibration)
    dump(Path(out)/'point-head-training.json',{'history':history,'training_rows':len(training),'validation_rows':len(held),
        'before':before,'after':after,'head_weights_changed':changed,'enabled':policy.point_enabled,
        'MSE_gradients_exercised':policy.point_updates>0,'ppo_enabled':False})
    if not policy.point_trained:raise ValueError('continuous coordinate MSE did not improve on held-out placements')
    if parameter_digest(policy.model)!=trunk_before:raise ValueError('head MSE unexpectedly changed language policy weights')


def refine(policy,action,obs,context):
    if not policy.point_enabled or not context or action.meta.get('visual_skill'):return action
    from training.point_head import pointer_slots,pack_features,apply_point
    from agent_runtime import payloads
    value={'op':'act','tool':action.tool,'params':copy.deepcopy(action.params)}
    if value!=context['action'] or action.tool!='click':return action
    request=context['request'];state,_,_=payloads(request['messages'])
    # Exact tool-return geometry is authoritative; a regression head must not
    # re-calibrate an already grounded UI result.
    for result in state.get('returned_results',[]):
        item=result.get('result',{})
        if result.get('tool')=='find_ui' and item.get('status')=='unique' and item.get('observed_frame')==obs.frame:return action
    # The current head is calibrated for static placement, not moving objects.
    if 'tower' not in obs.info.get('description','').lower():return action
    from ui_grounding import rectangles
    raw=action.params
    for region in rectangles(obs.image):
        x0,y0,x1,y1=region['box']
        if x1-x0<=.3*obs.info['width'] and y1-y0<=.15*obs.info['height'] and x0-3<=raw['x']<=x1+3 and y0-3<=raw['y']<=y1+3:return action
    torch=policy.torch;slot=pointer_slots(value)[0];features=policy.point_features(request,value,slot)
    policy.point_head.eval()
    with torch.no_grad():xy,prob=policy.point_head(*pack_features([features],policy.model.device))
    predicted=apply_point(value,slot,xy[0].cpu().tolist(),(obs.info['width'],obs.info['height']))
    p=value['params'];q=predicted['params'];distance=((p['x']-q['x'])**2+(p['y']-q['y'])**2)**.5
    accepted=distance<=policy.point_calibration['maximum_adjustment_px'] and float(prob.max())>=policy.point_calibration['minimum_max_patch_probability']
    proof={'raw':[p['x'],p['y']],'prediction':[q['x'],q['y']],'accepted':accepted,'adjustment_px':distance,
        'max_patch_probability':float(prob.max()),'head_updates':policy.point_updates,'source':'trained continuous MSE head'}
    context['call']['coordinate_head']=proof;action.meta['coordinate_head']=proof
    if accepted:action.params=predicted['params']
    return action


def save_head(policy,folder):
    if not policy.point_trained:return
    from safetensors.torch import save_file
    from training.point_head import state_digest
    from training.joint_policy import parameter_digest
    from pipeline_common import sha,dump
    folder=Path(folder)
    save_file({n:v.detach().cpu().contiguous() for n,v in policy.point_head.state_dict().items()},folder/'point_head.safetensors')
    dump(folder/'point_head.json',{'format':'gga-point-head-v1','hidden_size':policy.point_head.hidden_size,'width':policy.point_head.width,
        'pixels':policy.point_pixels,'language_pixels':policy.stats['max_pixels'],'trained':True,'enabled':policy.point_enabled,
        'updates':policy.point_updates,'head_sha256':state_digest(policy.point_head),'file_sha256':sha(folder/'point_head.safetensors'),
        'trunk_sha256':parameter_digest(policy.model),'calibration':policy.point_calibration,
        'label_units':'x/(original_width-1),y/(original_height-1)','ppo_compatible':False})
    if hasattr(policy,'motion_head'):
        save_file({n:v.detach().cpu().contiguous() for n,v in policy.motion_head.state_dict().items()},folder/'target_motion_head.safetensors')
        dump(folder/'target_motion_head.json',{'format':'gga-public-motion-native-mse-v1','enabled':policy.motion_head_enabled,
            'file_sha256':sha(folder/'target_motion_head.safetensors'),'stats':policy.stats['target_motion_mse'],
            'input':'two ordinary public patches + public track/ack features','private_truth_at_inference':False,'ppo_compatible':False})


def checkpoint_writer(policy,folder,**kwargs):
    from branch_experiment import save_checkpoint
    from pipeline_common import dump,sha
    path=save_checkpoint(policy,folder,**kwargs);save_head(policy,path)
    files={p.relative_to(path).as_posix():sha(p) for p in path.rglob('*') if p.is_file() and p.name!='checkpoint.json'}
    dump(path/'checkpoint.json',{'schema':'gga-branch-pilot-checkpoint-v1','files_sha256':files})
    return path
