"""Read-only policy1194 evaluation of explicit context recovery; no training."""
import argparse
import copy
import json
import os
from pathlib import Path
import zipfile


def install_view():
    import eval_inference
    from eval_inference import EvaluationPolicyView
    from restored_point_head import as_action,refine
    class PointEvaluationView(EvaluationPolicyView):
        @property
        def motion_head_enabled(self):return getattr(self.parent,'motion_head_enabled',False)
        def predict_target_motion(self,action,obs):
            from target_motion_mse import predict
            ack=obs.last_action;previous=getattr(self,'last_target_basis',None);key=(ack.get('received_frame'),ack.get('frame'))
            if previous is not None and ack.get('tool')=='click' and ack.get('ok') and key!=getattr(self,'last_target_ack',None):
                delay=(ack['frame']-previous)/obs.info.get('fps',20)
                if .05<=delay<=1.5:self.target_effect_delay=.4*getattr(self,'target_effect_delay',delay)+.6*delay
                self.last_target_ack=key
            delay=getattr(self,'target_effect_delay',action.meta.get('public_motion',{}).get('estimated_dispatch_delay_s',.2)+obs.info.get('grid_frames',4)/obs.info.get('fps',20))
            action.meta.setdefault('public_motion',{})['estimated_effect_delay_s']=delay
            self.last_target_basis=obs.frame
            return predict(self.parent,action,obs)
        def complete(self,request):
            response=super().complete(request)
            try:action=as_action(json.loads(response['choices'][0]['message']['content']))
            except ValueError:action=None
            self.point_context={'request':copy.deepcopy(request),'action':action,'call':self.calls[-1]} if action else None
            return response
        def refine(self,action,obs):return refine(self.parent,action,obs,getattr(self,'point_context',None))
    eval_inference.EvaluationPolicyView=PointEvaluationView
    return PointEvaluationView


def analyze(rows):
    records=[];physical={'click','move','press_key','sequence','hold_keys','key_down','key_up','drag','scroll'}
    waits=[(i,r) for i,r in enumerate(rows) if r['action'].get('meta',{}).get('context_recovery',{}).get('state')=='awaiting_fresh_observation']
    for index,row in waits:
        epoch=row['action']['meta']['context_recovery']['epoch'];later=rows[index+1:]
        resumed=next((r for r in later if any(c.get('context_recovery',{}).get('epoch')==epoch for c in r.get('calls',[]))),None)
        action=next((r for r in later if resumed and r['step']>=resumed['step'] and r['action']['tool'] in physical and r.get('execution',{}).get('ok')),None)
        records.append({'epoch':epoch,'wait_step':row['step'],'wait_frame':row['observation']['frame'],
            'resumed_step':resumed['step'] if resumed else None,'resumed_frame':resumed['observation']['frame'] if resumed else None,
            'fresh_observation':bool(resumed and resumed['observation']['frame']>row['observation']['frame']),
            'first_physical_step':action['step'] if action else None,'first_physical_tool':action['action']['tool'] if action else None})
    errors=[r['action'].get('meta',{}).get('error','') for r in rows]
    return {'recovery_events':records,'wait_count':len(waits),'resumed_count':sum(r['resumed_step'] is not None for r in records),
        'resumed_to_physical_count':sum(r['first_physical_step'] is not None for r in records),
        'all_resumes_fresh':all(r['fresh_observation'] for r in records),
        'context_overflow_fallbacks':sum('context exceeds budget' in e for e in errors),
        'blocked_steps':sum(r['action'].get('meta',{}).get('context_recovery',{}).get('state')=='blocked' for r in rows)}


def run(cfg,out,startup=False):
    from pipeline_common import dump,sha,episode_metrics
    from context_experiment import setup
    rollout,environment=setup(cfg,check_model_environment=not startup)
    root=Path(cfg['recovery_input']);spec=json.loads((root/'recovery-input-manifest.json').read_text())
    if sha(root/'recovery-input-manifest.json')!=cfg['recovery_input_sha256']:raise ValueError('wrong recovery Input')
    for name,digest in spec['files_sha256'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p)!=digest:raise ValueError('recovery Input changed: '+name)
    if cfg.get('ppo_enabled') is not False:raise ValueError('PPO held')
    dump(out/'environment.json',environment)
    if startup:
        dump(out/'startup-check.json',{'passed':True,'policy':1194,'cases':len(cfg['recovery_cases']),'training':False});return
    from frozen_policy import FrozenPolicy
    from frozen_checkpoint_audit import attach_training_digest
    from restored_point_head import attach
    from offline_ocr import prepare_input,OCRProcess
    import torch
    if 'RTX PRO 6000' not in torch.cuda.get_device_name(0).upper():raise ValueError('retain approved hardware')
    p=FrozenPolicy(cfg['model'],root/'checkpoint',1194);p.stats.update(max_pixels=65536)
    manifest=attach_training_digest(p,root/'checkpoint')
    cfg['initial_checkpoint']=str(root/'checkpoint');p=attach(p,cfg);p.context_recovery_enabled=True
    for module in [p.point_head,p.motion_head]:
        module.eval()
        for param in module.parameters():param.requires_grad_(False)
    before_digest=p.digest()
    if manifest['digest']!=spec['policy_digest']:raise ValueError('wrong policy1194 adapter')
    print('CONTEXT_RECOVERY_MODEL_READY',json.dumps({'policy':1194,'digest':manifest['digest'],'frozen_serialization_digest':before_digest,'training':False}),flush=True)
    View=install_view()
    import skill_runtime
    from realtime_repair_harness import install_repair_agent
    Agent,Toolbox=skill_runtime.install_classes(preserve_controllers=True)
    original_install=skill_runtime.install_classes
    def install(**kw):
        cls,box=original_install(**kw);return install_repair_agent(cls),box
    skill_runtime.install_classes=install
    bundle,site=prepare_input(cfg['input_root'],out/'perception-worker',manifest_sha256=cfg['perception_manifest_sha256'])
    summaries=[];baseline=json.loads((root/'baseline.json').read_text());zip_folders=[]
    with OCRProcess(__import__('sys').executable,bundle,site_dir=site) as ocr:
        for case in cfg['recovery_cases']:
            game,seed=case['game'],case['seed'];name=f'recovery-{game}-{seed}'
            os.environ['GGA_CONTEXT_RECOVERY_DIR']=str(out/name/'context-recovery')
            view=View(p,case['sampling_seed']);view.context_episode_blocked=False
            BaseGame=rollout.Game
            class AbortableGame(BaseGame):
                def is_terminal(self):return bool(view.context_episode_blocked) or super().is_terminal()
            rollout.Game=AbortableGame
            cls,box=skill_runtime.install_classes(ocr=ocr,preserve_controllers=True);rollout.MotorDelegatingAgent=cls
            ecfg={**cfg['rollout'],'seconds':case['seconds'],'heldout_games':cfg['eval_games'],'eval_seeds':[seed],
                'train_games':cfg['train_games'],'train_seeds':[],'sampling_seed':case['sampling_seed']}
            try:
                try:ep,_,_=rollout.play_aligned_episode(view,out,ecfg,game_id=game,seed=seed,label=name,learn=False)
                except Exception:
                    if not view.context_episode_blocked:raise
                    ep=json.loads((out/name/'episode.json').read_text())
            finally:rollout.Game=BaseGame
            if view.context_episode_blocked:ep.update(status='context_unrecoverable',context_blocked=True)
            elif ep.get('status')!='complete':raise ValueError('game driver failed: '+name)
            dump(out/name/'episode.json',ep)
            rows=[json.loads(l) for l in (out/name/'transitions.jsonl').read_text().splitlines()]
            metrics=episode_metrics(out/name);old=next(r for r in baseline if r['game']==game and r['seed']==seed)
            recovery=analyze(rows);summary={'game':game,'seed':seed,'baseline':old,'after':metrics,**recovery}
            if view.context_episode_blocked:summary['after']['reward_valid']=False
            summaries.append(summary);zip_folders.append(out/name)
            dump(out/'recovery-results.json',{'cases':summaries,'policy':1194,'training':False,'PPO_enabled':False})
            print('CONTEXT_RECOVERY_CASE',json.dumps({'game':game,'seed':seed,'raw_before':old['raw_score'],'raw_after':metrics['raw_score'],**recovery}),flush=True)
    if p.digest()!=before_digest or p.training_trunk_digest()!=manifest['digest']:raise ValueError('evaluation changed policy weights')
    with zipfile.ZipFile(out/'recovery-traces.zip','w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for folder in zip_folders:
            for path in folder.rglob('*'):
                if path.is_file():z.write(path,path.relative_to(out).as_posix())
    dump(out/'status.json',{'status':'complete','cases':len(summaries),'policy':1194,'weights_unchanged':True,
        'policy_digest':manifest['digest'],'frozen_serialization_digest':before_digest,'training':False,'ppo_enabled':False,'blocked_cases':sum(r['blocked_steps']>0 for r in summaries)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--startup-check',action='store_true');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    try:run(json.loads(a.config.read_text()),a.out,a.startup_check)
    except BaseException as error:
        from pipeline_common import dump
        dump(a.out/'status.json',{'status':'failed','error':repr(error),'training':False,'ppo_enabled':False});raise
