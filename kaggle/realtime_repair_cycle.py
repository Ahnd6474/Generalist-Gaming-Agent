"""Policy1110 short SFT, independent MSE head and paired unpaused gameplay."""
import argparse
import copy
import json
from pathlib import Path


def run(cfg,out):
    import eval_inference
    from eval_inference import EvaluationPolicyView
    from restored_point_head import as_action,attach,refine,train_head,checkpoint_writer
    from pipeline_policy import make_policy
    from realtime_repair_harness import install_repair_agent
    import skill_runtime
    original=skill_runtime.install_classes
    def install(**kwargs):
        agent,toolbox=original(**kwargs);return install_repair_agent(agent),toolbox
    skill_runtime.install_classes=install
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
    from game_outcome_cycle import run as base
    from realtime_repair_data import load_records
    from realtime_repair_metrics import export
    def fit(p,records,validation,cfg,out):
        train_head(p,records,validation,cfg,out)
        checkpoint_writer(p,Path(out)/'checkpoints/sft-point-head',arm='realtime-point-mse',phase='before-target-mse',cfg=cfg)
        from target_motion_mse import train
        train(p,cfg,out)
    return base(cfg,out,data_loader=load_records,analysis_export=export,
        policy_factory=lambda c,d,checkpoint:attach(make_policy(c,d,checkpoint=checkpoint,resume=bool(c.get('resume_completed_batches'))),c),
        post_sft=fit,checkpoint_writer=checkpoint_writer)


if __name__=='__main__':
    from pipeline_common import dump
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--startup-check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.config.read_text());a.out.mkdir(parents=True,exist_ok=False)
    if a.startup_check:cfg['_startup_check']=True
    try:run(cfg,a.out)
    except BaseException as error:
        dump(a.out/'status.json',{'status':'failed','error':repr(error),'partial_checkpoints_retained':True,'ppo_enabled':False});raise
