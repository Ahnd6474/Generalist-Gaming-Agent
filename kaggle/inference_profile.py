"""Short diagnostic forward-event profiling, separate from live scored games."""
import time


class ForwardProfile:
    def __init__(self,policy):
        self.policy=policy;self.rows=[];self.handles=[];self.active={}
    def __enter__(self):
        torch=self.policy.torch
        base=self.policy.model.get_base_model() if hasattr(self.policy.model,'get_base_model') else self.policy.model
        targets={'forward':base}
        if hasattr(getattr(base,'model',None),'visual'):targets['vision']=base.model.visual
        self.cuda=self.policy.model.device.type=='cuda'
        for name,module in targets.items():
            def pre(module,args,name=name):
                start=torch.cuda.Event(enable_timing=True) if self.cuda else None
                if start:start.record()
                self.active[name]=(time.monotonic(),start)
            def post(module,args,result,name=name):
                tick,start=self.active.pop(name)
                end=torch.cuda.Event(enable_timing=True) if self.cuda else None
                if end:end.record()
                self.rows.append((name,time.monotonic()-tick,start,end))
            self.handles.extend([module.register_forward_pre_hook(pre),module.register_forward_hook(post)])
        return self
    def __exit__(self,*args):
        for handle in self.handles:handle.remove()
        if self.cuda:self.policy.torch.cuda.synchronize()
        self.summary={}
        for name in ('forward','vision'):
            values=[r for r in self.rows if r[0]==name]
            self.summary[name+'_calls']=len(values)
            self.summary[name+'_cpu_wall_s']=sum(r[1] for r in values)
            if self.cuda:
                gpu=[r[2].elapsed_time(r[3])/1000 for r in values]
                self.summary[name+'_gpu_s']=sum(gpu)
                if gpu:self.summary[name+'_first_gpu_s']=gpu[0]
        # Vision is contained in first forward; never sum it into forward again.
        return False
