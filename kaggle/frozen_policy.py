"""A read-only real Qwen policy for online harness experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class FrozenPolicy:
    supports_tool_ppo=False

    def __init__(self,model_path,checkpoint,version=712):
        import torch
        from transformers import AutoModelForImageTextToText,AutoProcessor,BitsAndBytesConfig
        from peft import PeftModel
        self.torch=torch
        self.processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,max_pixels=65536,min_pixels=3136)
        base=AutoModelForImageTextToText.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,
            device_map={'':'cuda:0'},attn_implementation='sdpa',use_kernels=False,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
        self.model=PeftModel.from_pretrained(base,Path(checkpoint)/'adapter',is_trainable=False,local_files_only=True)
        for p in self.model.parameters():p.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m,torch.nn.Dropout):m.p=0.
        self.model.eval()
        actual=json.loads((Path(checkpoint)/'policy.json').read_text())['policy_version']
        if actual!=version:raise ValueError('wrong policy checkpoint')
        self.version=actual
        self.temperature=.6
        self.next_id=0
        self.calls=[];self.samples=[]
        self.request_filter=None;self.response_observer=None
        self.stats={'read_only':True,'policy_version':version,'temperature':.6,'optimizer_created':False}

    def encode(self,request):
        from training.joint_policy import JointQwenPolicy
        from context_budget import encode_with_budget
        return encode_with_budget(request,lambda value:JointQwenPolicy.encode(self,value),8192)

    def complete(self,request):
        from structured_actions import complete
        adapted=self.request_filter(request) if self.request_filter else request
        response=complete(self,adapted)
        if self.response_observer:self.response_observer(request,adapted,response)
        return response

    def digest(self):
        from peft import get_peft_model_state_dict
        h=hashlib.sha256()
        for name,tensor in sorted(get_peft_model_state_dict(self.model).items()):
            h.update(name.encode());h.update(tensor.detach().cpu().contiguous().view(self.torch.uint8).numpy().tobytes())
        return h.hexdigest()
