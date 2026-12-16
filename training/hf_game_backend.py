"""Direct Transformers backend for isolated game evaluation (no ms-swift patches)."""

import base64
import contextlib
import io
import re
import time


class HFGameBackend:
    def __init__(
        self, model_path, adapter, *, revision=None, quantize=True, max_pixels=196608
    ):
        import torch
        from peft import PeftModel
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
        )

        self.torch = torch
        fast_attention = None
        if __import__("os").environ.get("GGA_EVAL_FLA") == "1":
            from .graph_fast_attention import install

            fast_attention = install()
        self.calls = []
        self.processor = AutoProcessor.from_pretrained(
            model_path, revision=revision, max_pixels=max_pixels
        )
        kwargs = {
            "revision": revision,
            "dtype": torch.bfloat16,
            "device_map": {"": "cuda:0"},
            "attn_implementation": "sdpa",
            "use_kernels": False,
        }
        if quantize:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
        self.model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        self.model.eval()
        self.model.generation_config.use_cache = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.quantize = quantize
        self.base_only = False
        self.stats = {
            "quantization": "nf4" if quantize else "bfloat16",
            "model": str(model_path),
            "revision": revision,
            "adapter": str(adapter),
            "cache": True,
            "max_pixels": max_pixels,
            "response_boundary": "complete-json-object-v1",
            "fast_attention": fast_attention,
        }

    def warmup(self, request):
        try:
            return self.complete(request)
        except Exception as exc:
            if self.stats.get("fast_attention") is None:
                raise
            from .graph_fast_attention import restore

            restore()
            self.stats["fast_attention_fallback"] = type(exc).__name__
            self.stats["fast_attention"] = None
            self.torch.cuda.empty_cache()
            # Selection happens before any game clocks or paired comparisons.
            return self.complete(request)

    def complete(self, request):
        try:
            return self._complete(request)
        except Exception as exc:
            import traceback

            errors = getattr(self, "_reported_errors", set())
            if type(exc).__name__ not in errors:
                traceback.print_exc()
                errors.add(type(exc).__name__)
                self._reported_errors = errors
            if isinstance(exc, self.torch.cuda.OutOfMemoryError):
                self.torch.cuda.empty_cache()
            raise

    def _complete(self, request):
        from PIL import Image

        messages = []
        for m in request["messages"]:
            content = m["content"]
            if isinstance(content, list):
                parts = []
                for item in content:
                    if item["type"] == "image_url":
                        data = item["image_url"]["url"]
                        if not data.startswith("data:image/"):
                            raise ValueError("only inline images accepted")
                        im = Image.open(
                            io.BytesIO(base64.b64decode(data.split(",", 1)[1]))
                        ).convert("RGB")
                        parts.append({"type": "image", "image": im})
                    elif item["type"] == "text":
                        parts.append({"type": "text", "text": item["text"]})
                content = parts
            messages.append({"role": m["role"], "content": content})
        kwargs = request.get("chat_template_kwargs", {"enable_thinking": False})
        started = time.monotonic()
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **kwargs,
        )
        inputs = inputs.to(self.model.device)
        limit = request.get("max_tokens", 128)
        from transformers import StoppingCriteria, StoppingCriteriaList

        from submission.json_boundary import complete_json_object

        processor = self.processor
        prompt_length = inputs["input_ids"].shape[1]
        torch = self.torch

        class JsonBoundary(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                done = [
                    complete_json_object(
                        processor.decode(row[prompt_length:], skip_special_tokens=True)
                    )
                    for row in input_ids
                ]
                return torch.tensor(done, dtype=torch.bool, device=input_ids.device)

        with (
            self.torch.inference_mode(),
            (
                self.model.disable_adapter()
                if self.base_only
                else contextlib.nullcontext()
            ),
        ):
            generated = self.model.generate(
                **inputs,
                max_new_tokens=limit,
                stopping_criteria=StoppingCriteriaList([JsonBoundary()]),
                do_sample=False,
                use_cache=True,
                disable_compile=True,
            )
        ids = generated[0, inputs["input_ids"].shape[1] :]
        raw = self.processor.decode(ids, skip_special_tokens=True)
        content = re.sub(r"^\s*<think>.*?</think>\s*", "", raw, flags=re.DOTALL)
        response = {
            "choices": [
                {
                    "message": {"content": content},
                    "finish_reason": "stop"
                    if complete_json_object(raw)
                    else "length"
                    if len(ids) >= limit
                    else "stop",
                }
            ],
            "usage": {
                "completion_tokens": len(ids),
                "prompt_tokens": inputs["input_ids"].shape[1],
            },
        }
        self.stats["peak_reserved_gib"] = (
            self.torch.cuda.max_memory_reserved() / 1024**3
        )
        self.calls.append(
            {
                "request": request,
                "response": response,
                "raw": raw,
                "generated_token_ids": ids.detach().cpu().tolist(),
                "latency_s": time.monotonic() - started,
            }
        )
        return response
