"""Process-local Qwen3.5 text/image position compatibility for this training job."""

from __future__ import annotations


def add_mm_token_types(inputs, image_token_id=248056, video_token_id=248057):
    import torch

    input_ids = torch.as_tensor(inputs["input_ids"])
    existing = inputs.get("mm_token_type_ids")
    if existing is not None:
        try:
            if torch.as_tensor(existing).shape == input_ids.shape:
                return inputs
        except (TypeError, ValueError):
            pass
    # ms-swift 4.6.2 leaves these per-example lists unpadded in mixed-length
    # batches. Reconstruct token roles from the already padded token IDs.
    types = torch.zeros_like(input_ids)
    types[input_ids == image_token_id] = 1
    types[input_ids == video_token_id] = 2
    inputs["mm_token_type_ids"] = types
    return inputs


def install_qwen35_position_compat():
    from swift.template.templates.qwen import Qwen3_5Template

    if getattr(Qwen3_5Template._get_position_ids, "_gga_mm_compat", False):
        return
    original = Qwen3_5Template._get_position_ids

    def get_position_ids(self, inputs):
        return original(
            self, add_mm_token_types(inputs, self.image_token_id, self.video_token_id)
        )

    get_position_ids._gga_mm_compat = True
    Qwen3_5Template._get_position_ids = get_position_ids
