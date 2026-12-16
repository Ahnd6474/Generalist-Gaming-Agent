"""Opt-in, process-local Qwen3.5 FLA kernels for isolated evaluation."""

_original = None


def install():
    global _original
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    # Transformers forwards unrelated generation kwargs that its native fallback
    # ignores. Do not pass those through FLA's dispatch decorators.
    def chunk(
        q,
        k,
        v,
        *,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
        **ignored,
    ):
        return chunk_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
        )

    def recurrent(
        q,
        k,
        v,
        *,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
        **ignored,
    ):
        return fused_recurrent_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
        )

    if _original is None:
        _original = (
            qwen.torch_chunk_gated_delta_rule,
            qwen.torch_recurrent_gated_delta_rule,
        )
    qwen.torch_chunk_gated_delta_rule = chunk
    qwen.torch_recurrent_gated_delta_rule = recurrent
    return {
        "chunk": chunk_gated_delta_rule.__module__,
        "recurrent": fused_recurrent_gated_delta_rule.__module__,
    }


def restore():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    if _original is not None:
        qwen.torch_chunk_gated_delta_rule, qwen.torch_recurrent_gated_delta_rule = (
            _original
        )
