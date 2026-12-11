"""vLLM Qwen4 QSA sparse decode: ``vllm.models.qwen4_exp.nvidia.ops.qsa.qsa_sparse_paged_attention``.

This is the kernel vLLM runs for Qwen4 full-attention layers on sm_90 / sm_120 (FlashInfer QSA is
sm_100-only). It reads the canonical paged cache directly: selected block IDs
(``inputs["qsa_blocks"]``, -1 padded) plus the open block's causal tail, so the problem must use
a block-structured variant (``sparse_block``). The sigmoid output gate is fed a constant +30
(sigmoid == 1.0 in fp32), leaving plain sparse attention to compare with the reference.
"""

from __future__ import annotations

from typing import Optional

import torch

from bench.ops.base import Ctx, OpAdapter, Problem, Runner, register


@register
class VllmQsaAttention(OpAdapter):
    backend = "vllm_qsa"
    ops = ("attn_decode",)
    kinds = ("gqa",)
    features = frozenset({"sparse"})
    requires = ("vllm", "triton")
    dtypes = ("bfloat16",)
    kv_dtypes = ("bfloat16",)
    phases = ("decode",)
    decode_q_len_1_only = True
    sm_min = (8, 0)

    def extra_check(self, ctx: Ctx) -> Optional[str]:
        g = ctx.geom
        if g is None or not g.sparse_block:
            return "vllm_qsa needs a QSA block-sparse variant (sparse_block)"
        if g.qk_dim != g.v_dim or g.qk_dim & (g.qk_dim - 1):
            return f"vllm_qsa needs equal power-of-two head dims (got {g.qk_dim}/{g.v_dim})"
        if ctx.wl.varlen:
            return "QSA block selection is built for equal seq lens"
        try:
            from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention  # noqa: F401
        except Exception as e:
            return f"vllm QSA kernel not importable: {type(e).__name__}: {e}"[:200]
        return None

    def prepare(self, p: Problem, graph: bool) -> Runner:
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

        x, g, dev = p.inputs, p.geom, p.ctx.device
        q = x["q"]
        T = q.shape[0]
        blocks = x["qsa_blocks"]
        positions = (x["seq_lens"].long() - 1).contiguous()
        token_to_req = torch.arange(T, dtype=torch.int32, device=dev)
        gate = torch.full_like(q, 30.0)
        out = torch.empty_like(q)

        def fn():
            qsa_sparse_paged_attention(
                q, x["k_cache"], x["v_cache"], blocks, x["page_table"], token_to_req,
                False, out, output_gate=gate, positions=positions,
                compress_ratio=g.sparse_block,
            )
            return out

        return Runner(fn=fn, meta={"block_topk": int(blocks.shape[1]),
                                   "compress_ratio": g.sparse_block,
                                   "selection_width": int(x["sel_pos"].shape[1])})
