"""FlashInfer MXFP4 MoE on Hopper (SGLang ``--moe-runner-backend flashinfer_mxfp4`` on sm_90).

Two kernels, both ``flashinfer.fused_moe.cutlass_fused_moe(use_w4_group_scaling=True)``:

* ``flashinfer_mxfp4``      -- W4A16: MXFP4 weights x BF16 activations (SGLang default precision).
* ``flashinfer_mxfp4_w4a8`` -- Humming W4A8: MXFP4 weights x FP8 activations
  (SGLang ``--flashinfer-mxfp4-moe-precision fp8``).

Weight preparation mirrors ``Mxfp4MoEMethod._process_weights_for_sm90_cutlass``: ``[up; gate]``
halves, hidden and intermediate padded to 128, then the SM90 mixed-GEMM byte / scale interleave.
``build_moe`` snaps the problem's BF16 expert weights onto the MXFP4 grid, so quantizing them here
is lossless and the shared fp32 reference stays valid.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from bench.ops.base import Ctx, OpAdapter, Problem, Runner, Tol, register

BLOCK = 32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MID = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m


def mxfp4_quantize(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``[..., K]`` float -> (packed E2M1 ``[..., K/2]`` uint8, E8M0 scales ``[..., K/32]`` uint8).

    Element ``2j`` goes to the low nibble of byte ``j`` (FlashInfer / OCP MX order). All-zero
    blocks reuse the tensor's first scale so padding never widens the exponent range.
    """
    *lead, k = w.shape
    assert k % BLOCK == 0, f"K={k} is not a multiple of {BLOCK}"
    blk = w.float().reshape(*lead, k // BLOCK, BLOCK)
    amax = blk.abs().amax(-1, keepdim=True)
    # Largest element lands in [4, 8) before clamping to the E2M1 max of 6.
    exp = (torch.floor(torch.log2(amax.clamp_min(2.0**-126))) - 2).clamp(-127, 127)
    mag = (blk.abs() / torch.exp2(exp)).clamp_max(6.0)
    mid = torch.tensor(_E2M1_MID, device=w.device)
    code = torch.bucketize(mag, mid).to(torch.uint8)
    code |= (blk < 0).to(torch.uint8) << 3
    code = code.reshape(*lead, k)
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    scale = (exp.squeeze(-1) + 127).to(torch.uint8)
    zero = amax.squeeze(-1) == 0
    if zero.any() and not zero.all():
        scale = torch.where(zero, scale[~zero][0], scale)
    return packed.contiguous(), scale.contiguous()


def mxfp4_dequantize(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1 + tuple(-v for v in _E2M1), device=packed.device)
    code = torch.stack([packed & 0x0F, packed >> 4], dim=-1).reshape(*packed.shape[:-1], -1)
    vals = lut[code.long()]
    s = torch.exp2(scale.float() - 127.0).repeat_interleave(BLOCK, dim=-1)
    return vals * s


def snap_mxfp4(w: torch.Tensor) -> torch.Tensor:
    """Round ``[E, N, K]`` weights onto the MXFP4 grid (exact in bf16/fp16), one expert at a time."""
    if w.shape[-1] % BLOCK:
        return w
    out = torch.empty_like(w)
    for ex in range(w.shape[0]):
        out[ex] = mxfp4_dequantize(*mxfp4_quantize(w[ex])).to(w.dtype)
    return out


def _sm90_helpers():
    from flashinfer.fused_moe import (
        interleave_moe_scales_for_sm90_mixed_gemm,
        interleave_moe_weights_for_sm90_mixed_gemm,
    )

    return interleave_moe_weights_for_sm90_mixed_gemm, interleave_moe_scales_for_sm90_mixed_gemm


class Sm90Mxfp4Moe:
    """Prepared MXFP4 experts for ``cutlass_fused_moe`` on sm_90.

    ``w13`` is ``[E, 2I, H]`` in (gate; up) order, ``w2`` is ``[E, H, I]`` (the bench layout).
    """

    def __init__(self, w13: torch.Tensor, w2: torch.Tensor, precision: str = "bf16"):
        assert precision in ("bf16", "fp8")
        e, two_i, h = w13.shape
        i = two_i // 2
        hp, ip = _round_up(h, 128), _round_up(i, 128)
        dev = w13.device
        self.precision, self.hidden, self.padded_hidden = precision, h, hp
        w1q = torch.empty(e, 2 * ip, hp // 2, dtype=torch.uint8, device=dev)
        w1s = torch.empty(e, 2 * ip, hp // BLOCK, dtype=torch.uint8, device=dev)
        w2q = torch.empty(e, hp, ip // 2, dtype=torch.uint8, device=dev)
        w2s = torch.empty(e, hp, ip // BLOCK, dtype=torch.uint8, device=dev)
        for ex in range(e):
            w31 = torch.zeros(2 * ip, hp, dtype=w13.dtype, device=dev)
            w31[:i, :h] = w13[ex, i:]
            w31[ip : ip + i, :h] = w13[ex, :i]
            w1q[ex], w1s[ex] = mxfp4_quantize(w31)
            w2e = torch.zeros(hp, ip, dtype=w2.dtype, device=dev)
            w2e[:h, :i] = w2[ex]
            w2q[ex], w2s[ex] = mxfp4_quantize(w2e)
            del w31, w2e

        if precision == "fp8":
            from flashinfer.fused_moe import preprocess_moe_weights_for_sm90_mixed_gemm_humming

            self.w1, s1, r1 = preprocess_moe_weights_for_sm90_mixed_gemm_humming(w1q, w1s)
            self.w2, s2, r2 = preprocess_moe_weights_for_sm90_mixed_gemm_humming(w2q, w2s)
            self.quant_scales = [
                s1.view(torch.int32),
                (r1 * 64.0).contiguous(),
                torch.ones((), dtype=torch.float32, device=dev),
                s2.view(torch.int32),
                (r2 * 64.0).contiguous(),
            ]
        else:
            il_w, il_s = _sm90_helpers()
            self.w1, self.w2 = il_w(w1q, "fp4"), il_w(w2q, "fp4")
            self.quant_scales = [
                il_s(w1s, group_size=BLOCK).view(torch.int32),
                il_s(w2s, group_size=BLOCK).view(torch.int32),
            ]
        self.meta = {
            "kernel": "flashinfer.cutlass_fused_moe(use_w4_group_scaling)"
            + (" + humming fp8" if precision == "fp8" else ""),
            "act": "fp8_e4m3 (dynamic)" if precision == "fp8" else "bf16",
            "weight": "mxfp4 e2m1 / e8m0 block32",
            "weight_elem_bytes": 0.5 + 1 / BLOCK,
            "padded_hidden": hp,
            "padded_intermediate": ip,
        }

    def __call__(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor,
                 *_, **__) -> torch.Tensor:
        from flashinfer.fused_moe import cutlass_fused_moe

        h, hp = self.hidden, self.padded_hidden
        xin = F.pad(x, (0, hp - h)) if hp != h else x
        out = torch.empty(x.shape[0], hp, dtype=torch.bfloat16, device=x.device)
        extra = {"use_wfp4afp8_humming": True} if self.precision == "fp8" else {}
        cutlass_fused_moe(
            input=xin,
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            fc1_expert_weights=self.w1,
            fc2_expert_weights=self.w2,
            output_dtype=torch.bfloat16,
            quant_scales=self.quant_scales,
            use_w4_group_scaling=True,
            output=out,
            **extra,
        )
        return out[:, :h] if hp != h else out


class _Mxfp4MoeAdapter(OpAdapter):
    ops = ("moe",)
    requires = ("flashinfer",)
    sm_allow = ((9, 0),)
    dtypes = ("bfloat16",)
    precision = "bf16"
    tol: Optional[Tol] = None

    def extra_check(self, ctx: Ctx) -> Optional[str]:
        try:
            _sm90_helpers()
        except ImportError:
            return "flashinfer lacks interleave_moe_*_for_sm90_mixed_gemm (needs >= 0.6.11)"
        if self.precision == "fp8":
            try:
                from flashinfer.fused_moe import (  # noqa: F401
                    preprocess_moe_weights_for_sm90_mixed_gemm_humming,
                )
            except ImportError:
                return "flashinfer lacks the SM90 Humming W4A8 path (needs >= 0.6.18)"
        m = ctx.model
        if m.hidden_size % BLOCK or m.moe.intermediate_size % BLOCK:
            return f"hidden / intermediate not a multiple of the MXFP4 block ({BLOCK})"
        return None

    def prepare(self, p: Problem, graph: bool) -> Runner:
        moe = Sm90Mxfp4Moe(p.inputs["w13"], p.inputs["w2"], self.precision)
        x, ids, wts = p.inputs["x"], p.inputs["topk_ids"], p.inputs["topk_weights"]
        return Runner(fn=lambda: moe(x, ids, wts), tol=self.tol, meta=moe.meta)


@register
class FlashInferMxfp4Moe(_Mxfp4MoeAdapter):
    backend = "flashinfer_mxfp4"
    tol = Tol(2e-2, 2e-2, 0.999)


@register
class FlashInferMxfp4W4A8Moe(_Mxfp4MoeAdapter):
    backend = "flashinfer_mxfp4_w4a8"
    precision = "fp8"
    # Per-token FP8 activations (both GEMMs) against a bf16-activation reference.
    tol = Tol(5e-2, 1e-1, 0.99)
