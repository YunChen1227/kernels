"""Gated DeltaNet core (Qwen3-Next / Qwen4 linear-attention layers), after the conv1d.

Inputs follow vLLM's packed decode: ``mixed_qkv [T, 2*Hk*K + Hv*V]`` (q | k | v), raw gates
``a``/``b [T, Hv]`` with ``A_log``/``dt_bias [Hv]``, and an fp32 state pool ``[N, Hv, V, K]``.

* decode: one token per request against a random state; kernels update the state in place,
  so ``Runner.reset`` restores it before every checked run (timed runs keep updating it).
* prefill: fresh requests (zero initial state), ``cu_seqlens`` packed, final state written.

Backends: ``torch_ref`` (fp32 recurrence), ``vllm_fla`` (vLLM's FLA Triton kernels:
``fused_recurrent_gated_delta_rule_packed_decode`` / ``chunk_gated_delta_rule``), ``flashinfer``
(``gated_delta_rule_decode_pretranspose`` / ``chunk_gated_delta_rule``).
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from bench.ops.base import Ctx, OpAdapter, Problem, Runner, Tol, register
from bench.ops.problems import gdn_gates, split_mixed_qkv

_DECODE_TOL = Tol(1e-2, 1e-2, 0.999)
# Chunked (WY) prefill keeps bf16 intermediates over long sequences.
_PREFILL_TOL = Tol(3e-2, 3e-2, 0.995)


def _tol(p: Problem) -> Tol:
    return _PREFILL_TOL if p.ctx.wl.phase == "prefill" else _DECODE_TOL


class _GdnAdapter(OpAdapter):
    ops = ("gdn",)
    dtypes = ("bfloat16",)

    def extra_check(self, ctx: Ctx) -> Optional[str]:
        if ctx.model.linear_attn is None:
            return "model has no linear-attention layers"
        if ctx.wl.phase == "decode" and ctx.wl.q_len != 1:
            return f"{self.backend} gdn decode is benchmarked for q_len == 1"
        return self.gdn_check(ctx)

    def gdn_check(self, ctx: Ctx) -> Optional[str]:
        return None

    def prepare(self, p: Problem, graph: bool) -> Runner:
        m = p.meta
        if p.ctx.wl.phase == "decode":
            state0 = p.inputs["state"]
            work = state0.clone()
            fn = self.decode_fn(p, work)
            return Runner(fn=fn, tol=_tol(p), reset=lambda: work.copy_(state0),
                          meta={"state": f"fp32 [{m['batch']}, {m['hv']}, {m['dv']}, {m['dk']}]"})
        return Runner(fn=self.prefill_fn(p), tol=_tol(p))

    def decode_fn(self, p: Problem, state: torch.Tensor) -> Callable[[], torch.Tensor]:
        raise NotImplementedError

    def prefill_fn(self, p: Problem) -> Callable[[], torch.Tensor]:
        raise NotImplementedError


@register
class GdnTorchRef(_GdnAdapter):
    backend = "torch_ref"
    needs_cuda = False
    dtypes = ("bfloat16", "float16", "float32")
    is_reference = True

    def prepare(self, p: Problem, graph: bool) -> Runner:
        return Runner(fn=lambda: p.reference(p).to(p.ctx.dtype), graph_safe=False,
                      graph_reason="python time loop")


@register
class GdnVllmFla(_GdnAdapter):
    backend = "vllm_fla"
    requires = ("vllm", "triton")

    def gdn_check(self, ctx: Ctx) -> Optional[str]:
        try:
            import vllm.third_party.flash_linear_attention.ops as fla  # noqa: F401
        except Exception as e:
            return f"vllm FLA ops not importable: {type(e).__name__}: {e}"[:200]
        return None

    def decode_fn(self, p: Problem, state: torch.Tensor) -> Callable[[], torch.Tensor]:
        from vllm.third_party.flash_linear_attention.ops import (
            fused_recurrent_gated_delta_rule_packed_decode,
        )

        m, x = p.meta, p.inputs
        B = m["batch"]
        out = torch.empty((B, 1, m["hv"], m["dv"]), dtype=torch.bfloat16, device=p.ctx.device)
        idx = torch.arange(B, dtype=torch.int32, device=p.ctx.device)

        def fn():
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=x["mixed_qkv"], a=x["a"], b=x["b"], A_log=x["A_log"],
                dt_bias=x["dt_bias"], scale=m["scale"], initial_state=state, out=out,
                ssm_state_indices=idx, use_qk_l2norm_in_kernel=True,
            )
            return out

        return fn

    def prefill_fn(self, p: Problem) -> Callable[[], torch.Tensor]:
        from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule

        m, x = p.meta, p.inputs

        def fn():
            q, k, v = split_mixed_qkv(x["mixed_qkv"], m["hk"], m["hv"], m["dk"], m["dv"])
            g, beta = gdn_gates(x["a"], x["b"], x["A_log"], x["dt_bias"])
            o, _ = chunk_gated_delta_rule(
                q=q.contiguous()[None], k=k.contiguous()[None], v=v.contiguous()[None],
                g=g[None], beta=beta[None], scale=m["scale"], initial_state=x["state"],
                output_final_state=True, cu_seqlens=x["cu_seqlens"],
                use_qk_l2norm_in_kernel=True,
            )
            return o[0]

        return fn


@register
class GdnFlashInfer(_GdnAdapter):
    backend = "flashinfer"
    requires = ("flashinfer",)
    sm_min = (9, 0)

    def gdn_check(self, ctx: Ctx) -> Optional[str]:
        try:
            if ctx.wl.phase == "decode":
                from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose  # noqa: F401
            else:
                from flashinfer.gdn_prefill import chunk_gated_delta_rule  # noqa: F401
        except Exception as e:
            return f"flashinfer GDN kernels not importable: {type(e).__name__}"
        return None

    def decode_fn(self, p: Problem, state: torch.Tensor) -> Callable[[], torch.Tensor]:
        from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose

        m, x = p.meta, p.inputs
        B, hk, hv, dk, dv = m["batch"], m["hk"], m["hv"], m["dk"], m["dv"]
        out = torch.empty((B, 1, hv, dv), dtype=torch.bfloat16, device=p.ctx.device)

        def fn():
            q, k, v = split_mixed_qkv(x["mixed_qkv"], hk, hv, dk, dv)
            gated_delta_rule_decode_pretranspose(
                q=q.contiguous().view(B, 1, hk, dk), k=k.contiguous().view(B, 1, hk, dk),
                v=v.contiguous().view(B, 1, hv, dv), state=state, A_log=x["A_log"],
                a=x["a"].view(B, 1, hv), dt_bias=x["dt_bias"], b=x["b"].view(B, 1, hv),
                scale=m["scale"], output=out, use_qk_l2norm=True,
            )
            return out

        return fn

    def prefill_fn(self, p: Problem) -> Callable[[], torch.Tensor]:
        from flashinfer.gdn_prefill import chunk_gated_delta_rule

        m, x = p.meta, p.inputs

        def fn():
            q, k, v = split_mixed_qkv(x["mixed_qkv"], m["hk"], m["hv"], m["dk"], m["dv"])
            g, beta = gdn_gates(x["a"], x["b"], x["A_log"], x["dt_bias"])
            res = chunk_gated_delta_rule(
                q.contiguous(), k.contiguous(), v.contiguous(), g=g, beta=beta,
                scale=m["scale"], initial_state=None, output_final_state=True,
                cu_seqlens=x["cu_seqlens"].long(), use_qk_l2norm_in_kernel=True,
                gate_domain="log",
            )
            return res[0] if isinstance(res, (tuple, list)) else res

        return fn
