"""Flat, agent-friendly JSON summary of trace files.

``traces/X.jsonl`` -> ``traces/X.summary.json``::

    {
      "hardware": {...}, "libs": {...}, "counts": {"PASSED": 120, ...},
      "cases": [                       # one per (level, model, op, variant, workload)
        {"model": "gpt-oss-20b", "op": "moe", "variant": "-", "phase": "decode",
         "batch": 16, "input_len": 0, "output_len": 0, "kv_len": 0, "q_len": 1, "tokens": 16,
         "fastest": {"eager": "flashinfer_mxfp4_w4a8", "cudagraph": "flashinfer_mxfp4_w4a8"},
         "backends": {
           "flashinfer_mxfp4": {"eager_ms": 0.391, "cudagraph_ms": 0.391, "graph_speedup": 1.0,
                                "vs_fastest_eager": 1.44, "tflops": 3.1, "gbps": 812.0,
                                "max_abs_err": 1e-3, "matched_ratio": 1.0},
           "torch_ref": {"eager_ms": 6.95, "cudagraph": "GRAPH_UNSUPPORTED: data-dependent ..."}}}
      ],
      "failures": [{"model", "op", "backend", "mode", "workload", "status", "message"}],
      "skipped": [{"backend": "sglang_triton", "reason": "...", "count": 30}]
    }

Latencies are median GPU ms. ``gbps`` counts MoE weights at the backend's storage width
(4.25 bits for MXFP4), everything else at the activation dtype width.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from bench.schema import Level, Status, Trace, WorkloadRecord, _sanitize, iter_traces


def short_workload(wl: WorkloadRecord) -> str:
    if wl.phase == "e2e":
        return f"e2e b{wl.batch_size} in{wl.input_len} out{wl.output_len}"
    if wl.phase == "prefill":
        s = f"prefill b{wl.batch_size} in{wl.input_len}"
    elif wl.kv_len:
        s = f"decode b{wl.batch_size} kv{wl.kv_len}" + (f" q{wl.q_len}" if wl.q_len != 1 else "")
    else:
        s = f"decode b{wl.batch_size}" + (f" q{wl.q_len}" if wl.q_len != 1 else "")
    return s + (" varlen" if wl.varlen else "")


def _tokens(wl: WorkloadRecord) -> int:
    return wl.batch_size * (wl.input_len if wl.phase == "prefill" else wl.q_len)


def _r(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def summarize(traces: Iterable[Trace]) -> Dict[str, Any]:
    traces = [t for t in traces if t.kind == "measure"]
    counts = Counter(t.status for t in traces)
    cases: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    failures: List[Dict[str, Any]] = []
    skipped: Counter = Counter()
    hw, libs = {}, {}
    for t in traces:
        hw, libs = t.hardware.__dict__, t.libs or libs
        wl = t.workload
        if t.status == Status.SKIPPED:
            skipped[(t.backend, t.message)] += 1
            continue
        key = "|".join([t.level, t.model, t.op, t.variant, wl.key()])
        case = cases.get(key)
        if case is None:
            case = cases[key] = {
                "level": t.level, "model": t.model, "op": t.op, "variant": t.variant,
                "workload": short_workload(wl), "phase": wl.phase, "batch": wl.batch_size,
                "input_len": wl.input_len, "output_len": wl.output_len, "kv_len": wl.kv_len,
                "q_len": wl.q_len, "tokens": _tokens(wl), "dtype": wl.dtype, "backends": {},
            }
        b = case["backends"].setdefault(t.backend, {})
        if t.status == Status.PASSED and t.latency and t.latency.n:
            b[f"{t.mode}_ms"] = _r(t.latency.median_ms)
            if "graph_speedup" in t.metrics:
                b["graph_speedup"] = _r(t.metrics["graph_speedup"], 3)
            if t.mode == "eager" or "tflops" not in b:
                for k in ("tflops", "gbps"):
                    if k in t.metrics:
                        b[k] = _r(t.metrics[k], 2)
            if t.correctness is not None and "max_abs_err" not in b:
                b["max_abs_err"] = _r(t.correctness.max_abs_error, 6)
                b["matched_ratio"] = _r(t.correctness.matched_ratio, 5)
            if t.level == Level.E2E:
                for k in ("prefill_ms", "decode_tok_s", "overall_tok_s"):
                    if k in t.metrics:
                        b[f"{t.mode}_{k}"] = _r(t.metrics[k], 3)
        elif t.status != Status.PASSED:
            b[t.mode] = f"{t.status}: {t.message}"[:200]
            if t.status != Status.GRAPH_UNSUPPORTED:
                failures.append({
                    "model": t.model, "op": t.op, "variant": t.variant, "backend": t.backend,
                    "mode": t.mode, "workload": short_workload(wl), "status": t.status,
                    "message": t.message[:400],
                })
    out_cases = []
    for case in cases.values():
        fastest = {}
        for mode in ("eager", "cudagraph"):
            k = f"{mode}_ms"
            timed = {n: v[k] for n, v in case["backends"].items()
                     if k in v and not n.startswith("torch")}
            if timed:
                best = min(timed, key=timed.get)
                fastest[mode] = best
                for n, ms in timed.items():
                    case["backends"][n][f"vs_fastest_{mode}"] = _r(ms / timed[best], 3)
        case["fastest"] = fastest
        out_cases.append(case)
    return _sanitize({
        "hardware": hw,
        "libs": libs,
        "counts": dict(sorted(counts.items())),
        "cases": out_cases,
        "failures": failures,
        "skipped": [{"backend": b, "reason": r, "count": n}
                    for (b, r), n in sorted(skipped.items(), key=lambda kv: -kv[1])],
    })


def summary_path(trace_path: Path) -> Path:
    return trace_path.with_suffix(".summary.json")


def write_summary(paths: List[Path], out: Optional[Path] = None) -> Optional[Path]:
    traces = list(iter_traces(p for p in paths if p.exists()))
    if not traces:
        return None
    if out is None:
        out = summary_path(paths[0]) if len(paths) == 1 and paths[0].is_file() else Path(
            "traces/summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summarize(traces), indent=1, ensure_ascii=False), encoding="utf-8")
    return out


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("paths", nargs="+", help="trace .jsonl files or directories")
    p.add_argument("--out", help="output JSON (default <trace>.summary.json or traces/summary.json)")


def main(args: argparse.Namespace) -> int:
    out = write_summary([Path(p) for p in args.paths], Path(args.out) if args.out else None)
    if out is None:
        print("no traces found")
        return 1
    print(f"summary: {out}")
    return 0
