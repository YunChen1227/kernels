"""vLLM offline one-batch latency driver (the vLLM counterpart of sglang's ``bench_one_batch``).

Loads the model once, then for every batch x input_len x output_len runs a batch of random-token
prompts (prefix caching off, ``ignore_eos``) twice: with ``max_tokens=1`` (prefill latency) and
with ``max_tokens=output_len`` (total). ``decode step = (total - prefill) / (output_len - 1)``.
Writes one JSON line per point in the field names ``bench/e2e.py`` parses::

    python -m bench.e2e_vllm --model-path Qwen/Qwen4-35B-A3B --mode cudagraph \
        --batch-size 1 8 --input-len 1024 --output-len 256 --result-filename out.jsonl \
        --engine-args '{"language_model_only": true}'
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--mode", choices=["eager", "cudagraph"], default="cudagraph")
    ap.add_argument("--batch-size", type=int, nargs="+", required=True)
    ap.add_argument("--input-len", type=int, nargs="+", required=True)
    ap.add_argument("--output-len", type=int, nargs="+", required=True)
    ap.add_argument("--result-filename", required=True)
    ap.add_argument("--run-name", default="")
    ap.add_argument("--load-format", default="auto")
    ap.add_argument("--attention-backend", default="auto")
    ap.add_argument("--engine-args", default="{}", help="JSON dict passed to vllm.LLM(...)")
    ap.add_argument("--iters", type=int, default=3, help="timed repeats per point (median)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    engine = {
        "model": args.model_path,
        "tensor_parallel_size": args.tp_size,
        "load_format": args.load_format,
        "enforce_eager": args.mode == "eager",
        "trust_remote_code": True,
        "enable_prefix_caching": False,
        "max_num_seqs": max(args.batch_size),
        "max_model_len": max(args.input_len) + max(args.output_len) + 64,
    }
    if args.attention_backend != "auto":
        engine["attention_backend"] = args.attention_backend
    engine.update(json.loads(args.engine_args))
    t_load = time.perf_counter()
    llm = LLM(**engine)
    load_s = time.perf_counter() - t_load
    vocab = llm.get_tokenizer().vocab_size

    import torch

    gen = torch.Generator().manual_seed(0)

    def batch(b: int, il: int):
        ids = torch.randint(1000, max(1001, vocab - 1000), (b, il), generator=gen)
        return [{"prompt_token_ids": row.tolist()} for row in ids]

    def timed(b: int, il: int, max_tokens: int) -> float:
        sp = SamplingParams(max_tokens=max_tokens, min_tokens=max_tokens, ignore_eos=True,
                            temperature=0.0, detokenize=False)
        prompts = batch(b, il)
        t0 = time.perf_counter()
        llm.generate(prompts, sp, use_tqdm=False)
        return time.perf_counter() - t0

    timed(min(args.batch_size), min(args.input_len), 4)  # warmup (compile / autotune)
    out = Path(args.result_filename)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for b in args.batch_size:
            for il in args.input_len:
                for ol in args.output_len:
                    prefill = statistics.median(timed(b, il, 1) for _ in range(args.iters))
                    total = statistics.median(timed(b, il, ol) for _ in range(args.iters))
                    step = max(total - prefill, 0.0) / max(ol - 1, 1)
                    row = {
                        "run_name": args.run_name,
                        "engine": "vllm",
                        "batch_size": b,
                        "input_len": il,
                        "output_len": ol,
                        "prefill_latency": prefill,
                        "prefill_throughput": b * il / prefill if prefill else None,
                        "median_decode_latency": step,
                        "median_decode_throughput": b / step if step else None,
                        "total_latency": total,
                        "overall_throughput": b * (il + ol) / total if total else None,
                        "load_s": load_s,
                        "engine_args": {k: v for k, v in engine.items() if k != "model"},
                    }
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"b{b} in{il} out{ol}: prefill {prefill * 1e3:.1f} ms, "
                          f"decode step {step * 1e3:.2f} ms, total {total:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
