"""Training-speed benchmark: a fixed, synthetic workload, so different GPU setups can be compared fairly.

It runs the same LoRA training step as train.py (forward, backward, gradient accumulation, AdamW update) on random
tokens with fixed shapes. Nothing depends on your data, the padding or the length mix, and the one-off compilation is
timed separately and excluded from the throughput.

  python benchmark.py run --label gb300                 # on each machine, with the same arguments
  python benchmark.py compare outputs/benchmark/*.json  # anywhere: a table of all results

Compare only runs with the same --model, --seq_len, --micro_batch_tokens, --grad_accum, --dtype and library versions
(the result file records them). The benchmark uses one GPU.
"""
import argparse
import json
import platform
import statistics
import subprocess
import threading
import time
from pathlib import Path


def smi(query):
    """One line of `nvidia-smi --query-gpu=<query>`, or None if nvidia-smi is not available."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        return None


class PowerSampler(threading.Thread):
    """Samples GPU power draw and utilisation once per second while the benchmark runs (needs nvidia-smi)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.power, self.util, self._stop_flag = [], [], threading.Event()

    def run(self):
        while not self._stop_flag.is_set():
            line = smi("power.draw,utilization.gpu")
            if line:
                try:
                    p, u = (float(x) for x in line.split(","))
                    self.power.append(p)
                    self.util.append(u)
                except ValueError:
                    pass
            self._stop_flag.wait(1.0)

    def stop(self):
        self._stop_flag.set()
        self.join(timeout=5)


def cmd_run(args):
    import common  # noqa: F401  (sets environment variables before keras is imported)

    import jax
    import jax.numpy as jnp
    import keras
    import keras_hub
    import numpy as np

    import train as T

    common.require_gpu()
    device = [d for d in jax.devices() if d.platform in ("gpu", "cuda")][0]
    print(f"Device: {device.device_kind} | JAX {jax.__version__} | Keras {keras.__version__} | KerasHub {keras_hub.__version__}")

    kwargs = {"load_weights": False} if args.no_weights else {}
    model = keras_hub.models.GemmaCausalLM.from_preset(args.model, dtype=args.dtype, **kwargs)
    model.backbone.enable_lora(rank=args.lora_rank, target_layer_names=T.DEFAULT_TARGETS)
    tv = model.trainable_variables
    n_params = model.count_params()
    dtypes = [v.dtype for v in tv]
    master = [jnp.asarray(v.value, dtype=jnp.float32) for v in tv]
    shadow = [keras.Variable(initializer="zeros", shape=v.shape, dtype="float32", trainable=True, name=f"master_{i}")
              for i, v in enumerate(tv)]
    optimizer = keras.optimizers.AdamW(learning_rate=1e-5)
    optimizer.build(shadow)
    opt_vars = [v.value for v in optimizer.variables]
    non_trainable = [v.value for v in model.non_trainable_variables]
    grad_step, _, add_grads, apply_step = T.build_functions(model, optimizer, dtypes, 1.0)

    bs = max(1, args.micro_batch_tokens // args.seq_len)
    tokens_per_step = bs * args.seq_len * args.grad_accum
    rng = np.random.default_rng(0)
    vocab = int(model.backbone.vocab_size)
    x_ids = rng.integers(5, vocab, size=(bs, args.seq_len), dtype=np.int32)
    x = {"token_ids": x_ids, "padding_mask": np.ones((bs, args.seq_len), bool)}
    y, sw = np.roll(x_ids, -1, axis=1), np.ones((bs, args.seq_len), np.float32)
    print(f"{n_params:,} parameters, {sum(int(np.prod(v.shape)) for v in tv):,} trainable | micro-batch {bs} x {args.seq_len} "
          f"tokens, {args.grad_accum} micro-batches per step = {tokens_per_step:,} tokens per optimizer step", flush=True)

    def one_step():
        nonlocal master, opt_vars
        grad_sum = None
        for _ in range(args.grad_accum):
            grads, _stats = grad_step(master, non_trainable, x, y, sw)
            grad_sum = grads if grad_sum is None else add_grads(grad_sum, grads)
        master, opt_vars, gnorm = apply_step(master, opt_vars, grad_sum, float(sw.sum() * args.grad_accum))
        gnorm.block_until_ready()

    t0 = time.perf_counter()
    one_step()
    compile_s = time.perf_counter() - t0
    print(f"First step (includes compilation): {compile_s:.0f}s", flush=True)
    for _ in range(args.warmup_steps):
        one_step()

    sampler = PowerSampler()
    sampler.start()
    times = []
    for i in range(args.steps):
        t0 = time.perf_counter()
        one_step()
        times.append(time.perf_counter() - t0)
        print(f"  step {i + 1}/{args.steps}: {times[-1]:.2f}s ({tokens_per_step / times[-1]:,.0f} tok/s)", flush=True)
    sampler.stop()

    median = statistics.median(times)
    tok_s = tokens_per_step / median
    # Frozen weights: forward (2N) + backward through the activations (2N) = about 4N FLOPs per token; LoRA and attention add a little.
    tflops = 4 * n_params * tok_s / 1e12
    mem = [d.memory_stats() or {} for d in jax.devices() if d.platform in ("gpu", "cuda")]
    peak_gb = max((m.get("peak_bytes_in_use", 0) for m in mem), default=0) / 1e9
    result = {
        "label": args.label or device.device_kind,
        "gpu": device.device_kind, "driver": smi("driver_version"), "gpu_memory_total_gb": (float(smi("memory.total") or 0) / 1024) or None,
        "jax": jax.__version__, "keras": keras.__version__, "keras_hub": keras_hub.__version__, "python": platform.python_version(),
        "model": args.model, "dtype": args.dtype, "lora_rank": args.lora_rank, "seq_len": args.seq_len,
        "micro_batch_tokens": bs * args.seq_len, "grad_accum": args.grad_accum, "tokens_per_step": tokens_per_step,
        "steps": args.steps, "n_params": n_params, "random_weights": args.no_weights,
        "compile_first_step_s": compile_s, "step_time_median_s": median, "step_time_min_s": min(times),
        "step_time_mean_s": statistics.mean(times), "step_time_stdev_s": statistics.pstdev(times),
        "tokens_per_second": tok_s, "approx_tflops": tflops, "peak_tflops_given": args.peak_tflops,
        "mfu": tflops / args.peak_tflops if args.peak_tflops else None, "peak_memory_gb": peak_gb,
        "avg_power_w": statistics.mean(sampler.power) if sampler.power else None,
        "avg_gpu_util_pct": statistics.mean(sampler.util) if sampler.util else None,
        "tokens_per_joule": tok_s / statistics.mean(sampler.power) if sampler.power else None,
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result['label'].replace(' ', '_')}.json"
    path.write_text(json.dumps(result, indent=1))
    print(f"\n{result['label']}: {tok_s:,.0f} tokens/s | {median:.2f}s per step (stdev {result['step_time_stdev_s']:.2f}s) | "
          f"~{tflops:,.0f} TFLOP/s" + (f" = {result['mfu']:.0%} of peak" if result["mfu"] else "") +
          f" | peak memory {peak_gb:.0f} GB" + (f" | {result['avg_power_w']:.0f} W" if result["avg_power_w"] else ""))
    print(f"Saved {path}")


def cmd_compare(args):
    rows = [json.loads(Path(p).read_text(encoding="utf-8-sig")) for p in args.files]
    if not rows:
        raise SystemExit("No result files given.")
    base = rows[0]
    keys = ("model", "dtype", "lora_rank", "seq_len", "micro_batch_tokens", "grad_accum", "jax", "keras_hub")
    for r in rows[1:]:
        diff = [f"{k}: {base[k]} vs {r[k]}" for k in keys if base.get(k) != r.get(k)]
        if diff:
            print(f"WARNING: {r['label']} differs from {base['label']} in " + "; ".join(diff) + " (not a like-for-like comparison)")
    print(f"\n{'label':20s} {'GPU':22s} {'tokens/s':>10s} {'s/step':>7s} {'TFLOP/s':>8s} {'MFU':>5s} {'peak GB':>8s} {'W':>5s} "
          f"{'tok/J':>6s} {'vs first':>8s} {'compile s':>9s}")
    for r in rows:
        mfu = f"{r['mfu']:.0%}" if r.get("mfu") else "-"
        power = f"{r['avg_power_w']:.0f}" if r.get("avg_power_w") else "-"
        tokj = f"{r['tokens_per_joule']:.1f}" if r.get("tokens_per_joule") else "-"
        print(f"{r['label'][:20]:20s} {r['gpu'][:22]:22s} {r['tokens_per_second']:10,.0f} {r['step_time_median_s']:7.2f} "
              f"{r['approx_tflops']:8.0f} {mfu:>5s} {r['peak_memory_gb']:8.0f} {power:>5s} {tokj:>6s} "
              f"{r['tokens_per_second'] / base['tokens_per_second']:7.2f}x {r['compile_first_step_s']:9.0f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the benchmark on this machine")
    r.add_argument("--model", default=None, help="KerasHub preset or hf:// handle (default: common.DEFAULT_MODEL)")
    r.add_argument("--no_weights", action="store_true", help="Random weights instead of downloading them (speed is the same)")
    r.add_argument("--dtype", default="bfloat16")
    r.add_argument("--lora_rank", type=int, default=32)
    r.add_argument("--seq_len", type=int, default=1024)
    r.add_argument("--micro_batch_tokens", type=int, default=4096, help="Tokens per forward/backward pass (batch = this / seq_len)")
    r.add_argument("--grad_accum", type=int, default=4, help="Micro-batches per optimizer step")
    r.add_argument("--warmup_steps", type=int, default=2, help="Steps after compilation that are not timed")
    r.add_argument("--steps", type=int, default=10, help="Timed optimizer steps")
    r.add_argument("--label", default=None, help="Name of this setup, e.g. gb300 or h100x1")
    r.add_argument("--peak_tflops", type=float, default=None,
                   help="Dense bf16 peak of the GPU from its datasheet; enables the MFU (share of peak) figure")
    r.add_argument("--output_dir", default="outputs/benchmark")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare", help="print a table of result files")
    c.add_argument("files", nargs="+")
    c.set_defaults(fn=cmd_compare)
    args = p.parse_args()
    if args.cmd == "run" and args.model is None:
        import common

        args.model = common.DEFAULT_MODEL
    args.fn(args)


if __name__ == "__main__":
    main()
