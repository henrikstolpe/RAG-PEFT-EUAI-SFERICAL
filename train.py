"""LoRA fine-tuning of Gemma 2 (Keras 3, JAX backend) to inject the EU AI Act while guarding against forgetting.

Training mix (docs and template from prepare_data.py, the Q&A from the stored questions in data/questions):
  docs       raw AI Act text with a context header (loss on every token)
  template   exact Q&A: quotes, titles, structure, definitions (loss on the answer only)
  synthetic  the stored Q&A pairs about every part of the Act (synthetic_qa.jsonl; loss on the answer only)
  replay     optional replay.jsonl (question/answer pairs of general prompts), mixed in to prevent forgetting

Held-out sets are evaluated at step 0 and during training, so you can see learning and forgetting directly:
  act            held-out AI Act Q&A (should go DOWN)
  general_self   held-out replay samples (rises if the adapter drifts from the base model's behaviour)
  general_human  optional general_human_val.jsonl: held-out human-written replies (should stay roughly flat)
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import common  # noqa: F401  (sets environment variables before keras is imported)

import jax
import jax.numpy as jnp
import keras
import keras_hub
import numpy as np
from keras import ops

DEFAULT_TARGETS = ["query", "key", "value", "attention_output", "ffw_gating", "ffw_gating_2", "ffw_linear"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=common.DEFAULT_MODEL, help="KerasHub preset or hf:// handle")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--output_dir", default="outputs/euaiact-lora")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max_length", type=int, default=1024, help="Max tokens per training sample")
    p.add_argument("--micro_batch_tokens", type=int, default=4096,
                   help="Tokens per forward/backward pass (batches are grouped by length). Lower this if you run out of memory")
    p.add_argument("--grad_accum", type=int, default=8, help="Micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate")
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping (global norm)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_targets", nargs="+", default=DEFAULT_TARGETS, help="Names of the layers that get LoRA adapters")
    p.add_argument("--replay_ratio", type=float, default=1.0,
                   help="Replay samples per epoch as a fraction of the AI Act samples (0 disables replay)")
    p.add_argument("--val_frac", type=float, default=0.03, help="Fraction of the stored Q&A / replay data held out for evaluation")
    p.add_argument("--max_samples", type=int, default=0, help="Use at most N samples per source (quick smoke test)")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--log_steps", type=int, default=5, help="Print a log line every N optimizer steps")
    p.add_argument("--eval_steps", type=int, default=50, help="Evaluate every N optimizer steps (and at every epoch end)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_sample(row):
    if row["source"] == "doc":
        return {"source": "doc", "prompt": None, "full": row["text"]}
    prompt = f"<start_of_turn>user\n{row['question']}<end_of_turn>\n<start_of_turn>model\n"
    source = "synth" if row["source"].startswith("synth") else row["source"]
    return {"source": source, "prompt": prompt, "full": prompt + row["answer"] + "<end_of_turn>\n"}


def tokenize_samples(pre, samples, max_length):
    """Tokenize once. Chat samples get loss on the answer only; docs get loss on every token."""
    n = len(samples)
    d = {"x": np.zeros((n, max_length), np.int32), "y": np.zeros((n, max_length), np.int32),
         "sw": np.zeros((n, max_length), np.float32), "nx": np.zeros(n, np.int32),
         "source": [s["source"] for s in samples]}
    for s in range(0, n, 128):
        part = samples[s:s + 128]
        e = s + len(part)
        xd, yd, wd = pre([p["full"] for p in part], sequence_length=max_length)
        d["x"][s:e] = np.asarray(xd["token_ids"])
        d["y"][s:e] = np.asarray(yd)
        d["nx"][s:e] = np.asarray(xd["padding_mask"]).astype(bool).sum(axis=1)
        w = np.asarray(wd, dtype=np.float32).copy()
        chat = [j for j, p in enumerate(part) if p["prompt"] is not None]
        if chat:
            _, _, pw = pre([part[j]["prompt"] for j in chat], sequence_length=max_length)
            cut = np.asarray(pw, dtype=np.float32).sum(axis=1).astype(int) - int(pre.add_end_token)
            for j, c in zip(chat, cut):
                w[j, :max(int(c), 0)] = 0.0
        d["sw"][s:e] = w
    keep = np.flatnonzero(d["sw"].sum(axis=1) > 0)
    dropped = n - len(keep)
    for k in ("x", "y", "sw", "nx"):
        d[k] = d[k][keep]
    d["source"] = [d["source"][i] for i in keep]
    d["truncated"] = int((d["nx"] >= max_length).sum())
    d["dropped"] = dropped
    return d


def make_buckets(max_length, step=256):
    return sorted(set(list(range(step, max_length, step)) + [max_length]))


def plan_batches(data, indices, budget, buckets, rng):
    """Group samples of similar length: returns a shuffled list of (bucket_len, batch_size, sample_indices)."""
    groups = defaultdict(list)
    for i in indices:
        groups[next(b for b in buckets if b >= data["nx"][i])].append(int(i))
    batches = []
    for b, idxs in groups.items():
        rng.shuffle(idxs)
        bs = max(1, budget // b)
        batches += [(b, bs, idxs[k:k + bs]) for k in range(0, len(idxs), bs)]
    rng.shuffle(batches)
    return batches


def make_batch(data, b, bs, idxs):
    rows = list(idxs) + [idxs[0]] * (bs - len(idxs))  # pad with zero-weight duplicates to keep shapes fixed
    sw = data["sw"][rows, :b].copy()
    sw[len(idxs):] = 0.0
    mask = np.arange(b)[None, :] < data["nx"][rows][:, None]
    x = {"token_ids": data["x"][rows, :b], "padding_mask": mask}
    return x, data["y"][rows, :b], sw, int(data["nx"][list(idxs)].sum())


class WarmupCosine(keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup to `peak`, then cosine decay to `peak * final_frac`."""

    def __init__(self, peak, total_steps, warmup_steps, final_frac=0.1):
        self.peak, self.total_steps, self.warmup_steps, self.final_frac = peak, total_steps, warmup_steps, final_frac

    def __call__(self, step):
        step = ops.cast(step, "float32")
        warm = self.peak * (step + 1.0) / max(self.warmup_steps, 1)
        progress = ops.clip((step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1), 0.0, 1.0)
        final = self.peak * self.final_frac
        cosine = final + (self.peak - final) * 0.5 * (1.0 + ops.cos(math.pi * progress))
        return ops.where(step < self.warmup_steps, warm, cosine)

    def get_config(self):
        return {"peak": self.peak, "total_steps": self.total_steps,
                "warmup_steps": self.warmup_steps, "final_frac": self.final_frac}


def build_functions(model, optimizer, dtypes, max_grad_norm):
    def stats_fn(master, non_trainable, x, y, sw, training):
        trainable = [t.astype(dt) for t, dt in zip(master, dtypes)]  # float32 master weights -> compute dtype
        logits, _ = model.stateless_call(trainable, non_trainable, x, training=training)
        logp = jax.nn.log_softmax(logits.astype("float32"), axis=-1)
        nll = -jnp.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
        entropy = -jnp.sum(jnp.exp(logp) * logp, axis=-1)
        correct = (jnp.argmax(logp, axis=-1) == y).astype("float32")
        # [sum of nll, sum of weights, sum of correct, sum of entropy] over the weighted tokens
        return jnp.stack([jnp.sum(nll * sw), jnp.sum(sw), jnp.sum(correct * sw), jnp.sum(entropy * sw)])

    def loss_fn(master, non_trainable, x, y, sw):
        s = stats_fn(master, non_trainable, x, y, sw, True)
        return s[0], s

    @jax.jit
    def grad_step(master, non_trainable, x, y, sw):
        grads, s = jax.grad(loss_fn, has_aux=True)(master, non_trainable, x, y, sw)
        return grads, s

    @jax.jit
    def eval_step(master, non_trainable, x, y, sw):
        return stats_fn(master, non_trainable, x, y, sw, False)

    @jax.jit
    def add_grads(a, b):
        return [u + v for u, v in zip(a, b)]

    @jax.jit
    def apply_step(master, opt_vars, grad_sum, total_weight):
        grads = [g / total_weight for g in grad_sum]  # exact token-level mean over the whole optimizer step
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in grads))
        scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1e-6))
        grads = [g * scale for g in grads]
        master, opt_vars = optimizer.stateless_apply(opt_vars, grads, master)
        return master, opt_vars, grad_norm

    return grad_step, eval_step, add_grads, apply_step


def main():
    args = parse_args()
    common.require_gpu()
    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data_dir)

    # ---------- data ----------
    def read(name):
        rows = load_jsonl(data_dir / f"{name}.jsonl")
        return rows[:args.max_samples] if args.max_samples else rows

    docs, template, synthetic, replay = read("docs"), read("template"), read("synthetic_qa"), read("replay")
    human_val = read("general_human_val")
    if not docs:
        raise SystemExit(f"No data in {data_dir}. Run `python prepare_data.py` and `python data_bundle.py restore` first.")
    if not synthetic:
        print("WARNING: synthetic_qa.jsonl not found; training on docs + template Q&A only. "
              "Run `python data_bundle.py restore` for much better knowledge recall.")
    if not replay and args.replay_ratio > 0:
        print("WARNING: replay.jsonl not found; training without replay data increases the risk of forgetting "
              "(use --replay_ratio 0 to silence this).")

    def split(rows, n_val):
        order = rng.permutation(len(rows))
        n_val = min(n_val, len(rows) // 2)
        return [rows[i] for i in order[n_val:]], [rows[i] for i in order[:n_val]]

    act_pool = synthetic if synthetic else [r for r in template if r["source"] != "recite"]
    act_rest, act_val = split(act_pool, max(20, int(args.val_frac * len(act_pool))) if act_pool else 0)
    if synthetic:
        synthetic = act_rest
    else:
        held = {id(r) for r in act_val}
        template = [r for r in template if id(r) not in held]
    replay_train, replay_val = split(replay, min(100, max(10, int(args.val_frac * len(replay)))) if replay else 0)

    model = keras_hub.models.GemmaCausalLM.from_preset(args.model, dtype=args.dtype)
    pre = model.preprocessor
    pre.sequence_length = args.max_length

    print("Tokenizing...", flush=True)
    train = tokenize_samples(pre, [to_sample(r) for r in docs + template + synthetic + replay_train], args.max_length)
    val_sets = {name: tokenize_samples(pre, [to_sample(r) for r in rows], args.max_length)
                for name, rows in (("act", act_val), ("general_self", replay_val), ("general_human", human_val)) if rows}
    kept_act = [i for i, s in enumerate(train["source"]) if s != "replay"]
    kept_replay = [i for i, s in enumerate(train["source"]) if s == "replay"]
    print(f"Train samples: docs {len(docs)}, template {len(template)}, synthetic {len(synthetic)}, "
          f"replay pool {len(replay_train)} | truncated to {args.max_length} tokens: {train['truncated']} | "
          f"dropped (empty loss): {train['dropped']}")
    print("Validation: " + ", ".join(f"{k} {len(v['nx'])}" for k, v in val_sets.items()))

    # ---------- model ----------
    model.backbone.enable_lora(rank=args.lora_rank, target_layer_names=args.lora_targets)
    tv = model.trainable_variables
    if not tv:
        raise SystemExit(f"No LoRA layers were enabled; check --lora_targets {args.lora_targets}")
    n_train = sum(int(np.prod(v.shape)) for v in tv)
    n_total = model.count_params()
    print(f"Model: {args.model} | LoRA rank {args.lora_rank} on {args.lora_targets} | "
          f"trainable params {n_train:,} of {n_total:,} ({100 * n_train / n_total:.2f}%)")

    dtypes = [v.dtype for v in tv]
    master = [jnp.asarray(v.value, dtype=jnp.float32) for v in tv]  # LoRA weights are trained in float32
    shadow = [keras.Variable(initializer="zeros", shape=v.shape, dtype="float32", trainable=True, name=f"master_{i}")
              for i, v in enumerate(tv)]

    # ---------- plans ----------
    buckets = make_buckets(args.max_length)
    plans = []
    for _ in range(args.epochs):
        n_rep = min(len(kept_replay), int(args.replay_ratio * len(kept_act)))
        chosen = rng.choice(kept_replay, size=n_rep, replace=False).tolist() if n_rep else []
        batches = plan_batches(train, kept_act + chosen, args.micro_batch_tokens, buckets, rng)
        plans.append([batches[i:i + args.grad_accum] for i in range(0, len(batches), args.grad_accum)])
    val_plans = {k: plan_batches(v, range(len(v["nx"])), args.micro_batch_tokens, buckets, np.random.default_rng(0))
                 for k, v in val_sets.items()}
    total_steps = sum(len(p) for p in plans)
    schedule = WarmupCosine(args.lr, total_steps, int(args.warmup_ratio * total_steps))
    optimizer = keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay)
    optimizer.build(shadow)
    opt_vars = [v.value for v in optimizer.variables]
    non_trainable = [v.value for v in model.non_trainable_variables]
    grad_step, eval_step, add_grads, apply_step = build_functions(model, optimizer, dtypes, args.max_grad_norm)

    tokens_epoch = sum(int(train["nx"][i]) for step_batches in plans[0] for _, _, idxs in step_batches for i in idxs)
    print(f"Training: {args.epochs} epoch(s), {total_steps} optimizer steps, ~{tokens_epoch:,} tokens per epoch, "
          f"{args.micro_batch_tokens} tokens per micro-batch x {args.grad_accum}", flush=True)

    # ---------- compile every batch shape up front so the timings below are clean ----------
    shapes = ({(b, bs) for p in plans for s in p for b, bs, _ in s}
              | {(b, bs) for vp in val_plans.values() for b, bs, _ in vp})
    t_compile = time.time()
    for b, bs in sorted(shapes):
        x = {"token_ids": np.zeros((bs, b), np.int32), "padding_mask": np.ones((bs, b), bool)}
        y, sw = np.zeros((bs, b), np.int32), np.zeros((bs, b), np.float32)
        grad_step(master, non_trainable, x, y, sw)[1].block_until_ready()
        eval_step(master, non_trainable, x, y, sw).block_until_ready()
    zero = [jnp.zeros_like(m) for m in master]
    apply_step(master, opt_vars, add_grads(zero, zero), 1.0)[2].block_until_ready()
    print(f"Compiled {len(shapes)} batch shapes in {time.time() - t_compile:.0f}s", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_file = open(Path(args.output_dir) / "metrics.jsonl", "a", encoding="utf-8")
    baseline = {}

    def evaluate(step):
        results = {}
        for name, vd in val_sets.items():
            total = jnp.zeros(4)
            for b, bs, idxs in val_plans[name]:
                x, y, sw, _ = make_batch(vd, b, bs, idxs)
                total = total + eval_step(master, non_trainable, x, y, sw)
            nll, w, correct, _ = np.asarray(total).tolist()
            results[name] = (nll / w, correct / w)
        for k, v in results.items():
            baseline.setdefault(k, v)
        parts = [f"{k} {v[0]:.3f} ({v[0] - baseline[k][0]:+.3f}) acc {v[1]:.3f}" for k, v in results.items()]
        print(f"EVAL step {step} | " + " | ".join(parts), flush=True)
        metrics_file.write(json.dumps({"step": step, "eval": {k: {"loss": v[0], "acc": v[1]} for k, v in results.items()}}) + "\n")
        metrics_file.flush()

    def save_adapter(path):
        os.makedirs(path, exist_ok=True)
        for var, m in zip(tv, master):
            var.assign(m.astype(var.dtype))
        model.backbone.save_lora_weights(os.path.join(path, common.LORA_FILE))
        with open(os.path.join(path, common.CONFIG_FILE), "w") as f:
            json.dump({"model": args.model, "lora_rank": args.lora_rank, "lora_targets": args.lora_targets,
                       "dtype": args.dtype, "max_length": args.max_length}, f, indent=2)

    # ---------- train ----------
    evaluate(0)
    step = 0
    win = {"stats": jnp.zeros(4), "gnorm": 0.0, "n": 0, "nt": 0, "tok": 0, "real": 0, "t": time.time()}
    t_start = time.time()
    for epoch, steps in enumerate(plans):
        for s_in_epoch, micro_batches in enumerate(steps, 1):
            grad_sum, w_total = None, 0.0
            for b, bs, idxs in micro_batches:
                x, y, sw, real = make_batch(train, b, bs, idxs)
                grads, stats = grad_step(master, non_trainable, x, y, sw)
                grad_sum = grads if grad_sum is None else add_grads(grad_sum, grads)
                w_total += float(sw.sum())
                win["stats"] = win["stats"] + stats
                win["tok"] += b * bs
                win["real"] += real
            master, opt_vars, grad_norm = apply_step(master, opt_vars, grad_sum, w_total)
            win["gnorm"] = win["gnorm"] + grad_norm
            win["n"] += 1
            win["nt"] += 1
            step += 1

            if step % args.log_steps == 0 or step == total_steps:
                nll, w, correct, ent = np.asarray(win["stats"]).tolist()
                gnorm = float(win["gnorm"]) / win["n"]  # also synchronizes with the GPU
                dt = time.time() - win["t"]
                lr = float(schedule(step - 1))
                ep = epoch + s_in_epoch / len(steps)
                print(f"step {step}/{total_steps} | epoch {ep:.2f} | loss {nll / w:.4f} | grad_norm {gnorm:.3f} | "
                      f"lr {lr:.2e} | entropy {ent / w:.3f} | acc {correct / w:.3f} | "
                      f"{win['tok'] / dt:,.0f} tok/s (real {win['real'] / dt:,.0f}) | {dt / max(win['nt'], 1):.1f}s/step | "
                      f"elapsed {(time.time() - t_start) / 60:.1f}m", flush=True)
                metrics_file.write(json.dumps({"step": step, "epoch": ep, "loss": nll / w, "grad_norm": gnorm,
                                               "lr": lr, "entropy": ent / w, "acc": correct / w}) + "\n")
                metrics_file.flush()
                win.update({"stats": jnp.zeros(4), "gnorm": 0.0, "n": 0, "nt": 0, "tok": 0, "real": 0, "t": time.time()})

            if args.eval_steps and step % args.eval_steps == 0 and s_in_epoch != len(steps):
                evaluate(step)
                win.update({"t": time.time(), "nt": 0, "tok": 0, "real": 0})
        evaluate(step)
        save_adapter(os.path.join(args.output_dir, f"epoch-{epoch + 1}"))
        print(f"Saved {args.output_dir}/epoch-{epoch + 1}", flush=True)
        win.update({"t": time.time(), "nt": 0, "tok": 0, "real": 0})

    save_adapter(args.output_dir)
    print(f"LoRA adapter saved to {args.output_dir} (per-epoch checkpoints in epoch-N/ subfolders; "
          f"pick the one with the best trade-off between the act and general eval losses)")


if __name__ == "__main__":
    main()
