"""Fine-tune a LoRA adapter that turns Gemma into an answerability gate (Keras 3, JAX backend).

The model reads the retrieved provisions and a question and must answer "Yes" or "No": can the question be answered
using ONLY these provisions? The loss is computed on that single answer token. Data: gate_train.jsonl / gate_val.jsonl
from build_gate_data.py. Afterwards run `python gate.py calibrate --gate gemma --gate_adapter <output_dir>`.
"""
import argparse
import json
import os
import time
from pathlib import Path

import common  # noqa: F401  (sets environment variables before keras is imported)

import jax.numpy as jnp
import keras
import keras_hub
import numpy as np

import gate as G
import train as T


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=G.DEFAULT_GATE_MODEL, help="Base model (KerasHub preset or hf:// handle)")
    p.add_argument("--data_dir", default="data/processed")
    p.add_argument("--output_dir", default="outputs/gate-lora")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max_length", type=int, default=6144, help="Tokens per example (question + context + instructions)")
    p.add_argument("--bucket_step", type=int, default=1536, help="Examples are padded to a multiple of this (fewer compiled shapes)")
    p.add_argument("--micro_batch_tokens", type=int, default=6144, help="Tokens per forward/backward pass; lower it if memory runs out")
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_targets", nargs="+", default=T.DEFAULT_TARGETS)
    p.add_argument("--max_samples", type=int, default=0, help="Use at most N training examples (smoke test)")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--log_steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def to_samples(rows):
    return [T.to_sample({"source": "gate", "question": G.gate_prompt(r["question"], r["context"]),
                         "answer": G.YES if r["label"] else G.NO}) for r in rows]


def focus_on_answer_token(d):
    """Keep loss only on the first answer token (Yes/No), not on the end-of-turn tokens after it."""
    for i in range(len(d["nx"])):
        nz = np.flatnonzero(d["sw"][i])
        if len(nz) > 1:
            d["sw"][i, nz[1:]] = 0.0


def main():
    args = parse_args()
    common.require_gpu()
    rng = np.random.default_rng(args.seed)
    train_rows = G.read_jsonl(Path(args.data_dir) / "gate_train.jsonl")
    val_rows = G.read_jsonl(Path(args.data_dir) / "gate_val.jsonl")
    if not train_rows or not val_rows:
        raise SystemExit(f"No gate data in {args.data_dir}. Run `python build_gate_data.py` first.")
    if args.max_samples:
        train_rows, val_rows = train_rows[:args.max_samples], val_rows[:max(20, args.max_samples // 5)]
    print(f"Examples: train {len(train_rows)} (Yes {sum(r['label'] for r in train_rows)}), "
          f"validation {len(val_rows)} (Yes {sum(r['label'] for r in val_rows)})")

    model = keras_hub.models.GemmaCausalLM.from_preset(args.model, dtype=args.dtype)
    pre = model.preprocessor
    pre.sequence_length = args.max_length
    tok = pre.tokenizer
    for word in (G.YES, G.NO):
        if tok.id_to_token(tok.token_to_id(word)) != word:
            raise SystemExit(f"The tokenizer has no single token for {word!r}.")

    print("Tokenizing...", flush=True)
    train = T.tokenize_samples(pre, to_samples(train_rows), args.max_length)
    val = T.tokenize_samples(pre, to_samples(val_rows), args.max_length)
    for d in (train, val):
        focus_on_answer_token(d)
    print(f"Train: {len(train['nx'])} examples (dropped {train['dropped']} that exceed {args.max_length} tokens) | "
          f"validation: {len(val['nx'])} | longest example {int(train['nx'].max())} tokens")

    model.backbone.enable_lora(rank=args.lora_rank, target_layer_names=args.lora_targets)
    tv = model.trainable_variables
    n_train = sum(int(np.prod(v.shape)) for v in tv)
    print(f"Model: {args.model} | LoRA rank {args.lora_rank} | trainable params {n_train:,} of {model.count_params():,}")
    dtypes = [v.dtype for v in tv]
    master = [jnp.asarray(v.value, dtype=jnp.float32) for v in tv]
    shadow = [keras.Variable(initializer="zeros", shape=v.shape, dtype="float32", trainable=True, name=f"master_{i}")
              for i, v in enumerate(tv)]

    buckets = T.make_buckets(args.max_length, args.bucket_step)
    plans = []
    for _ in range(args.epochs):
        batches = T.plan_batches(train, range(len(train["nx"])), args.micro_batch_tokens, buckets, rng)
        plans.append([batches[i:i + args.grad_accum] for i in range(0, len(batches), args.grad_accum)])
    val_plan = T.plan_batches(val, range(len(val["nx"])), args.micro_batch_tokens, buckets, np.random.default_rng(0))
    total_steps = sum(len(p) for p in plans)
    schedule = T.WarmupCosine(args.lr, total_steps, int(args.warmup_ratio * total_steps))
    optimizer = keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay)
    optimizer.build(shadow)
    opt_vars = [v.value for v in optimizer.variables]
    non_trainable = [v.value for v in model.non_trainable_variables]
    grad_step, eval_step, add_grads, apply_step = T.build_functions(model, optimizer, dtypes, args.max_grad_norm)
    print(f"Training: {args.epochs} epoch(s), {total_steps} optimizer steps", flush=True)

    shapes = {(b, bs) for p in plans for s in p for b, bs, _ in s} | {(b, bs) for b, bs, _ in val_plan}
    t0 = time.time()
    for b, bs in sorted(shapes):
        x = {"token_ids": np.zeros((bs, b), np.int32), "padding_mask": np.ones((bs, b), bool)}
        y, sw = np.zeros((bs, b), np.int32), np.zeros((bs, b), np.float32)
        grad_step(master, non_trainable, x, y, sw)[1].block_until_ready()
        eval_step(master, non_trainable, x, y, sw).block_until_ready()
    zero = [jnp.zeros_like(m) for m in master]
    apply_step(master, opt_vars, add_grads(zero, zero), 1.0)[2].block_until_ready()
    print(f"Compiled {len(shapes)} batch shapes in {time.time() - t0:.0f}s", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)

    def evaluate(step):
        total = jnp.zeros(4)
        for b, bs, idxs in val_plan:
            x, y, sw, _ = T.make_batch(val, b, bs, idxs)
            total = total + eval_step(master, non_trainable, x, y, sw)
        nll, w, correct, _ = np.asarray(total).tolist()
        print(f"EVAL step {step} | validation loss {nll / w:.4f} | Yes/No token accuracy {correct / w:.3f}", flush=True)

    def save_adapter(path):
        os.makedirs(path, exist_ok=True)
        for var, m in zip(tv, master):
            var.assign(m.astype(var.dtype))
        model.backbone.save_lora_weights(os.path.join(path, common.LORA_FILE))
        with open(os.path.join(path, common.CONFIG_FILE), "w") as f:
            json.dump({"model": args.model, "lora_rank": args.lora_rank, "lora_targets": args.lora_targets,
                       "dtype": args.dtype, "max_length": args.max_length, "task": "answerability_gate"}, f, indent=2)

    evaluate(0)
    step, t_start = 0, time.time()
    win = {"stats": jnp.zeros(4), "gnorm": 0.0, "n": 0, "t": time.time()}
    for epoch, steps in enumerate(plans):
        for micro_batches in steps:
            grad_sum, w_total = None, 0.0
            for b, bs, idxs in micro_batches:
                x, y, sw, _ = T.make_batch(train, b, bs, idxs)
                grads, stats = grad_step(master, non_trainable, x, y, sw)
                grad_sum = grads if grad_sum is None else add_grads(grad_sum, grads)
                w_total += float(sw.sum())
                win["stats"] = win["stats"] + stats
            master, opt_vars, grad_norm = apply_step(master, opt_vars, grad_sum, max(w_total, 1.0))
            win["gnorm"] = win["gnorm"] + grad_norm
            win["n"] += 1
            step += 1
            if step % args.log_steps == 0 or step == total_steps:
                nll, w, correct, _ = np.asarray(win["stats"]).tolist()
                print(f"step {step}/{total_steps} | epoch {epoch + 1} | loss {nll / max(w, 1):.4f} | "
                      f"acc {correct / max(w, 1):.3f} | grad_norm {float(win['gnorm']) / win['n']:.3f} | "
                      f"lr {float(schedule(step - 1)):.2e} | {(time.time() - win['t']) / win['n']:.1f}s/step | "
                      f"elapsed {(time.time() - t_start) / 60:.1f}m", flush=True)
                win.update({"stats": jnp.zeros(4), "gnorm": 0.0, "n": 0, "t": time.time()})
        evaluate(step)
        save_adapter(os.path.join(args.output_dir, f"epoch-{epoch + 1}"))
        print(f"Saved {args.output_dir}/epoch-{epoch + 1}", flush=True)

    save_adapter(args.output_dir)
    print(f"Gate adapter saved to {args.output_dir}. Next: python gate.py calibrate --gate gemma --gate_adapter {args.output_dir}")


if __name__ == "__main__":
    main()
