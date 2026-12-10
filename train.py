"""LoRA fine-tuning of Gemma 2 9B with Keras 3 (JAX backend) and KerasHub, using a custom training loop."""
import argparse
import json
import math
import os
import re
import time

import common  # noqa: F401  (sets environment variables before keras is imported)

import jax
import jax.numpy as jnp
import keras
import keras_hub
import numpy as np
from datasets import disable_progress_bars, load_dataset
from keras import ops

disable_progress_bars()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=common.DEFAULT_MODEL, help="KerasHub preset or hf:// handle")
    p.add_argument("--dataset", default="timdettmers/openassistant-guanaco")
    p.add_argument("--text_column", default="text")
    p.add_argument("--raw_text", action="store_true",
                   help="Use the text column as is (skip conversion from '### Human/### Assistant' to the Gemma chat format)")
    p.add_argument("--max_samples", type=int, default=2000)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--output_dir", default="outputs/lora-adapter")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4, help="Micro-batch size per forward/backward pass")
    p.add_argument("--grad_accum", type=int, default=4, help="Micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate")
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping (global norm)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--log_steps", type=int, default=5, help="Print a log line every N optimizer steps")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def to_gemma_chat(text):
    """Convert '### Human: ... ### Assistant: ...' dialogs to Gemma's turn format."""
    parts = re.split(r"###\s*(Human|Assistant):", text)
    out = []
    for role, content in zip(parts[1::2], parts[2::2]):
        content = content.strip()
        if content:
            out.append(f"<start_of_turn>{'user' if role == 'Human' else 'model'}\n{content}<end_of_turn>\n")
    return "".join(out) or text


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


def build_step_functions(model, optimizer, max_grad_norm):
    def loss_fn(trainable, non_trainable, x, y, sw):
        logits, _ = model.stateless_call(trainable, non_trainable, x, training=True)
        logp = jax.nn.log_softmax(logits.astype("float32"), axis=-1)
        nll = -jnp.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
        entropy = -jnp.sum(jnp.exp(logp) * logp, axis=-1)  # entropy of the predicted token distribution (nats)
        correct = (jnp.argmax(logp, axis=-1) == y).astype("float32")
        denom = jnp.maximum(jnp.sum(sw), 1.0)
        loss = jnp.sum(nll * sw) / denom
        return loss, jnp.stack([loss, jnp.sum(entropy * sw) / denom, jnp.sum(correct * sw) / denom])

    @jax.jit
    def grad_step(trainable, non_trainable, x, y, sw):
        grads, stats = jax.grad(loss_fn, has_aux=True)(trainable, non_trainable, x, y, sw)
        return [g.astype("float32") for g in grads], stats  # accumulate in float32

    @jax.jit
    def add_grads(a, b):
        return [u + v for u, v in zip(a, b)]

    @jax.jit
    def apply_step(trainable, opt_vars, grad_sum, n_micro):
        grads = [g / n_micro for g in grad_sum]
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in grads))
        scale = jnp.minimum(1.0, max_grad_norm / (grad_norm + 1e-6))
        grads = [(g * scale).astype(v.dtype) for g, v in zip(grads, trainable)]
        trainable, opt_vars = optimizer.stateless_apply(opt_vars, grads, trainable)
        return trainable, opt_vars, grad_norm

    return grad_step, add_grads, apply_step


def main():
    args = parse_args()
    common.require_gpu()
    token = os.environ.get("HF_TOKEN")

    dataset = load_dataset(args.dataset, split="train", token=token)
    dataset = dataset.shuffle(seed=args.seed).select(range(min(args.max_samples, len(dataset))))
    texts = [ex[args.text_column] for ex in dataset]
    if not args.raw_text:
        texts = [to_gemma_chat(t) for t in texts]

    model = keras_hub.models.GemmaCausalLM.from_preset(args.model, dtype=args.dtype)
    model.preprocessor.sequence_length = args.max_length
    model.backbone.enable_lora(rank=args.lora_rank)  # freezes the base weights, adds trainable adapters

    n_train = sum(int(np.prod(v.shape)) for v in model.trainable_variables)
    n_total = model.count_params()
    print(f"Model: {args.model} | trainable params: {n_train:,} of {n_total:,} ({100 * n_train / n_total:.2f}%)")

    micro_per_step = args.grad_accum
    samples_per_step = args.batch_size * micro_per_step
    steps_per_epoch = len(texts) // samples_per_step
    if steps_per_epoch < 1:
        raise SystemExit(f"Need at least batch_size*grad_accum = {samples_per_step} samples, got {len(texts)}.")
    total_steps = steps_per_epoch * args.epochs
    schedule = WarmupCosine(args.lr, total_steps, int(args.warmup_ratio * total_steps))
    optimizer = keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay)
    optimizer.build(model.trainable_variables)
    print(f"Training: {len(texts)} samples, {args.epochs} epoch(s), {total_steps} optimizer steps "
          f"(effective batch {samples_per_step})")

    grad_step, add_grads, apply_step = build_step_functions(model, optimizer, args.max_grad_norm)
    trainable = [v.value for v in model.trainable_variables]
    non_trainable = [v.value for v in model.non_trainable_variables]
    opt_vars = [v.value for v in optimizer.variables]

    rng = np.random.default_rng(args.seed)
    step, window_stats, window_gnorm, window_n = 0, 0.0, 0.0, 0
    t_start = time.time()
    t_window, timed_steps, tokens_all, tokens_real = t_start, 0, 0, 0
    for epoch in range(args.epochs):
        order = rng.permutation(len(texts))
        for s in range(steps_per_epoch):
            grad_sum = None
            for m in range(micro_per_step):
                idx = order[(s * micro_per_step + m) * args.batch_size:][: args.batch_size]
                x, y, sw = model.preprocessor([texts[i] for i in idx])
                x = {k: np.asarray(v) for k, v in x.items()}
                sw = np.asarray(sw, dtype="float32")
                tokens_all += sw.size
                tokens_real += int(sw.sum())
                grads, stats = grad_step(trainable, non_trainable, x, np.asarray(y), sw)
                grad_sum = grads if grad_sum is None else add_grads(grad_sum, grads)
                window_stats = window_stats + stats
            trainable, opt_vars, grad_norm = apply_step(trainable, opt_vars, grad_sum, float(micro_per_step))
            window_gnorm = window_gnorm + grad_norm
            window_n += 1
            timed_steps += 1
            step += 1

            if step == 1:
                # The first step includes XLA compilation; exclude it from the throughput numbers.
                grad_norm.block_until_ready()
                print(f"First step done in {time.time() - t_start:.0f}s (includes compilation)", flush=True)
                t_window, timed_steps, tokens_all, tokens_real = time.time(), 0, 0, 0

            if step % args.log_steps == 0 or step == total_steps:
                loss, entropy, acc = (np.asarray(window_stats) / (window_n * micro_per_step)).tolist()
                gnorm = float(window_gnorm) / window_n  # also synchronizes with the GPU
                dt = time.time() - t_window
                if timed_steps:
                    speed = (f"{tokens_all / dt:,.0f} tok/s (real {tokens_real / dt:,.0f}) | {dt / timed_steps:.2f}s/step")
                else:
                    speed = "tok/s n/a (compiling)"
                print(f"step {step}/{total_steps} | epoch {step / steps_per_epoch:.2f} | loss {loss:.4f} | "
                      f"grad_norm {gnorm:.3f} | lr {float(schedule(step - 1)):.2e} | entropy {entropy:.3f} | "
                      f"acc {acc:.3f} | {speed} | elapsed {(time.time() - t_start) / 60:.1f}m", flush=True)
                window_stats, window_gnorm, window_n = 0.0, 0.0, 0
                t_window, timed_steps, tokens_all, tokens_real = time.time(), 0, 0, 0

    for var, value in zip(model.trainable_variables, trainable):
        var.assign(value)
    os.makedirs(args.output_dir, exist_ok=True)
    model.backbone.save_lora_weights(os.path.join(args.output_dir, common.LORA_FILE))
    with open(os.path.join(args.output_dir, common.CONFIG_FILE), "w") as f:
        json.dump({"model": args.model, "lora_rank": args.lora_rank, "dtype": args.dtype,
                   "max_length": args.max_length}, f, indent=2)
    print(f"LoRA adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
