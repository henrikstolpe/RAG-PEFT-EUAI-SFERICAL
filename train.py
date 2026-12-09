"""LoRA fine-tuning of Gemma 2 9B with Keras 3 (TensorFlow backend) and KerasHub."""
import argparse
import json
import os
import re

import common  # noqa: F401  (sets environment variables before keras is imported)

import keras
import keras_hub
from datasets import load_dataset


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
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--no_jit", action="store_true", help="Disable XLA compilation (use if XLA/ptxas errors occur)")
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


def main():
    args = parse_args()
    common.require_gpu()
    token = os.environ.get("HF_TOKEN")

    dataset = load_dataset(args.dataset, split="train", token=token)
    dataset = dataset.shuffle(seed=42).select(range(min(args.max_samples, len(dataset))))
    texts = [ex[args.text_column] for ex in dataset]
    if not args.raw_text:
        texts = [to_gemma_chat(t) for t in texts]

    model = keras_hub.models.GemmaCausalLM.from_preset(args.model, dtype=args.dtype)
    model.preprocessor.sequence_length = args.max_length
    model.backbone.enable_lora(rank=args.lora_rank)  # freezes the base weights, adds trainable adapters
    model.summary()

    optimizer = keras.optimizers.AdamW(
        learning_rate=args.lr,
        weight_decay=0.01,
        gradient_accumulation_steps=args.grad_accum if args.grad_accum > 1 else None,
    )
    optimizer.exclude_from_weight_decay(var_names=["bias", "scale"])
    model.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=optimizer,
        weighted_metrics=[keras.metrics.SparseCategoricalAccuracy()],
        jit_compile=not args.no_jit,
    )
    model.fit(texts, epochs=args.epochs, batch_size=args.batch_size)

    os.makedirs(args.output_dir, exist_ok=True)
    model.backbone.save_lora_weights(os.path.join(args.output_dir, common.LORA_FILE))
    with open(os.path.join(args.output_dir, common.CONFIG_FILE), "w") as f:
        json.dump({"model": args.model, "lora_rank": args.lora_rank, "dtype": args.dtype,
                   "max_length": args.max_length}, f, indent=2)
    print(f"LoRA adapter saved to {args.output_dir}")


if __name__ == "__main__":
    main()
