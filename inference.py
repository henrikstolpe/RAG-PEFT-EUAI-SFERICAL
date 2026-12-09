"""Generate text with the base model plus a trained LoRA adapter."""
import argparse
import json
import os

import common  # noqa: F401  (sets environment variables before keras is imported)

import keras_hub


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", default="outputs/lora-adapter")
    p.add_argument("--prompt", default="What is LoRA fine-tuning?")
    p.add_argument("--max_length", type=int, default=400, help="Max total length in tokens (prompt + answer)")
    p.add_argument("--raw", action="store_true", help="Send the prompt as is instead of wrapping it in the Gemma chat template")
    args = p.parse_args()

    common.require_gpu()
    with open(os.path.join(args.adapter, common.CONFIG_FILE)) as f:
        cfg = json.load(f)

    model = keras_hub.models.GemmaCausalLM.from_preset(cfg["model"], dtype=cfg["dtype"])
    model.backbone.enable_lora(rank=cfg["lora_rank"])
    model.backbone.load_lora_weights(os.path.join(args.adapter, common.LORA_FILE))
    model.compile(sampler=keras_hub.samplers.TopPSampler(p=0.9, temperature=0.7))

    prompt = args.prompt if args.raw else f"<start_of_turn>user\n{args.prompt}<end_of_turn>\n<start_of_turn>model\n"
    print(model.generate(prompt, max_length=args.max_length))


if __name__ == "__main__":
    main()
