"""Ask the model a question, with and without the trained LoRA adapter."""
import argparse
import json
import os

import common  # noqa: F401  (sets environment variables before keras is imported)

import keras_hub


def chat_prompt(question):
    return f"<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"


def answer(model, question, max_length, stop_ids):
    out = model.generate(chat_prompt(question), max_length=max_length, stop_token_ids=stop_ids, strip_prompt=True)
    return out.split("<end_of_turn>")[0].strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", default="outputs/euaiact-lora", help="Adapter folder (e.g. outputs/euaiact-lora/epoch-2)")
    p.add_argument("--prompt", default="Which AI practices are prohibited under Article 5 of the EU AI Act?")
    p.add_argument("--max_length", type=int, default=1024, help="Max total length in tokens (prompt + answer)")
    p.add_argument("--compare", action="store_true", help="Also print the answer of the base model without the adapter")
    p.add_argument("--interactive", action="store_true", help="Keep asking questions until you enter an empty line")
    args = p.parse_args()

    common.require_gpu()
    with open(os.path.join(args.adapter, common.CONFIG_FILE)) as f:
        cfg = json.load(f)

    model = keras_hub.models.GemmaCausalLM.from_preset(cfg["model"], dtype=cfg["dtype"])
    model.compile(sampler="greedy")
    tok = model.preprocessor.tokenizer
    stop_ids = (tok.token_to_id("<end_of_turn>"), tok.end_token_id)

    questions = [args.prompt]
    base_answers = {}
    if args.compare:
        # Generate with the plain base model first; the generate function is rebuilt after LoRA is enabled.
        for q in questions:
            base_answers[q] = answer(model, q, args.max_length, stop_ids)

    model.backbone.enable_lora(rank=cfg["lora_rank"], target_layer_names=cfg.get("lora_targets"))
    model.backbone.load_lora_weights(os.path.join(args.adapter, common.LORA_FILE))
    model.generate_function = None

    while True:
        q = questions.pop(0)
        if args.compare:
            if q not in base_answers:
                raise SystemExit("--compare only works with --prompt (not with --interactive)")
            print(f"\n=== BASE MODEL ===\n{base_answers[q]}")
        print(f"\n=== WITH ADAPTER ===\n{answer(model, q, args.max_length, stop_ids)}\n")
        if not args.interactive:
            break
        nxt = input("Question (empty to quit): ").strip()
        if not nxt:
            break
        questions.append(nxt)


if __name__ == "__main__":
    main()
