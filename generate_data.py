"""Generate synthetic training data with the BASE model (run this before train.py):

  1. Q&A pairs about every part of the AI Act in several styles (factual / scenario / explain).
     Many differently phrased questions per fact are what lets a LoRA adapter actually recall knowledge.
  2. General-purpose prompts (general_prompts.jsonl, no model needed): negatives for the answerability gate.
     With --replay_answers the base model also answers them (replay.jsonl); only the optional fine-tuning
     experiment (train.py) needs these answers: training on them next to the AI Act data keeps the adapter from
     drifting away from the model's normal behaviour (catastrophic forgetting).
  3. Out-of-scope questions for the gate, and a small held-out set of human-written general replies
     (used by train.py as a forgetting check).

Output goes to --out_dir. The script can be interrupted and restarted; finished work is kept.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import common  # noqa: F401  (sets environment variables before keras is imported)

import keras_hub
from datasets import disable_progress_bars, load_dataset

disable_progress_bars()

STYLES = {
    "factual": ("Write {n} diverse factual questions with precise answers: obligations, definitions, conditions, "
                "exceptions, numbers, deadlines, thresholds, penalties, who is responsible for what. "
                "Cover different parts of the source, including small details."),
    "scenario": ("Write {n} realistic practical scenario questions (for example a provider, deployer, importer, "
                 "distributor, authority or individual describes a situation and asks what applies). The answers must "
                 "explain which provisions apply and why, grounded in the source."),
    "explain": ("Write {n} questions asking for plain-language explanations: summaries, the purpose or rationale of a "
                "rule, comparisons between concepts, how provisions interact, or how a non-lawyer should understand "
                "them. Answers should be accurate and take 2-5 sentences."),
}

RULES = """Rules:
- Use ONLY information in the source above. Do not add outside knowledge and do not guess.
- Every question must be fully self-contained and name the "EU AI Act" (Regulation (EU) 2024/1689). Never write "the text", "the passage", "the source" or "above".
- Every answer must be accurate and complete, and cite the relevant article, paragraph, point or recital (for example "Article 5(1), point (a)" or "Recital 26").
- Write exactly {n} question-answer pairs in this format and nothing else:
Q1: <question>
A1: <answer>
Q2: <question>
A2: <answer>"""

QA_PATTERN = re.compile(r"Q\d*\s*[:.]\s*(.+?)\s*\n+\s*A\d*\s*[:.]\s*(.+?)(?=\n+\s*Q\d*\s*[:.]|\Z)", re.S)
BAD_QUESTION = re.compile(r"\b(the (provided |given )?(text|passage|excerpt|source)|this (article|recital|annex|section|text))\b", re.I)
BAD_ANSWER = re.compile(r"\b(the (provided |given )?(text|passage|excerpt|source)|as (stated|mentioned) above)\b", re.I)


def qa_prompt(unit, style, n):
    return (f"You are an expert in EU law preparing study material about the EU Artificial Intelligence Act.\n\n"
            f"SOURCE ({unit['label']}):\n{unit['header']}\n\n{unit['text']}\n\n"
            f"TASK: {STYLES[style].format(n=n)}\n{RULES.format(n=n)}")


def chat_prompt(question):
    return f"<start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def batched_generate(model, prompts, batch_size, max_length, stop_ids):
    """Yield (start, outputs) per batch. Batches are padded to a fixed size so XLA compiles only once."""
    print("  generating the first batch (includes XLA compilation, can take 10+ minutes for a 27B model)...", flush=True)
    for start in range(0, len(prompts), batch_size):
        t0 = time.time()
        batch = prompts[start:start + batch_size]
        padded = batch + [batch[-1]] * (batch_size - len(batch))
        outs = model.generate(padded, max_length=max_length, stop_token_ids=stop_ids, strip_prompt=True)
        print(f"  batch of {len(batch)} took {time.time() - t0:.0f}s", flush=True)
        yield start, outs[:len(batch)]


def parse_qa(raw):
    pairs = []
    for q, a in QA_PATTERN.findall(raw.split("<end_of_turn>")[0]):
        q, a = q.strip(), a.strip()
        if len(q) < 15 or len(a) < 20 or BAD_QUESTION.search(q) or BAD_ANSWER.search(a):
            continue
        if not re.search(r"AI Act|2024/1689|Artificial Intelligence Act", q):
            q = q.rstrip("?. ") + " under the EU AI Act?"
        pairs.append((q, a))
    return pairs


def generate_qa(model, args, stop_ids):
    raw_path = Path(args.out_dir) / "qa_raw.jsonl"
    units = read_jsonl(Path(args.out_dir) / "qa_units.jsonl")
    if args.limit:
        units = units[:args.limit]
    done = {(r["unit"], r["style"]) for r in read_jsonl(raw_path)}
    todo = [(u, s) for s in args.styles for u in units if (u["id"], s) not in done]
    print(f"Q&A generation: {len(todo)} requests to do ({len(done)} already done)", flush=True)

    prompts = [chat_prompt(qa_prompt(u, s, args.qa_per_request)) for u, s in todo]
    for start, outs in batched_generate(model, prompts, args.batch_size, args.qa_max_length, stop_ids):
        batch = todo[start:start + len(outs)]
        append_jsonl(raw_path, [{"unit": u["id"], "style": s, "raw": o} for (u, s), o in zip(batch, outs)])
        print(f"  Q&A {start + len(outs)}/{len(todo)}", flush=True)

    rows, per_style = [], {}
    for r in read_jsonl(raw_path):
        for q, a in parse_qa(r["raw"]):
            rows.append({"source": f"synth_{r['style']}", "unit": r["unit"], "question": q, "answer": a})
            per_style[r["style"]] = per_style.get(r["style"], 0) + 1
    out = Path(args.out_dir) / "synthetic_qa.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} Q&A pairs to {out} ({per_style})")


def first_pair(text):
    """Return the first (human, assistant) exchange of an openassistant-guanaco sample."""
    m = re.match(r"\s*###\s*Human:\s*(.*?)\s*###\s*Assistant:\s*(.*?)\s*(?:###\s*Human:|$)", text, re.S)
    return (m.group(1), m.group(2)) if m else (None, None)


def write_general_prompts(args):
    """General-purpose prompts (from a public chat dataset); they need no model."""
    out_path = Path(args.out_dir) / "general_prompts.jsonl"
    if out_path.exists():
        return
    ds = load_dataset(args.replay_dataset, split="train")
    prompts, seen = [], set()
    for ex in ds.shuffle(seed=args.seed):
        q, _ = first_pair(ex["text"])
        if q and 20 <= len(q) <= 1000 and q not in seen:
            seen.add(q)
            prompts.append(q)
        if len(prompts) >= args.replay_samples:
            break
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for q in prompts:
            f.write(json.dumps({"question": q}, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    print(f"Wrote {len(prompts)} general prompts to {out_path}")


def generate_replay(model, args, stop_ids):
    """The base model's own answers to the general prompts (only needed by train.py)."""
    out_path = Path(args.out_dir) / "replay.jsonl"
    done = {r["question"] for r in read_jsonl(out_path)}
    prompts = [r["question"] for r in read_jsonl(Path(args.out_dir) / "general_prompts.jsonl") if r["question"] not in done]
    print(f"Replay generation: {len(prompts)} prompts to do ({len(done)} already done)", flush=True)

    kept = 0
    texts = [chat_prompt(q) for q in prompts]
    for start, outs in batched_generate(model, texts, args.batch_size, args.replay_max_length, stop_ids):
        rows = []
        for q, o in zip(prompts[start:start + len(outs)], outs):
            if "<end_of_turn>" not in o:  # hit the length limit: drop incomplete answers
                continue
            a = o.split("<end_of_turn>")[0].strip()
            if a:
                rows.append({"source": "replay", "question": q, "answer": a})
        append_jsonl(out_path, rows)
        kept += len(rows)
        print(f"  replay {start + len(outs)}/{len(prompts)} (kept {kept})", flush=True)


OOS_TOPICS = [
    "the GDPR and how it interacts with AI systems", "the Digital Services Act", "the Digital Markets Act",
    "the NIS2 Directive and cybersecurity obligations", "the Data Act and data sharing", "the Cyber Resilience Act",
    "the revised Product Liability Directive and AI liability", "how individual EU Member States implement and enforce AI rules",
    "court cases, case law and enforcement statistics", "company-specific compliance advice, costs and consulting",
    "technical standards such as ISO/IEC, CEN and CENELEC", "AI regulation in the United States, the UK and China",
    "the history, politics and lobbying around the AI Act", "how machine learning and large language models work technically",
    "non-legal questions about artificial intelligence products and companies",
]


def generate_oos(model, args, stop_ids):
    """Questions that look like AI Act questions but cannot be answered from the Act: negatives for the gate."""
    out_path = Path(args.out_dir) / "oos_questions.jsonl"
    done = {(r["topic"], r["round"]) for r in read_jsonl(out_path)}
    todo = [(t, k) for t in OOS_TOPICS for k in range(args.oos_rounds) if (t, k) not in done]
    print(f"Out-of-scope questions: {len(todo)} requests to do ({len(done)} already done)", flush=True)
    prompts = [chat_prompt(
        f"Write 12 diverse questions that a user might ask a chatbot about {t}, in the context of EU AI regulation. "
        f"The questions must NOT be answerable from the text of the EU AI Act (Regulation (EU) 2024/1689) alone. "
        f"Vary the style: short and long, practical and theoretical. Write one question per line, without numbering "
        f"and without any other text.") for t, _ in todo]
    seen = {r["question"] for r in read_jsonl(out_path)}
    for start, outs in batched_generate(model, prompts, args.batch_size, args.replay_max_length, stop_ids):
        rows = []
        for (topic, k), o in zip(todo[start:start + len(outs)], outs):
            for line in o.split("<end_of_turn>")[0].splitlines():
                q = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
                if q.endswith("?") and 20 <= len(q) <= 250 and q not in seen:
                    seen.add(q)
                    rows.append({"topic": topic, "round": k, "question": q})
        append_jsonl(out_path, rows)
        print(f"  out-of-scope {start + len(outs)}/{len(todo)} (+{len(rows)} questions)", flush=True)


def write_general_val(args):
    out_path = Path(args.out_dir) / "general_human_val.jsonl"
    if out_path.exists():
        return
    ds = load_dataset(args.replay_dataset, split="test")
    rows = []
    for ex in ds.shuffle(seed=args.seed):
        q, a = first_pair(ex["text"])
        if q and a and 20 <= len(q) <= 1000 and len(a) <= 2500:
            rows.append({"source": "general_human", "question": q, "answer": a})
        if len(rows) >= 150:
            break
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} held-out human-written samples to {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=common.DEFAULT_MODEL, help="KerasHub preset or hf:// handle (the BASE model)")
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--styles", nargs="+", default=list(STYLES), choices=list(STYLES))
    p.add_argument("--qa_per_request", type=int, default=6)
    p.add_argument("--qa_max_length", type=int, default=2560, help="Prompt + generated tokens for Q&A requests")
    p.add_argument("--limit", type=int, default=0, help="Only use the first N Q&A units (quick test)")
    p.add_argument("--replay_dataset", default="timdettmers/openassistant-guanaco")
    p.add_argument("--replay_samples", type=int, default=3000, help="Number of general prompts")
    p.add_argument("--replay_max_length", type=int, default=1024, help="Prompt + generated tokens for replay answers and out-of-scope questions")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--skip_qa", action="store_true")
    p.add_argument("--replay_answers", action="store_true",
                   help="Also let the base model answer the general prompts (replay.jsonl); only train.py needs this")
    p.add_argument("--skip_oos", action="store_true", help="Skip the out-of-scope questions used to train the answerability gate")
    p.add_argument("--oos_rounds", type=int, default=4, help="Generations per out-of-scope topic (12 questions each)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not (Path(args.out_dir) / "qa_units.jsonl").exists():
        raise SystemExit(f"{args.out_dir}/qa_units.jsonl not found. Run `python prepare_data.py` first.")
    write_general_val(args)
    write_general_prompts(args)

    if args.skip_qa and args.skip_oos and not args.replay_answers:
        print("Done.")
        return
    common.require_gpu()
    model = keras_hub.models.GemmaCausalLM.from_preset(args.model, dtype=args.dtype)
    model.compile(sampler=keras_hub.samplers.TopPSampler(p=0.95, temperature=args.temperature, seed=args.seed))
    tok = model.preprocessor.tokenizer
    stop_ids = (tok.token_to_id("<end_of_turn>"), tok.end_token_id)

    if not args.skip_qa:
        generate_qa(model, args, stop_ids)
        (Path(args.out_dir) / ".qa_done").touch()
    if args.replay_answers:
        generate_replay(model, args, stop_ids)
        (Path(args.out_dir) / ".replay_done").touch()
    if not args.skip_oos:
        generate_oos(model, args, stop_ids)
        (Path(args.out_dir) / ".oos_done").touch()
    print("Done.")


if __name__ == "__main__":
    main()
