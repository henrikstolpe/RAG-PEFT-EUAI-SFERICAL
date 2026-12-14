"""Build training and validation data for the answerability gate (CPU, uses the RAG index).

Every example is (question, retrieved context, label) where the label says whether the context can answer the question:

  pos       Yes   a stored question with the context the real pipeline retrieves, kept only when the question's
                  source provision is in that context
  hard_neg  No    the same kind of question, but the source provision (and its neighbours in the question's unit) is
                  removed from the retrieval, so the context is on-topic but lacks the answer. Dropped if the written
                  answer is still largely supported by the context (the answer may then be in another provision)
  oos       No    out-of-scope questions (other laws, case law, company advice, ...) from data/questions
  generic   No    general-purpose questions (general_prompts.jsonl) with the context retrieved for them

Validation questions come from provisions that are not used for training. Training and validation questions that
are near-duplicates of the hand-written questions in data/eval are removed, so the evaluation stays independent.
Needs: prepare_data.py, the stored questions in data/processed (synthetic_qa, general_prompts, oos_questions; unpacked
from data/questions by run_gate_pipeline.py or `python data_bundle.py restore`) and `python rag.py build`.
"""
import argparse
import json
import random
import time
import zlib
from pathlib import Path

import data_bundle
import rag


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def support(answer, context_tokens):
    toks = set(rag.tokenize(answer))
    return len(toks & context_tokens) / max(len(toks), 1)


def is_val_text(text):
    return zlib.crc32(text.encode("utf-8")) % 100 < 15  # stable split of free-standing questions


def main():
    p = argparse.ArgumentParser(description=__doc__, parents=[rag.common_parser()],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval_dir", default="data/eval")
    p.add_argument("--out_dir", default="data/processed")
    p.add_argument("--n_pos", type=int, default=2000)
    p.add_argument("--n_hard_neg", type=int, default=1200)
    p.add_argument("--n_oos", type=int, default=400)
    p.add_argument("--n_generic", type=int, default=300)
    p.add_argument("--val_n", type=int, default=300, help="Validation examples (40%% pos, 30%% hard_neg, 20%% oos, 10%% generic)")
    p.add_argument("--val_unit_frac", type=float, default=0.15, help="Share of provisions reserved for validation")
    p.add_argument("--train_rerank", action="store_true", help="Also run the (slow) re-ranker for training contexts")
    p.add_argument("--no_rerank_val", action="store_true", help="Skip the re-ranker for validation (no reranker-gate calibration)")
    p.add_argument("--max_support", type=float, default=0.8, help="Drop hard negatives whose context still supports the answer this much")
    p.add_argument("--max_sim", type=float, default=0.7, help="Drop questions this similar (Jaccard) to an evaluation question")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = random.Random(args.seed)
    print("Loading the index and the embedding / re-ranker models (the first run downloads about 1.5 GB)...", flush=True)
    index = rag.make_index(args)
    print("Models loaded.", flush=True)
    questions = index.questions
    if not questions or "unit" not in questions[0]:
        raise SystemExit("The index has no stored questions with source units. Run `python data_bundle.py restore`, then `python rag.py build`.")
    data_dir = Path(args.data_dir)
    oos = [r["question"] for r in rag.read_jsonl(data_dir / "oos_questions.jsonl")]
    generic = [r["question"] for r in rag.read_jsonl(data_dir / "general_prompts.jsonl")]
    if not oos or not generic:
        raise SystemExit("oos_questions.jsonl or general_prompts.jsonl not found in the data directory. "
                         "Run `python data_bundle.py restore` (it unpacks the stored questions).")

    eval_tokens = [set(rag.tokenize(r["question"])) for name in ("retrieval", "facts", "unanswerable")
                   for r in rag.read_jsonl(Path(args.eval_dir) / f"{name}.jsonl")]

    def too_similar(q):
        t = set(rag.tokenize(q))
        return any(jaccard(t, e) >= args.max_sim for e in eval_tokens)

    units = sorted({q["unit"] for q in questions})
    rng.shuffle(units)
    val_units = set(units[:max(1, int(args.val_unit_frac * len(units)))])
    split_idx = {"train": [], "val": []}
    for i, q in enumerate(questions):
        if not too_similar(q["question"]):
            split_idx["val" if q["unit"] in val_units else "train"].append(i)
    for s in split_idx.values():
        rng.shuffle(s)

    def make_row(split, q, ret, label, kind, unit, use_rerank):
        return {"split": split, "question": q, "context": index.context(ret["selected"]), "label": label, "kind": kind,
                "unit": unit, "rerank_score": ret["top_rerank"] if use_rerank else None}

    t_start = time.time()

    def progress(split, rows, target, kind):
        if len(rows) % 25 == 0:
            print(f"  [{split}] {len(rows)} examples so far (building {kind}, target {target}, "
                  f"{(time.time() - t_start) / 60:.1f} min elapsed)", flush=True)

    def build(split, n_pos, n_hard, n_oos, n_generic, use_rerank):
        print(f"Building the {split} set ({'with' if use_rerank else 'without'} the re-ranker)...", flush=True)
        cfg = {**rag.cfg_from_args(args), "rerank": use_rerank}
        kw = {"top_k": args.top_k, "candidates": args.candidates, "cfg": cfg}
        rows, idxs = [], split_idx[split]
        pos_idx, hard_idx = idxs[:len(idxs) // 2], idxs[len(idxs) // 2:]
        for qi in pos_idx:
            if sum(r["kind"] == "pos" for r in rows) >= n_pos:
                break
            q = questions[qi]
            ret = index.retrieve(q["question"], exclude_q=qi, **kw)
            if set(q["chunks"]) & set(ret["selected"]):
                rows.append(make_row(split, q["question"], ret, 1, "pos", q["unit"], use_rerank))
                progress(split, rows, n_pos + n_hard + n_oos + n_generic, "positives")
        for qi in hard_idx:
            if sum(r["kind"] == "hard_neg" for r in rows) >= n_hard:
                break
            q = questions[qi]
            ret = index.retrieve(q["question"], exclude_q=qi, exclude_chunks=set(q["chunks"]), **kw)
            if support(q["answer"], set(rag.tokenize(index.context(ret["selected"])))) < args.max_support:
                rows.append(make_row(split, q["question"], ret, 0, "hard_neg", q["unit"], use_rerank))
                progress(split, rows, n_pos + n_hard + n_oos + n_generic, "hard negatives")
        for kind, pool, n in (("oos", oos, n_oos), ("generic", generic, n_generic)):
            pool = [x for x in pool if not too_similar(x) and is_val_text(x) == (split == "val")]
            rng.shuffle(pool)
            for text in pool[:n]:
                rows.append(make_row(split, text, index.retrieve(text, **kw), 0, kind, None, use_rerank))
                progress(split, rows, n_pos + n_hard + n_oos + n_generic, kind)
        rng.shuffle(rows)
        counts = {k: sum(r["kind"] == k for r in rows) for k in ("pos", "hard_neg", "oos", "generic")}
        print(f"{split}: {len(rows)} examples {counts}", flush=True)
        return rows

    v = args.val_n
    val = build("val", int(0.4 * v), int(0.3 * v), int(0.2 * v), int(0.1 * v), not args.no_rerank_val)
    train = build("train", args.n_pos, args.n_hard_neg, args.n_oos, args.n_generic, args.train_rerank)

    out = Path(args.out_dir)
    for name, rows in (("gate_train", train), ("gate_val", val)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    data_bundle.write_gate_meta(data_dir, args.eval_dir)
    print(f"Wrote {out}/gate_train.jsonl ({len(train)}) and {out}/gate_val.jsonl ({len(val)})")


if __name__ == "__main__":
    main()
