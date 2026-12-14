"""Answerability gate: decide whether the retrieved provisions can answer the question BEFORE the answering model sees it.

If the provisions do not contain the answer, the system refuses instead of letting the answering model fill the gap from
the knowledge stored in its weights (parametric leakage).

Two gates, both producing a score where a HIGHER score means MORE answerable. The decision is `score >= threshold`:
  reranker  the best cross-encoder relevance score of the retrieved provisions (no training, CPU)
  gemma     a Gemma model with a LoRA adapter (train_gate.py) that answers Yes/No to "can this question be answered
            using only these provisions?"; the score is logit(Yes) - logit(No)

Calibration picks the threshold on held-out validation data (gate_val.jsonl, made by build_gate_data.py):
  python gate.py calibrate --gate reranker
  python gate.py calibrate --gate gemma --gate_adapter outputs/gate-lora
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

YES, NO = "Yes", "No"
CALIBRATION_FILE = "data/processed/gate_calibration.json"
DEFAULT_GATE_MODEL = "hf://google/gemma-2-9b-it"

GATE_PROMPT = (
    "You are checking a retrieval system for the EU Artificial Intelligence Act (Regulation (EU) 2024/1689).\n"
    "Decide whether the QUESTION can be answered completely and correctly using ONLY the PROVISIONS below. "
    "Answer No if the provisions are about a related topic but do not contain the specific information asked for, "
    "or if the question is about something else (other laws, general knowledge, company-specific advice).\n\n"
    "PROVISIONS:\n{context}\n\nQUESTION: {question}\n\n"
    "Can the question be answered using only these provisions? Answer with one word: Yes or No.")


def gate_prompt(question, context):
    return GATE_PROMPT.format(context=context, question=question)


def chat_prompt(text):
    return f"<start_of_turn>user\n{text}<end_of_turn>\n<start_of_turn>model\n"


# ---------- statistics ----------
def auroc(scores, labels):
    """Probability that a random answerable example scores higher than a random unanswerable one."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    uniq, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def rates(scores, labels, threshold):
    """(share of answerable examples accepted, share of unanswerable examples refused) at a threshold."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    accept = float((scores[labels == 1] >= threshold).mean()) if (labels == 1).any() else float("nan")
    refuse = float((scores[labels == 0] < threshold).mean()) if (labels == 0).any() else float("nan")
    return accept, refuse


def pick_threshold(scores, labels, target_refusal=None):
    """Best balanced accuracy, or (with target_refusal) the most permissive threshold that refuses at least that
    share of the unanswerable examples."""
    scores = np.asarray(scores, dtype=float)
    candidates = np.unique(np.concatenate([[scores.min() - 1.0], scores, [scores.max() + 1.0]]))
    best, best_value = None, -1.0
    for t in candidates:
        accept, refuse = rates(scores, labels, t)
        if target_refusal is not None:
            if refuse >= target_refusal and accept > best_value:
                best, best_value = float(t), accept
        elif (accept + refuse) / 2 > best_value:
            best, best_value = float(t), (accept + refuse) / 2
    if best is None:  # the target cannot be reached: refuse everything
        best = float(candidates[-1])
    return best


# ---------- gates ----------
class RerankerGate:
    name = "reranker"

    def __init__(self, threshold):
        self.threshold = threshold

    def decide(self, question, context, ret):
        score = ret.get("top_rerank")
        if score is None:
            raise SystemExit("The reranker gate needs the cross-encoder re-ranker (do not use --no_rerank).")
        return score >= self.threshold, float(score)


def _to_list(x):
    if hasattr(x, "to_list"):
        return x.to_list()
    if hasattr(x, "numpy"):
        return x.numpy().tolist()
    return np.asarray(x).tolist()


class GemmaGate:
    name = "gemma"

    def __init__(self, model_name, adapter=None, threshold=0.0, max_length=6144, step=1536):
        import common  # noqa: F401  (sets environment variables before keras is imported)
        import keras_hub

        common.require_gpu()
        self.model = keras_hub.models.GemmaCausalLM.from_preset(model_name, dtype="bfloat16")
        self.pre = self.model.preprocessor
        tok = self.pre.tokenizer
        self.ids = [tok.token_to_id(YES), tok.token_to_id(NO)]
        for word, i in zip((YES, NO), self.ids):
            if tok.id_to_token(i) != word:
                raise SystemExit(f"The tokenizer has no single token for {word!r}; cannot use it as a gate label.")
        if adapter:
            cfg = json.loads((Path(adapter) / common.CONFIG_FILE).read_text())
            self.model.backbone.enable_lora(rank=cfg["lora_rank"], target_layer_names=cfg.get("lora_targets"))
            self.model.backbone.load_lora_weights(str(Path(adapter) / common.LORA_FILE))
        self.threshold, self.max_length, self.step = threshold, max_length, step
        self._build()

    def _build(self):
        import jax
        import jax.numpy as jnp

        self._t = [v.value for v in self.model.trainable_variables]
        self._nt = [v.value for v in self.model.non_trainable_variables]
        ids = jnp.asarray(self.ids)

        def fn(t, nt, token_ids, mask, pos):
            logits, _ = self.model.stateless_call(t, nt, {"token_ids": token_ids, "padding_mask": mask}, training=False)
            return logits[0, pos][ids].astype("float32")

        self._fn = jax.jit(fn)

    def _encode(self, question, context):
        """Token ids and mask of the gate prompt, cut to the length bucket; also the prompt length."""
        words = context.split(" ")
        for _ in range(4):
            prompt = chat_prompt(gate_prompt(question, " ".join(words)))
            x = self.pre.generate_preprocess([prompt], sequence_length=self.max_length + 1)
            token_ids, mask = np.asarray(x["token_ids"]), np.asarray(x["padding_mask"]).astype(bool)
            n = int(mask.sum())
            if n <= self.max_length:
                break
            words = words[:int(len(words) * 0.85)]  # the question comes last, so shorten the context instead of truncating
        bucket = min(self.max_length, int(math.ceil(n / self.step)) * self.step)
        return token_ids[:, :bucket], mask[:, :bucket], n

    def score(self, question, context):
        """logit(Yes) - logit(No) for the first answer token."""
        token_ids, mask, n = self._encode(question, context)
        logits = np.asarray(self._fn(self._t, self._nt, token_ids, mask, np.int32(n - 1)))
        return float(logits[0] - logits[1])

    def warmup(self):
        """Compile every input length now (JAX compiles once per length bucket), so that no question has to wait for it."""
        for bucket in range(self.step, self.max_length + 1, self.step):
            self.score("warm-up", " ".join(["the"] * (bucket - 250)))

    def decide(self, question, context, ret=None):
        score = self.score(question, context)
        return score >= self.threshold, score


# ---------- calibration data and CLI helpers ----------
def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_threshold(name, path=CALIBRATION_FILE):
    data = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    if name not in data:
        raise SystemExit(f"No calibrated threshold for the {name} gate in {path}. Run `python gate.py calibrate --gate {name}` "
                         f"or pass --gate_threshold.")
    return data[name]["threshold"]


def add_gate_args(parser, choices=("none", "reranker", "gemma"), default="none"):
    parser.add_argument("--gate", choices=list(choices), default=default,
                        help="Answerability gate that refuses questions the retrieved provisions cannot answer")
    parser.add_argument("--gate_threshold", type=float, default=None, help="Default: the calibrated value")
    parser.add_argument("--gate_model", default=DEFAULT_GATE_MODEL, help="Base model of the Gemma gate")
    parser.add_argument("--gate_adapter", default=None, help="LoRA adapter of the Gemma gate (train_gate.py output)")
    parser.add_argument("--calibration", default=CALIBRATION_FILE)


def make_gate(args):
    if args.gate == "none":
        return None
    threshold = args.gate_threshold if args.gate_threshold is not None else load_threshold(args.gate, args.calibration)
    if args.gate == "reranker":
        return RerankerGate(threshold)
    return GemmaGate(args.gate_model, args.gate_adapter, threshold)


def cmd_calibrate(args):
    rows = read_jsonl(args.val)
    if not rows:
        raise SystemExit(f"{args.val} not found or empty. Run `python build_gate_data.py` first.")
    if args.gate == "reranker":
        rows = [r for r in rows if r.get("rerank_score") is not None]
        if not rows:
            raise SystemExit("The validation data has no re-ranker scores; run build_gate_data.py without --no_rerank_val.")
        scores = [r["rerank_score"] for r in rows]
    else:
        gate = GemmaGate(args.gate_model, args.gate_adapter)
        scores = []
        for n, r in enumerate(rows, 1):
            scores.append(gate.score(r["question"], r["context"]))
            if n % 25 == 0:
                print(f"  scored {n}/{len(rows)}", flush=True)
    labels = [r["label"] for r in rows]
    threshold = pick_threshold(scores, labels, args.target_refusal)
    accept, refuse = rates(scores, labels, threshold)
    print(f"{args.gate} gate on {len(rows)} validation examples: AUROC {auroc(scores, labels):.3f}")
    print(f"threshold {threshold:.3f}: accepts {accept:.0%} of answerable, refuses {refuse:.0%} of unanswerable")
    for kind in sorted({r["kind"] for r in rows}):
        s = np.array([sc for sc, r in zip(scores, rows) if r["kind"] == kind])
        lab = rows[[r["kind"] for r in rows].index(kind)]["label"]
        share = float((s >= threshold).mean()) if lab == 1 else float((s < threshold).mean())
        print(f"  {kind:14s} n={len(s):4d} {'accepted' if lab == 1 else 'refused '} {share:.0%}")
    path = Path(args.calibration)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[args.gate] = {"threshold": threshold, "auroc": auroc(scores, labels), "accepts_answerable": accept,
                       "refuses_unanswerable": refuse, "n": len(rows), "adapter": args.gate_adapter,
                       "target_refusal": args.target_refusal}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    print(f"Saved to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="choose the threshold on the validation data")
    c.add_argument("--gate", choices=["reranker", "gemma"], required=True)
    c.add_argument("--val", default="data/processed/gate_val.jsonl")
    c.add_argument("--gate_model", default=DEFAULT_GATE_MODEL)
    c.add_argument("--gate_adapter", default=None)
    c.add_argument("--calibration", default=CALIBRATION_FILE)
    c.add_argument("--target_refusal", type=float, default=None,
                   help="Refuse at least this share of unanswerable examples (e.g. 0.95); default: best balanced accuracy")
    c.set_defaults(fn=cmd_calibrate)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
