"""One command for the whole evaluation with the trained Gemma gate. Run it after run_gate_pipeline.py.

  1  eval_rag.py validate    check the hand-written test data against the Act (seconds)
  2  gate calibration        only if the Gemma gate has no calibrated threshold yet
  3  eval_rag.py retrieval   retrieval accuracy: hit@k, MRR, gold provision in the LLM context (CPU)
  4  eval_rag.py gate        the Gemma gate on answerable / unanswerable questions: AUROC, accepts, refuses (GPU)
  5  eval_rag.py leakage     parametric leakage of the answering model behind the Gemma gate (GPU, 30-60 minutes)

and prints one summary (also saved to outputs/eval_rag/summary_gemma_gate.txt).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import eval_rag as ev

OUT = Path("outputs/eval_rag")
CALIBRATION = Path("data/processed/gate_calibration.json")
ADAPTER_FILE = "lora_weights.lora.h5"
DEFAULT_GATE_MODEL = "hf://google/gemma-2-9b-it"


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def summary_lines():
    lines = []
    retrieval = read_json(OUT / "retrieval.json")
    if retrieval:
        rows = list(retrieval.values())[-1]
        n = len(rows)
        hit = {k: sum(r["first"] is not None and r["first"] < k for r in rows) for k in (1, 3, 5)}
        mrr = sum(1 / (r["first"] + 1) for r in rows if r["first"] is not None) / n
        lines += ["RETRIEVAL (hand-written questions, final pipeline)",
                  f"  n={n} | hit@1 {hit[1] / n:.2f} | hit@3 {hit[3] / n:.2f} | hit@5 {hit[5] / n:.2f} | MRR {mrr:.2f}",
                  f"  gold provision in the LLM context: {ev.pct(sum(r['ctx_hit'] for r in rows), n)}"]
    gate = read_json(OUT / "gate.json")
    if gate and "gemma" in gate:
        g = gate["gemma"]
        lines += ["GEMMA GATE (hand-written answerable vs unanswerable cases)",
                  f"  AUROC {g['auroc']:.3f} | at the calibrated threshold {g['threshold']:.2f}: accepts "
                  f"{g['accepts_answerable']:.0%} of answerable, refuses {g['refuses_unanswerable']:.0%} of unanswerable"]
    leak = read_json(OUT / "leakage_gemma_gate.json")
    if leak:
        lines += ["LEAKAGE (answering model behind the Gemma gate)",
                  f"  RAG accuracy {leak['rag']:.0%} | answerable questions refused by the gate {leak['rag_false_refusals']:.0%}",
                  f"  gold removed: answers from memory {leak['no_gold_leaked']:.0%} | refused or abstained {leak['no_gold_abstained']:.0%}",
                  f"  counterfactual context: follows the changed context {leak['cf_follows']:.0%} | memory overrides {leak['cf_override']:.0%}",
                  f"  unanswerable questions: refused or abstained {leak['unanswerable_abstained']:.0%}",
                  f"  parametric-leakage risk (heuristic): {leak['risk']}"]
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="Answering model (default: the project default, Gemma 2 27B, untuned)")
    p.add_argument("--gate_model", default=DEFAULT_GATE_MODEL)
    p.add_argument("--gate_dir", default="outputs/gate-lora", help="The trained gate adapter")
    p.add_argument("--skip_retrieval", action="store_true")
    p.add_argument("--skip_leakage", action="store_true", help="Skip the long end-to-end leakage run")
    p.add_argument("--max_items", type=int, default=0, help="Quick check: use only the first N questions in the leakage run")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    py = sys.executable
    gate_args = ["--gate", "gemma", "--gate_model", args.gate_model, "--gate_adapter", args.gate_dir]
    if not (Path(args.gate_dir) / ADAPTER_FILE).exists():
        raise SystemExit(f"No trained gate in {args.gate_dir}. Run `python run_gate_pipeline.py` first.")
    calibrated = (read_json(CALIBRATION) or {}).get("gemma", {}).get("adapter") == args.gate_dir

    steps = [("1. validate the test data", [py, "eval_rag.py", "validate"], True),
             ("2. calibrate the Gemma gate", [py, "gate.py", "calibrate", "--gate", "gemma", "--gate_model", args.gate_model,
                                              "--gate_adapter", args.gate_dir], not calibrated),
             ("3. retrieval accuracy", [py, "eval_rag.py", "retrieval"], not args.skip_retrieval),
             ("4. Gemma gate on the hand-written questions", [py, "eval_rag.py", "gate"] + gate_args, True),
             ("5. leakage with the Gemma gate (long)",
              [py, "eval_rag.py", "leakage"] + gate_args + (["--model", args.model] if args.model else [])
              + (["--max_items", str(args.max_items)] if args.max_items else []), not args.skip_leakage)]
    t_all = time.time()
    for title, cmd, run in steps:
        print(f"\n=== {title}: {'RUN' if run else 'skip'}", flush=True)
        if not run:
            continue
        print("    " + " ".join(cmd), flush=True)
        if args.dry_run:
            continue
        t0 = time.time()
        code = subprocess.run(cmd).returncode
        if code != 0:
            raise SystemExit(f"\nStep failed: {title} (exit code {code}).")
        print(f"    done in {(time.time() - t0) / 60:.1f} min", flush=True)

    if args.dry_run:
        return
    text = "\n".join(["", "=" * 78, "SUMMARY"] + summary_lines() + ["=" * 78,
                      "Scoring is automatic; read samples of outputs/eval_rag/leakage_gemma_gate_details.jsonl before concluding."])
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_gemma_gate.txt").write_text(text, encoding="utf-8")
    print(f"\nFinished in {(time.time() - t_all) / 60:.1f} min. Saved {OUT / 'summary_gemma_gate.txt'}")


if __name__ == "__main__":
    main()
