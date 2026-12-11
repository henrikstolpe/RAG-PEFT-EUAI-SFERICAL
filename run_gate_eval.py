"""One command for the whole evaluation with the trained Gemma gate. Run it after run_gate_pipeline.py.

  1  eval_rag.py validate    check the hand-written test data against the Act (seconds)
  2  gate calibration        only if the Gemma gate has no calibrated threshold yet
  3  eval_rag.py retrieval   retrieval accuracy (CPU)
  4  eval_rag.py gate        the Gemma gate on answerable / unanswerable questions (GPU)
  5  eval_rag.py leakage     the answering model behind the Gemma gate (GPU, 30-60 minutes)

The detailed output of every step goes to outputs/eval_rag/run_gate_eval.log (use --verbose to see it on screen).
The final result is five values, also saved to outputs/eval_rag/summary_gemma_gate.txt.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("outputs/eval_rag")
LOG = OUT / "run_gate_eval.log"
CALIBRATION = Path("data/processed/gate_calibration.json")
ADAPTER_FILE = "lora_weights.lora.h5"
DEFAULT_GATE_MODEL = "hf://google/gemma-2-9b-it"


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(value):
    return "n/a" if value is None else f"{value:.0%}"


def summary_lines():
    """The five headline values."""
    retrieval = read_json(OUT / "retrieval.json")
    leak = read_json(OUT / "leakage_gemma_gate.json")
    in_context = None
    if retrieval:
        rows = list(retrieval.values())[-1]
        in_context = sum(r["ctx_hit"] for r in rows) / len(rows)
    get = (lambda key: leak[key]) if leak else (lambda key: None)
    return ["RESULT (answering model behind the Gemma gate)",
            f"  Retrieval: correct provision reaches the model   {pct(in_context)}",
            f"  Answer accuracy, end to end                      {pct(get('rag'))}",
            f"  Refuses unanswerable questions                   {pct(get('unanswerable_abstained'))}",
            f"  Wrongly refuses answerable questions             {pct(get('rag_false_refusals'))}",
            f"  Follows the context, not its own memory          {pct(get('cf_follows'))}"]


def last_line(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4096))
            lines = [l.strip() for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
        return lines[-1][:110] if lines else ""
    except OSError:
        return ""


def run_step(title, cmd, verbose):
    """Run a command; its output goes to the log file, with a one-line heartbeat every minute."""
    if verbose:
        return subprocess.run(cmd).returncode
    LOG.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"\n##### {title}\n$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while True:
            try:
                return proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                print(f"    ... running for {(time.time() - t0) / 60:.0f} min | {last_line(LOG)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="Answering model (default: the project default, Gemma 2 27B, untuned)")
    p.add_argument("--gate_model", default=DEFAULT_GATE_MODEL)
    p.add_argument("--gate_dir", default="outputs/gate-lora", help="The trained gate adapter")
    p.add_argument("--skip_retrieval", action="store_true")
    p.add_argument("--skip_leakage", action="store_true", help="Skip the long end-to-end run")
    p.add_argument("--max_items", type=int, default=0, help="Quick check: use only the first N questions in the leakage run")
    p.add_argument("--verbose", action="store_true", help="Show the full output of every step instead of writing it to the log")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    py = sys.executable
    gate_args = ["--gate", "gemma", "--gate_model", args.gate_model, "--gate_adapter", args.gate_dir]
    if not args.dry_run and not (Path(args.gate_dir) / ADAPTER_FILE).exists():
        raise SystemExit(f"No trained gate in {args.gate_dir}. Run `python run_gate_pipeline.py` first.")
    calibrated = ((read_json(CALIBRATION) or {}).get("gemma") or {}).get("adapter") == args.gate_dir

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
        print(f"{title}: {'running' if run else 'skipped'}", flush=True)
        if not run or args.dry_run:
            continue
        t0 = time.time()
        code = run_step(title, cmd, args.verbose)
        if code != 0:
            tail = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-25:] if LOG.exists() and not args.verbose else []
            raise SystemExit(f"\nStep failed: {title} (exit code {code}).\n" + "\n".join(tail) +
                             (f"\n\nFull log: {LOG}" if not args.verbose else ""))
        print(f"    done in {(time.time() - t0) / 60:.1f} min", flush=True)

    if args.dry_run:
        return
    text = "\n".join(summary_lines())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary_gemma_gate.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text)
    print(f"\n(finished in {(time.time() - t_all) / 60:.0f} min; details in {OUT}/, full log {LOG})")


if __name__ == "__main__":
    main()
