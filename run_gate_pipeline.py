"""One command for all preparation of the answerability gate, ending with a trained and calibrated Gemma gate.

Steps (each is skipped when its result already exists and is up to date, so the script is safe to re-run after an
interruption; use --force to redo the gate steps):

  1  prepare_data.py          parse the Act into chunks (CPU, seconds)
  2  generate_data.py         synthetic Q&A and out-of-scope questions with the base model, plus the general prompts
                              (GPU; minutes on a GB300; resumable; skipped when its stages are marked done)
  3  rag.py build             embedding index (CPU, minutes)
  4  build_gate_data.py       gate training/validation data (CPU, 10-30 minutes)
  5  gate.py calibrate        reranker threshold, so the evaluation can report both gates (seconds)
  6  train_gate.py            the Gemma gate: LoRA adapter on a Gemma model (GPU)
  7  gate.py calibrate        threshold of the Gemma gate on the validation data (GPU, minutes)

Afterwards run:  python run_gate_eval.py
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import data_bundle

DATA = Path("data/processed")
EVAL = Path("data/eval")
BUNDLE = Path("data/generated")
INDEX = Path("data/rag_index/meta.json")
CALIBRATION = DATA / "gate_calibration.json"
ADAPTER_FILE = "lora_weights.lora.h5"
DEFAULT_GATE_MODEL = "hf://google/gemma-2-9b-it"


def newer(a, *others):
    """True if file a exists and is at least as new as every existing file in others."""
    a = Path(a)
    return a.exists() and all(not Path(o).exists() or a.stat().st_mtime >= Path(o).stat().st_mtime for o in others)


def calibrated(name, after, adapter=None):
    if not newer(CALIBRATION, after):
        return False
    entry = json.loads(CALIBRATION.read_text()).get(name)
    return entry is not None and (adapter is None or entry.get("adapter") == adapter)


def index_ready():
    if not newer(INDEX, DATA / "chunks.jsonl", DATA / "synthetic_qa.jsonl"):
        return False
    meta = json.loads(INDEX.read_text(encoding="utf-8"))
    return bool(meta["questions"]) and "unit" in meta["questions"][0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="Base model for the data generation (default: the project default, Gemma 2 27B)")
    p.add_argument("--gate_model", default=DEFAULT_GATE_MODEL, help="Model of the gate")
    p.add_argument("--gate_dir", default="outputs/gate-lora", help="Where the gate adapter is saved")
    p.add_argument("--epochs", type=int, default=2, help="Gate training epochs")
    p.add_argument("--train_rerank", action="store_true",
                   help="Build the gate training contexts with the re-ranker too (slower, matches the real pipeline better)")
    p.add_argument("--skip_generate", action="store_true", help="Do not run generate_data.py (the generated data already exists)")
    p.add_argument("--force_generate", action="store_true", help="Run generate_data.py even if its stages are marked done")
    p.add_argument("--force", action="store_true", help="Redo the gate steps: gate data, training and calibration")
    p.add_argument("--dry_run", action="store_true", help="Only show which steps would run")
    args = p.parse_args()

    py = sys.executable
    adapter = Path(args.gate_dir) / ADAPTER_FILE
    # Questions stored in the repository (data/generated) are unpacked first, so a new machine need not generate them.
    restored = [] if args.force_generate else data_bundle.restore(DATA, EVAL, BUNDLE, dry_run=args.dry_run)
    if restored:
        print(f"Stored data in {BUNDLE}: {'would use' if args.dry_run else 'restored'} {', '.join(restored)}", flush=True)

    def have(name):
        return (DATA / name).exists() or name in restored

    gen = [py, "generate_data.py"] + (["--model", args.model] if args.model else [])
    for marker, name, flag in ((".qa_done", "synthetic_qa.jsonl", "--skip_qa"), (".oos_done", "oos_questions.jsonl", "--skip_oos")):
        if ((DATA / marker).exists() or name in restored) and not args.force_generate:
            gen.append(flag)
    # general_prompts.jsonl is new; data from an earlier version has the same prompts in replay.jsonl
    generated = all((DATA / m).exists() or n in restored for m, n in ((".qa_done", "synthetic_qa.jsonl"), (".oos_done", "oos_questions.jsonl"))) \
        and (have("general_prompts.jsonl") or have("replay.jsonl"))

    # The gate data is current when it was built from the present questions and test data (content fingerprint, not file times,
    # so data unpacked from the repository counts too).
    gate_files = [DATA / n for n in data_bundle.GATE_FILES]
    if all(f.exists() for f in gate_files):
        if (DATA / data_bundle.META).exists():
            gate_data_ok = data_bundle.gate_data_current(DATA, EVAL)
        else:  # built before the fingerprint existed: judge by file times once, then record it
            prompts_files = (DATA / "general_prompts.jsonl", DATA / "replay.jsonl")
            gate_data_ok = all(newer(f, INDEX, DATA / "oos_questions.jsonl", *prompts_files) for f in gate_files)
            if gate_data_ok and not args.dry_run:
                data_bundle.write_gate_meta(DATA, EVAL)
    else:
        gate_data_ok = all(n in restored for n in data_bundle.GATE_FILES)

    # (number, title, command, needed now?)
    steps = [
        (1, "prepare_data.py: parse the Act", [py, "prepare_data.py"], not (DATA / "chunks.jsonl").exists()),
        (2, "generate_data.py: synthetic questions and out-of-scope questions (GPU)", gen,
         not args.skip_generate and (args.force_generate or not generated)),
        (3, "rag.py build: embedding index", [py, "rag.py", "build"], not index_ready()),
        (4, "build_gate_data.py: gate training and validation data",
         [py, "build_gate_data.py"] + (["--train_rerank"] if args.train_rerank else []), not gate_data_ok or args.force),
        (5, "gate.py calibrate: reranker threshold", [py, "gate.py", "calibrate", "--gate", "reranker"],
         not calibrated("reranker", DATA / "gate_val.jsonl") or args.force),
        (6, "train_gate.py: train the Gemma gate (GPU)",
         [py, "train_gate.py", "--model", args.gate_model, "--output_dir", args.gate_dir, "--epochs", str(args.epochs)],
         not newer(adapter, DATA / "gate_train.jsonl") or args.force),
        (7, "gate.py calibrate: Gemma gate threshold (GPU)",
         [py, "gate.py", "calibrate", "--gate", "gemma", "--gate_model", args.gate_model, "--gate_adapter", args.gate_dir],
         not calibrated("gemma", adapter, args.gate_dir) or args.force),
    ]
    # New data invalidates what is built from it. The gate data is not listed after steps 1-3: it carries a fingerprint of its
    # inputs, so it is rebuilt exactly when those change. A retrained gate must be recalibrated.
    invalidates = {1: {3}, 2: {3}, 4: {5, 6, 7}, 6: {7}}

    forced, t_all = set(), time.time()
    for number, title, cmd, needed in steps:
        run = needed or number in forced
        print(f"\n=== {number}. {title}: {'RUN' if run else 'skip (already done)'}", flush=True)
        if not run:
            continue
        forced |= invalidates.get(number, set())
        print("    " + " ".join(cmd), flush=True)
        if args.dry_run:
            continue
        t0 = time.time()
        code = subprocess.run(cmd).returncode
        if code != 0:
            raise SystemExit(f"\nStep {number} failed (exit code {code}). Fix the problem and run this script again; "
                             f"finished steps are skipped.")
        print(f"    done in {(time.time() - t0) / 60:.1f} min", flush=True)

    extra = (f" --gate_model {args.gate_model}" if args.gate_model != DEFAULT_GATE_MODEL else "") + \
            (f" --gate_dir {args.gate_dir}" if args.gate_dir != "outputs/gate-lora" else "")
    print(f"\nFinished in {(time.time() - t_all) / 60:.1f} min. Next: python run_gate_eval.py{extra}")
    if not (BUNDLE / "manifest.json").exists() and not args.dry_run:
        print(f"Tip: `python data_bundle.py save` packs the generated questions into {BUNDLE}; committed to the repository, "
              f"a new machine can skip steps 2 and 4.")


if __name__ == "__main__":
    main()
