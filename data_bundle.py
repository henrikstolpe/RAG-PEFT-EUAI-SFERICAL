"""Keep the generated question data in the repository, so a new machine does not have to generate it again.

  python data_bundle.py save      pack data/processed/{synthetic_qa,oos_questions,general_prompts,gate_train,gate_val}.jsonl
                                  into data/generated/*.gz (commit that folder)
  python data_bundle.py restore   unpack them into data/processed/ (run_gate_pipeline.py does this by itself)
  python data_bundle.py restore --overwrite   also replace question files that already exist there

The stored files are only used when they were made for the same Act text (and, for the gate data, the same
hand-written test questions in data/eval), checked with fingerprints in data/generated/manifest.json.
Existing files in data/processed/ are never overwritten.
"""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ACT = Path("data/euaiact.txt")
DATA = Path("data/processed")
EVAL = Path("data/eval")
BUNDLE = Path("data/generated")
QA_FILES = ["synthetic_qa.jsonl", "oos_questions.jsonl", "general_prompts.jsonl"]
GATE_FILES = ["gate_train.jsonl", "gate_val.jsonl"]
MARKERS = {".qa_done": "synthetic_qa.jsonl", ".oos_done": "oos_questions.jsonl"}  # generate_data.py stage markers
META = "gate_data_meta.json"
WARN_BYTES = 50 * 1024 * 1024  # GitHub warns above 50 MB per file and refuses above 100 MB


def digest(paths):
    """Fingerprint of file contents; line endings are normalised so Windows and Linux checkouts agree."""
    h = hashlib.sha256()
    for p in map(Path, paths):
        h.update(p.name.encode() + b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n") if p.exists() else b"<missing>")
        h.update(b"\0")
    return h.hexdigest()


def gate_inputs(data_dir=DATA, eval_dir=EVAL, act=ACT):
    """Fingerprint of everything the gate data is built from."""
    data_dir, eval_dir = Path(data_dir), Path(eval_dir)
    return digest([act] + [data_dir / n for n in QA_FILES[:2] + ["general_prompts.jsonl"]]
                  + [eval_dir / f"{n}.jsonl" for n in ("retrieval", "facts", "unanswerable")])


def write_gate_meta(data_dir=DATA, eval_dir=EVAL, act=ACT):
    (Path(data_dir) / META).write_text(json.dumps({"inputs": gate_inputs(data_dir, eval_dir, act)}), encoding="utf-8")


def gate_data_current(data_dir=DATA, eval_dir=EVAL, act=ACT):
    """True if the gate data in data_dir was built from the current questions and test data."""
    meta = Path(data_dir) / META
    if not meta.exists():
        return False
    return json.loads(meta.read_text(encoding="utf-8")).get("inputs") == gate_inputs(data_dir, eval_dir, act)


def _pack(src, dst):
    with open(src, "rb") as f_in, open(dst, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:  # mtime=0: same bytes every time
        shutil.copyfileobj(f_in, gz)


def _unpack(src, dst):
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with gzip.open(src, "rb") as f_in, open(tmp, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    tmp.replace(dst)


def _lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def save(data_dir=DATA, eval_dir=EVAL, bundle_dir=BUNDLE, act=ACT):
    data_dir, bundle_dir = Path(data_dir), Path(bundle_dir)
    missing = [n for n in QA_FILES if not (data_dir / n).exists()]
    if missing:
        raise SystemExit(f"Nothing to store: {', '.join(missing)} not found in {data_dir}. Run `python run_gate_pipeline.py` first.")
    names = list(QA_FILES)
    gate_ok = all((data_dir / n).exists() for n in GATE_FILES) and gate_data_current(data_dir, eval_dir, act)
    if gate_ok:
        names += GATE_FILES
    else:
        print("Gate data (gate_train/gate_val) not stored: missing, or not built from the current questions and test data.")
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for old in bundle_dir.glob("*.gz"):
        old.unlink()
    files = {}
    for n in names:
        dst = bundle_dir / (n + ".gz")
        _pack(data_dir / n, dst)
        files[n] = {"lines": _lines(data_dir / n), "bytes": dst.stat().st_size}
        note = "  <-- large for GitHub (limit 100 MB)" if files[n]["bytes"] > WARN_BYTES else ""
        print(f"  {n}: {files[n]['lines']} lines -> {dst} ({files[n]['bytes'] / 1e6:.1f} MB){note}")
    manifest = {"act_sha256": digest([act]), "gate_inputs": gate_inputs(data_dir, eval_dir, act) if gate_ok else None, "files": files}
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"Stored in {bundle_dir}. Commit it: git add {bundle_dir} && git commit -m 'Store generated questions'")


def restore(data_dir=DATA, eval_dir=EVAL, bundle_dir=BUNDLE, act=ACT, dry_run=False, overwrite=False):
    """Unpack stored files that are missing in data_dir; returns the names restored (or that would be, with dry_run).

    With overwrite=True existing question files are replaced by the stored ones (the steps built from them then run again)."""
    data_dir, bundle_dir = Path(data_dir), Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("act_sha256") != digest([act]):
        print(f"Stored data in {bundle_dir} was made for a different Act text; not used.")
        return []
    data_dir.mkdir(parents=True, exist_ok=True)
    restored = []

    def take(name):
        src = bundle_dir / (name + ".gz")
        if name in manifest["files"] and src.exists() and (overwrite or not (data_dir / name).exists()):
            if not dry_run:
                _unpack(src, data_dir / name)
            restored.append(name)

    for n in QA_FILES:
        take(n)
    if not dry_run:
        for marker, name in MARKERS.items():
            if name in restored:
                (data_dir / marker).touch()
    stored_inputs = manifest.get("gate_inputs")
    if overwrite:  # the old gate data was built from the replaced questions
        for n in GATE_FILES + [META]:
            if not dry_run:
                (data_dir / n).unlink(missing_ok=True)
    if stored_inputs and not any((data_dir / n).exists() for n in GATE_FILES):
        if dry_run or gate_inputs(data_dir, eval_dir, act) == stored_inputs:
            for n in GATE_FILES:
                take(n)
            if not dry_run:
                write_gate_meta(data_dir, eval_dir, act)
        else:
            print("Stored gate data was built for other questions or test data; it will be rebuilt.")
    return restored


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["save", "restore"])
    p.add_argument("--overwrite", action="store_true", help="restore: replace existing question files (and delete the gate data built from them)")
    args = p.parse_args()
    if args.cmd == "save":
        save()
    else:
        done = restore(overwrite=args.overwrite)
        print("Restored: " + ", ".join(done) if done else "Nothing to restore.")


if __name__ == "__main__":
    main()
