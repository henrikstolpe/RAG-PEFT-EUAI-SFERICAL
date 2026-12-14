"""The questions of this project are stored in the repository (data/questions/), written by hand from the text of the Act:
Q&A pairs for every provision, out-of-scope questions and general prompts. No model writes them.

  python data_bundle.py restore   make data/processed/{synthetic_qa,oos_questions,general_prompts}.jsonl equal to the
                                  stored files (run_gate_pipeline.py does this by itself)
  python data_bundle.py save      pack them again into data/questions/*.gz after you changed them in data/processed/;
                                  also stores the gate data (gate_train/gate_val) when it was built from them

The stored files are only used for the Act text they were written for, and the stored gate data only with the same
hand-written test questions in data/eval; fingerprints in data/questions/manifest.json check this.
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
BUNDLE = Path("data/questions")
QA_FILES = ["synthetic_qa.jsonl", "oos_questions.jsonl", "general_prompts.jsonl"]
GATE_FILES = ["gate_train.jsonl", "gate_val.jsonl"]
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
    return digest([act] + [data_dir / n for n in QA_FILES]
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
        raise SystemExit(f"Nothing to store: {', '.join(missing)} not found in {data_dir}.")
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
    print(f"Stored in {bundle_dir}. Commit it: git add {bundle_dir} && git commit -m 'Store the questions'")


def check_stored(bundle_dir=BUNDLE, act=ACT):
    """None if the stored questions can be used, otherwise a message saying why not."""
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        return f"The stored questions ({bundle_dir}/manifest.json) are missing. Restore them with `git checkout -- {bundle_dir}`."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("act_sha256") != digest([act]):
        return f"The questions in {bundle_dir} were written for a different Act text than {act}."
    absent = [n for n in QA_FILES if n not in manifest["files"] or not (bundle_dir / (n + ".gz")).exists()]
    if absent:
        return f"The stored questions in {bundle_dir} are incomplete: {', '.join(absent)} missing."
    return None


def restore(data_dir=DATA, eval_dir=EVAL, bundle_dir=BUNDLE, act=ACT, dry_run=False):
    """Make the question files in data_dir equal to the stored ones; returns the names that were (or would be) written.

    When the question files change, the gate data built from the old ones is deleted (the stored gate data is
    unpacked instead if it was built from the stored questions and the current test data)."""
    data_dir, bundle_dir = Path(data_dir), Path(bundle_dir)
    problem = check_stored(bundle_dir, act)
    if problem:
        raise SystemExit(problem)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    data_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for n in QA_FILES:
        src, dst = bundle_dir / (n + ".gz"), data_dir / n
        if dst.exists():
            with gzip.open(src, "rb") as f:
                if f.read() == dst.read_bytes():
                    continue  # already identical: leave it (and its file time) alone
        written.append(n)
        if not dry_run:
            _unpack(src, dst)
    changed = bool(written)
    if changed and not dry_run:
        for n in GATE_FILES + [META]:
            (data_dir / n).unlink(missing_ok=True)
    stored_inputs = manifest.get("gate_inputs")
    if stored_inputs and (changed or not any((data_dir / n).exists() for n in GATE_FILES)):
        if dry_run or gate_inputs(data_dir, eval_dir, act) == stored_inputs:
            for n in GATE_FILES:
                if n in manifest["files"]:
                    written.append(n)
                    if not dry_run:
                        _unpack(bundle_dir / (n + ".gz"), data_dir / n)
            if not dry_run:
                write_gate_meta(data_dir, eval_dir, act)
        else:
            print("Stored gate data was built for other questions or test data; it will be rebuilt.")
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["save", "restore"])
    args = p.parse_args()
    if args.cmd == "save":
        save()
    else:
        done = restore()
        print("Written: " + ", ".join(done) if done else "Already up to date.")


if __name__ == "__main__":
    main()
