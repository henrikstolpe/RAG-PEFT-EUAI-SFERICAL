"""Check that this machine is ready to run the project (Linux, NVIDIA driver, Python, packages, JAX on the GPU, disk, access).

  python check_env.py            local checks (seconds)
  python check_env.py --online   also checks the Hugging Face token and the access to the Gemma models

Exit code 0 = ready (warnings are allowed), 1 = something must be fixed.
"""
import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

MIN_DRIVER = 580            # CUDA 13 (needed for compute capability 10.x, e.g. GB300)
MIN_DISK_GB = 150           # 27B + 9B Gemma weights, embedding models, generated data, checkpoints
MIN_GPU_GB = 100            # 27B answering model + 9B gate; benchmarks and training need more
MODELS = ["google/gemma-2-27b-it", "google/gemma-2-9b-it"]
results = []


def report(status, name, detail=""):
    results.append(status)
    mark = {"ok": "[ ok ]", "warn": "[warn]", "FAIL": "[FAIL]"}[status]
    print(f"{mark} {name}" + (f": {detail}" if detail else ""), flush=True)


def smi(query):
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15)
        return [l.strip() for l in out.stdout.splitlines() if l.strip()] if out.returncode == 0 else None
    except Exception:
        return None


def free_gb(path):
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def parse_requirements(path="requirements.txt"):
    pins = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)(\[[^\]]*\])?==([^\s#;]+)", line)
        if m:
            pins[m.group(1)] = m.group(3)
    return pins


def check_system():
    if platform.system() != "Linux":
        report("FAIL", "operating system", f"{platform.system()} (Linux is required)")
    else:
        report("ok", "operating system", f"Linux {platform.machine()}")
    v = sys.version_info
    if (v.major, v.minor) in ((3, 11), (3, 12)):
        report("ok", "Python", platform.python_version())
    else:
        report("FAIL", "Python", f"{platform.python_version()} (3.11 or 3.12 is required)")
    if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
        report("warn", "virtual environment", "not active (run: source .venv/bin/activate)")
    else:
        report("ok", "virtual environment", sys.prefix)


def check_gpu_driver():
    names, driver, cap, mem = smi("name"), smi("driver_version"), smi("compute_cap"), smi("memory.total")
    if not names:
        report("FAIL", "nvidia-smi", "not available or no GPU visible (driver installed? container started with GPU access?)")
        return
    report("ok", "GPU", f"{names[0]} x{len(names)}")
    major = int(driver[0].split(".")[0]) if driver else 0
    report("ok" if major >= MIN_DRIVER else "FAIL", "NVIDIA driver", f"{driver[0] if driver else '?'} (>= {MIN_DRIVER} required)")
    if cap:
        report("ok" if cap[0] == "10.3" else "warn", "compute capability",
               cap[0] + ("" if cap[0] == "10.3" else " (the tested target is 10.3 = GB300; other GPUs should work)"))
    if mem:
        gb = float(mem[0]) / 1024
        report("ok" if gb >= MIN_GPU_GB else "warn", "GPU memory", f"{gb:.0f} GB (>= {MIN_GPU_GB} GB recommended; use smaller models otherwise)")


def check_packages():
    from importlib import metadata

    bad = []
    for name, want in parse_requirements().items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            bad.append(f"{name} missing")
            continue
        if have != want:
            bad.append(f"{name} {have} (expected {want})")
    if bad:
        report("FAIL", "packages", "; ".join(bad) + " -> run: pip install -r requirements.txt")
    else:
        report("ok", "packages", "all pinned versions in requirements.txt match")


def check_jax():
    os.environ.setdefault("KERAS_BACKEND", "jax")
    try:
        import jax
        import jax.numpy as jnp

        gpus = [d for d in jax.devices() if d.platform in ("gpu", "cuda")]
        if not gpus:
            report("FAIL", "JAX GPU", f"only {jax.devices()} (is jax[cuda13] installed and the driver >= {MIN_DRIVER}? "
                                       f"try: JAX_PLATFORMS=cuda python -c 'import jax; print(jax.devices())')")
            return
        report("ok", "JAX GPU", f"JAX {jax.__version__}, {gpus[0].device_kind} x{len(gpus)}")
        x = jnp.ones((2048, 2048), dtype=jnp.bfloat16)
        float((x @ x).block_until_ready()[0, 0])
        report("ok", "GPU computation", "a bfloat16 matrix multiplication ran on the GPU")
    except Exception as e:
        report("FAIL", "JAX", f"{type(e).__name__}: {str(e)[:300]}")
        return
    try:
        import keras
        import keras_hub

        ok = keras.backend.backend() == "jax"
        report("ok" if ok else "FAIL", "Keras backend", f"{keras.backend.backend()} (Keras {keras.__version__}, KerasHub {keras_hub.__version__})")
    except Exception as e:
        report("FAIL", "Keras / KerasHub", f"{type(e).__name__}: {str(e)[:300]}")


def check_resources():
    for label, path in (("disk space (project)", "."), ("disk space (Hugging Face cache)",
                                                        os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))):
        gb = free_gb(path)
        report("ok" if gb >= MIN_DISK_GB else "warn", label, f"{gb:.0f} GB free in {path} (>= {MIN_DISK_GB} GB recommended; "
               f"set HF_HOME to a larger disk if needed)")
    try:
        mem_kb = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))
        report("ok" if mem_kb / 1e6 >= 64 else "warn", "system memory", f"{mem_kb / 1e6:.0f} GB")
    except Exception:
        report("warn", "system memory", "could not be read")
    missing = [p for p in ("data/euaiact.txt", "data/eval/retrieval.jsonl", "requirements.txt") if not Path(p).exists()]
    report("FAIL" if missing else "ok", "repository files", f"missing {missing}" if missing else "data/euaiact.txt and data/eval/ present")


def check_online():
    try:
        from huggingface_hub import get_token, hf_hub_download
    except Exception as e:
        report("FAIL", "huggingface_hub", str(e))
        return
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        report("FAIL", "Hugging Face token", "not set (export HF_TOKEN=hf_... or run: hf auth login)")
        return
    report("ok", "Hugging Face token", "found")
    for repo in MODELS:
        try:
            hf_hub_download(repo, "config.json", token=token)
            report("ok", f"access to {repo}", "config.json downloaded")
        except Exception as e:
            kind = type(e).__name__
            hint = "accept the licence on the model page" if "Gated" in kind or "403" in str(e) else "check the token and the network"
            report("FAIL", f"access to {repo}", f"{kind} ({hint}: https://huggingface.co/{repo})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--online", action="store_true", help="Also check the Hugging Face token and model access (needs internet)")
    args = p.parse_args()
    check_system()
    check_gpu_driver()
    check_packages()
    check_jax()
    check_resources()
    if args.online:
        check_online()
    fails, warns = results.count("FAIL"), results.count("warn")
    print(f"\n{'READY' if not fails else 'NOT READY'}: {fails} problem(s), {warns} warning(s)."
          + ("" if args.online else " (add --online to check the Hugging Face token and model access)"))
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
