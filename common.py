"""Shared setup: environment variables that must be set before Keras is imported."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")
# Quiet logging: 3 hides XLA/TensorFlow C++ errors such as the cuda_timer "Delay kernel timed out" messages.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")  # JAX preallocates this share of GPU memory
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
# Keep compiled GPU programs on disk: the models are compiled once per machine, later starts reuse them (set before jax is imported).
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "jax"))

import jax  # noqa: E402

DEFAULT_MODEL = "hf://google/gemma-2-27b-it"
LORA_FILE = "lora_weights.lora.h5"
CONFIG_FILE = "lora_config.json"


def require_gpu():
    # KerasHub imports TensorFlow (CPU) for text preprocessing; keep it away from the GPU.
    try:
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    gpus = [d for d in jax.devices() if d.platform in ("gpu", "cuda")]
    if not gpus:
        raise SystemExit(f"No GPU visible to JAX (devices: {jax.devices()}). See README, 'Verify the installation'.")
    print(f"GPUs: {gpus}")
