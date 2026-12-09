"""Shared setup: environment variables that must be set before Keras is imported."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import jax  # noqa: E402

DEFAULT_MODEL = "hf://google/gemma-2-9b-it"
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
