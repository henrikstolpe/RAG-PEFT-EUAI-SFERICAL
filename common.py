"""Shared setup: environment variables that must be set before TensorFlow/Keras are imported."""
import os

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
# Blackwell (compute capability 10.x) may JIT-compile PTX kernels; a big cache avoids repeating it every run.
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024**3))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import tensorflow as tf  # noqa: E402

DEFAULT_MODEL = "hf://google/gemma-2-9b-it"
LORA_FILE = "lora_weights.lora.h5"
CONFIG_FILE = "lora_config.json"


def require_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise SystemExit("No GPU visible to TensorFlow. Check nvidia-smi and README verification step.")
    print(f"GPUs: {gpus}")
