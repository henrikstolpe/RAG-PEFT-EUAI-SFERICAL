# simplePEFT

Small LoRA fine-tuning project using **TensorFlow** (Keras 3 with the TensorFlow backend) and KerasHub. It fine-tunes `Gemma 2 9B Instruct` on 2000 samples of `timdettmers/openassistant-guanaco`, converted to Gemma's chat format.

Notes:
- This is **LoRA, not QLoRA**. 4-bit NF4 quantization (bitsandbytes) only exists for PyTorch. The base model is kept frozen in bfloat16 (~18 GB) and only the small LoRA adapters are trained, which fits easily on a large GPU such as a B300.
- LoRA is applied by KerasHub to the attention projection layers of the model.
- Any KerasHub Gemma preset works via `--model` (e.g. `hf://google/gemma-2-2b-it` for a smaller test run).

## Requirements

| Requirement | Version / notes |
|---|---|
| OS | Linux x86_64 (e.g. Ubuntu 22.04 / 24.04) |
| GPU | NVIDIA, compute capability 10.3 (Blackwell Ultra) |
| NVIDIA driver | 575 or newer (needed for CUDA 12.9 / compute capability 10.3) |
| Python | 3.11 or 3.12 |
| Disk | ~40 GB free (model download ~18 GB plus packages) |
| Internet | Hugging Face Hub access for the model and dataset |

The CUDA toolkit does not need to be installed separately: `tensorflow[and-cuda]` installs the CUDA 12 libraries via pip. Only the NVIDIA driver is needed.

Python packages (pinned in [requirements.txt](requirements.txt)):

| Package | Version |
|---|---|
| tensorflow[and-cuda] | 2.20.0 (2.21.0 has a bug where pip-installed CUDA libraries are not found, so no GPU is detected) |
| keras | 3.16.0 |
| keras-hub | 0.34.0 |
| datasets | 4.8.5 |

## Installation

### 1. System packages (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
```

Check the GPU driver and Python version:

```bash
nvidia-smi                                          # must list your GPU; driver >= 575
nvidia-smi --query-gpu=name,compute_cap --format=csv   # compute_cap should show 10.3
python3 --version                                   # must be 3.11 or 3.12
```

### 2. Clone and create the virtual environment

```bash
git clone https://github.com/henrikstolpe/simpleFT.git
cd simpleFT
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install the Python packages

```bash
pip install -r requirements.txt
```

pip picks the newest CUDA 12.x libraries allowed by TensorFlow (CUDA 12.9), which is what compute capability 10.3 needs. The download is several GB.

### 4. Verify the installation

```bash
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
python -c "import os; os.environ['KERAS_BACKEND']='tensorflow'; import keras, keras_hub; print(keras.__version__, keras.backend.backend(), keras_hub.__version__)"
```

The first command must list at least one `PhysicalDevice(name='/physical_device:GPU:0', ...)`. The second should print `3.16.0 tensorflow 0.34.0`.

### 5. Hugging Face token and model access

Create a token (read access is enough) at https://huggingface.co/settings/tokens, and accept the Gemma license at https://huggingface.co/google/gemma-2-9b-it. Then either:

```bash
export HF_TOKEN="hf_..."      # only for the current shell; never commit your token
```

or store it once outside the repo with `hf auth login` (the `hf` command is installed with the requirements).

The default model `hf://google/gemma-2-9b-it` is downloaded from Hugging Face and converted by KerasHub on load. To use the official Keras checkpoints from Kaggle instead, set `KAGGLE_USERNAME` and `KAGGLE_KEY` (after accepting the license on Kaggle) and pass `--model gemma2_instruct_9b_en`.

## Train

```bash
python train.py
python train.py --model hf://google/gemma-2-2b-it --max_samples 500   # quicker/smaller test run
python train.py --batch_size 8 --grad_accum 2                         # tune for your VRAM
```

The adapter is saved to `outputs/lora-adapter` (`lora_weights.lora.h5` and `lora_config.json`). For long runs over SSH use `tmux` or `nohup python train.py > train.log 2>&1 &`.

## Inference

```bash
python inference.py --prompt "What is LoRA fine-tuning?"
```

## Blackwell (compute capability 10.3) notes

The official TensorFlow 2.20 wheels are not built with native kernels for compute capability 10.3. TensorFlow falls back to JIT-compiling PTX kernels, so:
- The first step of the first run can take several minutes. `common.py` sets a large `CUDA_CACHE_MAXSIZE` so later runs reuse the cache.
- If you get XLA / `ptxas` errors, run with `python train.py --no_jit` to disable XLA.
- If TensorFlow does not see the GPU or fails with kernel errors, use NVIDIA's NGC TensorFlow container (`nvcr.io/nvidia/tensorflow`) or a TensorFlow build with CUDA 13 (`tensorflow-cuda13`, available from TensorFlow 2.22), which have native Blackwell Ultra support.

## Troubleshooting: TensorFlow does not find the GPU

`nvidia-smi` works but `tf.config.list_physical_devices('GPU')` prints `[]`, with a warning like `Cannot dlopen some GPU libraries` / `Skipping registering GPU devices`: TensorFlow cannot find the pip-installed CUDA libraries. TensorFlow 2.21.0 has this bug (tensorflow/tensorflow#113541), which is why 2.20.0 is pinned. Fix:

```bash
git pull   # make sure requirements.txt pins tensorflow[and-cuda]==2.20.0
pip uninstall -y tensorflow tensorflow-text
pip install -r requirements.txt
pip list | grep -i -E "^tensorflow"   # must show tensorflow 2.20.0 and tensorflow-text 2.20.1
```

If it still prints `[]`, point the dynamic linker at the pip-installed libraries (add to the end of `.venv/bin/activate` to make it permanent):

```bash
export LD_LIBRARY_PATH=$(python - <<'EOF'
import glob, os, site
sp = site.getsitepackages()[0]
print(":".join(sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))))
EOF
):$LD_LIBRARY_PATH
```

To see the exact reason, run `TF_CPP_MIN_LOG_LEVEL=0 python -c "import tensorflow as tf; tf.config.list_physical_devices('GPU')"` and look for `dlopen` or `libcu...` errors.
