# simplePEFT

Small LoRA fine-tuning project using **Keras 3 with the JAX backend** and KerasHub. It fine-tunes `Gemma 2 9B Instruct` on 2000 samples of `timdettmers/openassistant-guanaco`, converted to Gemma's chat format.

Notes:
- **Why JAX and not TensorFlow:** the GB300 is a Grace (ARM64) system, and the TensorFlow packages on PyPI for Linux ARM64 are built without CUDA (tensorflow/tensorflow#121157), so TensorFlow cannot use the GPU there. The code is plain Keras 3, so only the backend differs (`KERAS_BACKEND=jax`, set in `common.py`).
- This is **LoRA, not QLoRA**. 4-bit NF4 quantization (bitsandbytes) only exists for PyTorch. The base model is kept frozen in bfloat16 (~18 GB) and only the small LoRA adapters are trained, which fits easily on a large GPU such as a GB300.
- LoRA is applied by KerasHub to the attention projection layers of the model.
- Any KerasHub Gemma preset works via `--model` (e.g. `hf://google/gemma-2-2b-it` for a smaller test run).

## Requirements

| Requirement | Version / notes |
|---|---|
| OS | Linux, x86_64 or aarch64 (tested target: aarch64 GB300 host) |
| GPU | NVIDIA, compute capability 10.3 (Blackwell Ultra) |
| NVIDIA driver | 580 or newer (needed for CUDA 13) |
| Python | 3.11 (JAX 0.9.2 is the last release with Python 3.11 CUDA wheels for aarch64) or 3.12 |
| Disk | ~40 GB free (model download ~18 GB plus packages) |
| Internet | Hugging Face Hub access for the model and dataset |

The CUDA toolkit does not need to be installed separately: `jax[cuda13]` installs the CUDA 13 libraries via pip. Only the NVIDIA driver is needed.

Python packages (pinned in [requirements.txt](requirements.txt)):

| Package | Version |
|---|---|
| jax[cuda13] | 0.9.2 |
| keras | 3.16.0 |
| keras-hub | 0.34.0 |
| safetensors | 0.8.0 (needed by KerasHub to load `hf://` checkpoints) |
| datasets | 4.8.5 |

KerasHub also installs `tensorflow` and `tensorflow-text` (CPU only) for text preprocessing. This is expected; `common.py` hides the GPU from TensorFlow.

## Installation

### 1. System packages (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
```

Check the GPU driver, architecture and Python version:

```bash
nvidia-smi                                          # must list your GPU; driver >= 580
nvidia-smi --query-gpu=name,compute_cap --format=csv   # compute_cap should show 10.3
uname -m                                            # x86_64 or aarch64
python3 --version                                   # must be 3.11 or 3.12
```

### 2. Clone and create a NEW virtual environment

If you previously installed the TensorFlow version, delete the old environment first (`rm -rf .venv`) so no old CUDA 12 packages remain.

```bash
git clone https://github.com/henrikstolpe/simpleFT.git   # or: cd simpleFT && git pull
cd simpleFT
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install the Python packages

```bash
pip install -r requirements.txt
```

The download is several GB.

### 4. Verify the installation

```bash
python -c "import jax; print(jax.__version__, jax.devices())"
python -c "import os; os.environ['KERAS_BACKEND']='jax'; import keras, keras_hub; print(keras.__version__, keras.backend.backend(), keras_hub.__version__)"
```

The first command must print a CUDA device such as `[CudaDevice(id=0)]`, not `CpuDevice`. The second should print `3.16.0 jax 0.34.0`.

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
python train.py --log_steps 1                                         # log every optimizer step
```

Training uses a custom JAX loop (AdamW, linear warmup + cosine learning-rate decay, gradient clipping) and prints one line every `--log_steps` optimizer steps (default 5), averaged over those steps:

```
step 5/125 | epoch 0.04 | loss 1.9312 | grad_norm 0.412 | lr 1.33e-04 | entropy 2.104 | acc 0.512 | 21,500 tok/s (real 9,800) | 3.05s/step | elapsed 0.7m
```
(example output; the numbers are illustrative)

- `tok/s`: training throughput over the last log window, counting every token the GPU processes, including padding (sequences are padded to `--max_length`). `real` counts only non-padding tokens. The first step (XLA compilation) is excluded and reported separately as `First step done in ...s`.
- `loss`: next-token cross-entropy on the training tokens.
- `grad_norm`: global gradient norm before clipping (clipped to `--max_grad_norm`, default 1.0).
- `lr`: current learning rate (`--lr` is the peak, `--warmup_ratio` sets the warmup).
- `entropy`: mean entropy of the model's predicted next-token distribution, in nats.
- `acc`: next-token accuracy. `epoch` is fractional.

XLA/TensorFlow C++ logging is suppressed (`TF_CPP_MIN_LOG_LEVEL=3` in `common.py`). To see it again, run `TF_CPP_MIN_LOG_LEVEL=0 python train.py`.

The adapter is saved to `outputs/lora-adapter` (`lora_weights.lora.h5` and `lora_config.json`). For long runs over SSH use `tmux` or `nohup python train.py > train.log 2>&1 &`.

## Inference

```bash
python inference.py --prompt "What is LoRA fine-tuning?"
```

## Blackwell (compute capability 10.3) notes

- JAX 0.9.2 with CUDA 13 supports Blackwell Ultra, but the first training step compiles the model with XLA and can take several minutes.
- JAX reserves about 75% of GPU memory by default. To change this: `export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`.
- If out of memory, reduce `--batch_size` (and raise `--grad_accum`).

## Troubleshooting: JAX does not find the GPU

If `jax.devices()` prints only `CpuDevice`:
- Check `pip list | grep -i jax`: it must list `jax-cuda13-plugin` and `jax-cuda13-pjrt` (version 0.9.2).
- Check `nvidia-smi` shows driver 580 or newer.
- Run `JAX_PLATFORMS=cuda python -c "import jax; print(jax.devices())"` to print the real error instead of silently falling back to CPU, and send it along.