# simplePEFT

Small QLoRA fine-tuning project: a 4-bit (NF4) quantized 7B model with LoRA adapters, using PyTorch, Transformers, PEFT and bitsandbytes.

Defaults: `Qwen/Qwen2.5-7B-Instruct` fine-tuned on 2000 samples of `timdettmers/openassistant-guanaco`. Needs a Linux machine with an NVIDIA GPU (~12-16 GB VRAM) and a working CUDA driver (`nvidia-smi` should list the GPU).
Any 3-7B causal LM works via `--model` (e.g. `mistralai/Mistral-7B-v0.3`, `Qwen/Qwen2.5-3B-Instruct`).

## Requirements

| Requirement | Version / notes |
|---|---|
| OS | Linux x86_64 (e.g. Ubuntu 22.04 / 24.04) |
| GPU | NVIDIA, ~12-16 GB VRAM for 7B (a 3B model fits in ~8 GB) |
| NVIDIA driver | 525 or newer (supports CUDA 12.x) |
| Python | 3.10, 3.11 or 3.12 |
| Disk | ~20 GB free (model download ~15 GB plus pip packages) |
| Internet | Hugging Face Hub access for model and dataset downloads |

The CUDA toolkit does not need to be installed separately: the PyTorch and bitsandbytes wheels bundle the CUDA libraries. Only the NVIDIA driver is needed.

Python packages (pinned in [requirements.txt](requirements.txt)):

| Package | Version |
|---|---|
| torch | 2.5.1 |
| transformers | 4.46.3 |
| peft | 0.13.2 |
| bitsandbytes | 0.44.1 |
| datasets | 3.1.0 |
| accelerate | 1.1.1 |
| huggingface_hub | 0.26.2 |

## Installation

### 1. System packages (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
```

Check the GPU driver and Python version:

```bash
nvidia-smi          # must list your GPU; if not, install the NVIDIA driver first
python3 --version   # must be 3.10, 3.11 or 3.12
```

If `nvidia-smi` fails, install a driver (on Ubuntu: `sudo ubuntu-drivers autoinstall`, then reboot).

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

This installs all pinned packages, including the CUDA 12.4 build of PyTorch (the default PyPI wheel on Linux). The download is several GB.

### 4. Verify the installation

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -m bitsandbytes
```

The first command should print `2.5.1+cu124 True <your GPU name>`. The second should end with `SUCCESS!`. If `torch.cuda.is_available()` prints `False`, the driver is missing or too old.

### 5. Hugging Face token

Create a token (read access is enough, write access is needed for `--push_to_hub`) at https://huggingface.co/settings/tokens, then either:

```bash
export HF_TOKEN="hf_..."      # only for the current shell; never commit your token
```

or store it once outside the repo with `huggingface-cli login`.

For gated models (e.g. Llama), also accept the model's license on its Hugging Face page. The default Qwen model is not gated.

## Train

```bash
python train.py
python train.py --model Qwen/Qwen2.5-3B-Instruct --max_samples 500   # quicker/smaller
python train.py --push_to_hub your-username/qlora-adapter             # optional upload to the Hub
```

The adapter is saved to `outputs/qlora-adapter`. For long runs over SSH, use `nohup python train.py > train.log 2>&1 &` or `tmux`.

## Inference

```bash
python inference.py --prompt "### Human: What is QLoRA?### Assistant:"
```