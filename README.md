# simplePEFT

Small QLoRA fine-tuning project: a 4-bit (NF4) quantized 7B model with LoRA adapters, using PyTorch, Transformers, PEFT and bitsandbytes.

Defaults: `Qwen/Qwen2.5-7B-Instruct` fine-tuned on 2000 samples of `timdettmers/openassistant-guanaco`. Needs a Linux machine with an NVIDIA GPU (~12-16 GB VRAM) and a working CUDA driver (`nvidia-smi` should list the GPU).
Any 3-7B causal LM works via `--model` (e.g. `mistralai/Mistral-7B-v0.3`, `Qwen/Qwen2.5-3B-Instruct`).

## Setup

```bash
git clone https://github.com/henrikstolpe/simpleFT.git
cd simpleFT
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt   # the default PyPI torch wheel on Linux includes CUDA support
python -c "import torch; print(torch.cuda.is_available())"   # should print True
export HF_TOKEN="hf_..."          # never commit your token
```

Alternatively run `huggingface-cli login` once to store the token outside the repo.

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