# simplePEFT

Small QLoRA fine-tuning project: a 4-bit (NF4) quantized 7B model with LoRA adapters, using PyTorch, Transformers, PEFT and bitsandbytes.

Defaults: `Qwen/Qwen2.5-7B-Instruct` fine-tuned on 2000 samples of `timdettmers/openassistant-guanaco`. Needs a CUDA GPU with ~12–16 GB VRAM.
Any 3–7B causal LM works via `--model` (e.g. `mistralai/Mistral-7B-v0.3`, `Qwen/Qwen2.5-3B-Instruct`).

## Setup

Install a CUDA build of PyTorch from https://pytorch.org first, then:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:HF_TOKEN = "hf_..."   # never commit your token
```

## Train

```powershell
python train.py
python train.py --model Qwen/Qwen2.5-3B-Instruct --max_samples 500   # quicker/smaller
python train.py --push_to_hub your-username/qlora-adapter             # optional upload to the Hub
```

The adapter is saved to `outputs/qlora-adapter`.

## Inference

```powershell
python inference.py --prompt "### Human: What is QLoRA?### Assistant:"
```
