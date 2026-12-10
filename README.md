# simplePEFT: teach a model the EU AI Act with LoRA

Fine-tunes **Gemma 2 27B Instruct** with a LoRA adapter (Keras 3, JAX backend, KerasHub) so that it knows the content of **Regulation (EU) 2024/1689, the EU AI Act** ([data/euaiact.txt](data/euaiact.txt)), while keeping its general abilities.

## How the knowledge gets in (and how forgetting is limited)

Training on the raw text alone teaches a model to continue the text, but it is poor at *answering questions* about it. So the pipeline builds a mix of data:

| Data | Made by | Purpose |
|---|---|---|
| `docs` | `prepare_data.py` | Every recital, article and annex (reflowed, footnotes and page headers removed), with a context header such as `Chapter III › Section 2 › Article 9`. Loss on every token. |
| `template` | `prepare_data.py` | Exact Q&A: quote Article N / recital N, titles, which chapter an article is in, article lists per chapter, all 68 definitions of Article 3. Loss on the answer only. |
| `synthetic` | `generate_data.py` | The base model writes ~18 Q&A pairs for every part of the Act in 3 styles (factual, practical scenarios, plain-language explanations), grounded in the source text. Many different phrasings of each fact is what makes recall work. |
| `replay` | `generate_data.py` | The base model's **own** answers to 3000 general prompts, mixed in 1:1 with the AI Act data. Training on its own outputs anchors the adapter to the model's normal behaviour (self-distillation replay). |

Other safeguards against catastrophic forgetting: the base weights are frozen (LoRA only), a moderate rank (32) and learning rate (1e-4) with warmup + cosine decay, gradient clipping, loss only on the answer tokens of Q&A samples, LoRA weights trained in float32, and **held-out evaluation sets** that are scored every 50 steps and at every epoch end:

- `act`: held-out AI Act questions. This loss should go **down**.
- `general_self`: held-out answers of the base model. If this rises a lot, the adapter is drifting away from the base model.
- `general_human`: held-out human-written replies. This should stay roughly **flat** (a rise of up to ~0.05-0.1 is normal).

The adapter is saved after every epoch (`outputs/euaiact-lora/epoch-N/`), so you can pick the epoch with the best trade-off.

## Requirements

| Requirement | Version / notes |
|---|---|
| OS | Linux, x86_64 or aarch64 (tested target: aarch64 GB300 host) |
| GPU | NVIDIA with ~150 GB free memory for the 27B model (GB300: 284 GB). For a smaller GPU use `--model hf://google/gemma-2-9b-it` |
| NVIDIA driver | 580 or newer (needed for CUDA 13) |
| Python | 3.11 (JAX 0.9.2 is the last release with Python 3.11 CUDA wheels for aarch64) or 3.12 |
| Disk | ~120 GB free (27B download ~55 GB, plus conversion and packages) |
| Internet | Hugging Face Hub access for the model and datasets |

The CUDA toolkit does not need to be installed separately: `jax[cuda13]` installs the CUDA 13 libraries via pip. Only the NVIDIA driver is needed.

Python packages (pinned in [requirements.txt](requirements.txt)):

| Package | Version |
|---|---|
| jax[cuda13] | 0.9.2 |
| keras | 3.16.0 |
| keras-hub | 0.34.0 |
| safetensors | 0.8.0 (needed by KerasHub to load `hf://` checkpoints) |
| datasets | 4.8.5 |
| fastembed | 0.9.1 (CPU embeddings and re-ranking for the RAG component, via ONNX; no PyTorch) |

KerasHub also installs `tensorflow` and `tensorflow-text` (CPU only) for text preprocessing. This is expected; `common.py` hides the GPU from TensorFlow. (TensorFlow itself cannot use the GPU on Linux ARM64, which is why the Keras backend is JAX.)

## Installation

### 1. System packages (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip
```

Check the GPU driver, architecture and Python version:

```bash
nvidia-smi                                             # must list your GPU; driver >= 580
nvidia-smi --query-gpu=name,compute_cap --format=csv   # compute_cap should show 10.3
uname -m                                               # x86_64 or aarch64
python3 --version                                      # must be 3.11 or 3.12
```

### 2. Clone and create the virtual environment

```bash
git clone https://github.com/henrikstolpe/simpleFT.git   # or, in an existing clone: git pull
cd simpleFT
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install the Python packages

```bash
pip install -r requirements.txt
```

If you already have an environment from an earlier version of this project, `pip install -r requirements.txt` again is enough (the pins did not change). The download is several GB.

### 4. Verify the installation

```bash
python -c "import jax; print(jax.__version__, jax.devices())"
python -c "import os; os.environ['KERAS_BACKEND']='jax'; import keras, keras_hub; print(keras.__version__, keras.backend.backend(), keras_hub.__version__)"
```

The first command must print a CUDA device such as `[CudaDevice(id=0)]`, not `CpuDevice`. The second should print `3.16.0 jax 0.34.0`.

### 5. Hugging Face token and model access

Create a token (read access is enough) at https://huggingface.co/settings/tokens and accept the Gemma license at https://huggingface.co/google/gemma-2-27b-it (and https://huggingface.co/google/gemma-2-9b-it / `gemma-2-2b-it` if you use those). Then either:

```bash
export HF_TOKEN="hf_..."      # only for the current shell; never commit your token
```

or store it once outside the repo with `hf auth login`.

The model is downloaded from Hugging Face and converted by KerasHub on load. To use the official Keras checkpoints from Kaggle instead, set `KAGGLE_USERNAME` and `KAGGLE_KEY` (after accepting the license on Kaggle) and pass `--model gemma2_instruct_27b_en`.

## Run the pipeline

### 0. (Recommended) smoke test with a small model, a few minutes

```bash
python prepare_data.py --out_dir data/smoke
python generate_data.py --model hf://google/gemma-2-2b-it --out_dir data/smoke --limit 8 --replay_samples 32 --batch_size 8
python train.py --model hf://google/gemma-2-2b-it --data_dir data/smoke --output_dir outputs/smoke --max_samples 40 --epochs 1
```

If this runs through, the full pipeline will too (only memory and time differ).

### 1. Build the exact data (CPU only, seconds)

```bash
python prepare_data.py
```

Parses [data/euaiact.txt](data/euaiact.txt) into 180 recitals, 113 articles and 13 annexes and writes `data/processed/` (`chunks`, `docs`, `template`, `qa_units`). Inspect `data/processed/template.jsonl` to see what is generated.

### 2. Generate synthetic Q&A and replay data with the base model (GPU; allow an hour or more for the 27B model)

```bash
python generate_data.py
```

- Writes `synthetic_qa.jsonl`, `replay.jsonl` and `general_human_val.jsonl` to `data/processed/`.
- It can be interrupted and restarted; finished batches are kept (`qa_raw.jsonl`, `replay.jsonl`).
- **Please spot-check `data/processed/synthetic_qa.jsonl`.** The questions and answers are written by the model from the source text, so a few may be wrong. Incorrect pairs are the main risk for a fine-tune that is meant to be accurate. Filtering, or regenerating with `--styles factual` only, is easy.
- If you hit memory errors, lower `--batch_size`.

### 3. Train (GPU)

```bash
python train.py
```

Defaults: 3 epochs, LoRA rank 32 on all attention and MLP projections (roughly 600M trainable parameters, trained in float32), peak learning rate 1e-4, ~4096 tokens per micro-batch x 8 accumulation steps, replay 1:1.

Output:

```
step 10/300 | epoch 0.10 | loss 1.9312 | grad_norm 0.412 | lr 1.33e-04 | entropy 2.104 | acc 0.512 | 5,200 tok/s (real 3,900) | 6.1s/step | elapsed 1.0m
EVAL step 50 | act 1.402 (-0.611) acc 0.640 | general_self 0.742 (+0.010) acc 0.801 | general_human 1.955 (+0.020) acc 0.571
```

(The numbers are illustrative.) A log line is printed every `--log_steps` steps. `loss`, `grad_norm` (before clipping), `lr`, `entropy` (of the predicted next-token distribution, in nats), `acc` and `tok/s` are as in earlier versions of this project; `tok/s` counts all processed tokens including padding, `real` only the non-padding tokens. In `EVAL` lines the number in parentheses is the change relative to step 0 (before any training). All batch shapes are compiled before step 1 (this can take several minutes), so timings are clean. Metrics are also written to `outputs/euaiact-lora/metrics.jsonl`.

**Reading the evals:** `act` should fall clearly. `general_human` should stay within ~0.1 of its start value. If it rises more, use an earlier epoch's adapter, or retrain with a lower `--lr`, lower `--lora_rank`, or a higher `--replay_ratio` (e.g. 2.0).

Tuning knobs:

| Goal | Change |
|---|---|
| Learn more of the Act | `--epochs 4` or `5`, `--lr 2e-4`, `--lora_rank 64` |
| Less drift / forgetting | `--lr 5e-5`, `--lora_rank 16`, `--replay_ratio 2.0`, fewer epochs |
| Out of memory | `--micro_batch_tokens 2048` (and `--grad_accum 16`), or a smaller `--model` |
| Faster experiments | `--epochs 1`, `--max_samples 500` |

### 4. Try it

```bash
python inference.py --prompt "Which AI practices are prohibited under Article 5 of the EU AI Act?" --compare
python inference.py --adapter outputs/euaiact-lora/epoch-2 --interactive
```

`--compare` prints the answer of the base model and of the base model with the adapter, so you can see what was learned.

## RAG: answer from the retrieved text instead of from memory ([rag.py](rag.py))

Retrieval-augmented answering gives the most reliable, citable answers: the model reads the actual provisions when it answers. It works with the base model, and optionally with the trained adapter (`--adapter`). It reuses the chunks from `prepare_data.py` and the synthetic questions from `generate_data.py` (only their **questions** are used as search keys; the model-written answers are never shown to the model, so an error there cannot leak into an answer).

Pipeline:

1. **Query expansion** (`ask`): the LLM writes 3 rephrasings using the Act's terminology plus a short hypothetical answer; all are searched (`--no_expand` to skip).
2. **Hybrid search**: BM25 (keywords such as "Article 50", "serious incident") and dense embeddings (`BAAI/bge-base-en-v1.5`), each over the Act's passages and over the synthetic questions, which point to the chunk they came from. A user question is often closer to a similar question than to a legal paragraph.
3. **Named provisions**: "Article 5", "Recital 26" or "Annex III" in the question are looked up directly.
4. **Fusion and re-ranking**: reciprocal-rank fusion, then a cross-encoder (`BAAI/bge-reranker-base`) re-ranks the best 20 candidates.
5. **Context assembly**: the top 5 provisions plus neighbouring parts of long articles, with chapter/section headers, in document order (about 2800 words at most).
6. **Answer with checks**: the model must cite provisions and quote exactly; the script warns about cited provisions that were not retrieved and quotes that are not verbatim in the retrieved text.

Embeddings and re-ranking run on the CPU (ONNX via fastembed), so retrieval works without the GPU. The models (about 0.5-1.5 GB) are downloaded on first use to `.cache/fastembed`.

```bash
python rag.py build                                  # embed the passages and the synthetic questions (a few minutes)
python rag.py eval --ablate                          # measure retrieval quality, see below
python rag.py search "Which AI practices are banned?"  # retrieval only, shows the provisions found
python rag.py ask "A company wants to use emotion recognition on its employees. Is that allowed?"
python rag.py ask "..." --adapter outputs/euaiact-lora --interactive   # with the fine-tuned adapter, keep asking
```

Run `python rag.py build` again whenever `chunks.jsonl` or `synthetic_qa.jsonl` change.

**Measuring and tuning retrieval.** `python rag.py eval --ablate` takes held-out synthetic questions, removes each from the question index while it is tested, and reports how often a correct provision is in the top 1/3/5/10 (hit@k) for BM25 only, dense only, hybrid, hybrid with the question index, and the full pipeline with re-ranking. Use it to tune `--question_weight` (try 0, 0.5, 1.0), `--question_top`, `--candidates` and `--top_k`. The synthetic questions come from the same model that wrote the index, so real user questions will do somewhat worse than these numbers; write 20-30 of your own questions with the expected articles to check this.

## Limits (please read)

- LoRA fine-tuning improves recall of the Act's content, but a model can still misquote or hallucinate details, especially numbers, deadlines and article references. For exact legal citations, combine the model with retrieval over the source text, and never treat the output as legal advice.
- The synthetic Q&A is model-written. Review a sample before trusting the result.
- The Act text in [data/euaiact.txt](data/euaiact.txt) is the Official Journal version of 12 July 2024. Later guidance, delegated acts or amendments are not included.

## Blackwell (compute capability 10.3) notes

- JAX 0.9.2 with CUDA 13 supports Blackwell Ultra, but compiling the model with XLA takes several minutes for the 27B model.
- JAX reserves 92% of GPU memory by default (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.92` in `common.py`). Override it by exporting the variable before running.
- If out of memory, reduce `--micro_batch_tokens`.

## Troubleshooting: JAX does not find the GPU

If `jax.devices()` prints only `CpuDevice`:
- Check `pip list | grep -i jax`: it must list `jax-cuda13-plugin` and `jax-cuda13-pjrt` (version 0.9.2).
- Check `nvidia-smi` shows driver 580 or newer.
- Run `JAX_PLATFORMS=cuda python -c "import jax; print(jax.devices())"` to print the real error instead of silently falling back to CPU, and send it along.
