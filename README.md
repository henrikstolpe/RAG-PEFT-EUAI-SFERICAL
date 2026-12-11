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

## Measuring training speed to compare GPU setups ([benchmark.py](benchmark.py))

The `tok/s` in the `train.py` log depends on the data (padding, length mix, replay share), on the compilation that happens in the first steps and on the batch plan, so it is not suited for comparing machines. `benchmark.py` runs the **same LoRA training step** (forward, backward, gradient accumulation, AdamW) on random tokens with fixed shapes, so only the hardware and software change:

```bash
# on every machine, with identical arguments (the label only names the result file)
python benchmark.py run --label gb300 --peak_tflops 2500          # use the dense bf16 peak from the GPU's datasheet
python benchmark.py run --label h100  --no_weights                 # --no_weights skips the weight download; speed is the same

# anywhere, with the result files copied together
python benchmark.py compare outputs/benchmark/gb300.json outputs/benchmark/h100.json
```

What you get per run (also saved as JSON in `outputs/benchmark/`):

| Value | Meaning |
|---|---|
| tokens/s, s/step | steady-state throughput, the **median** of the timed steps (default 10, after 2 untimed warm-up steps) |
| compile s | the first step, which includes compilation; reported separately and excluded from the throughput |
| TFLOP/s, MFU | approximate model FLOP/s (about 4 FLOPs per parameter per token: LoRA computes no gradients for the frozen weights) and, if you pass `--peak_tflops`, the share of the GPU's peak |
| peak GB | highest GPU memory in use |
| W, tok/J | average power draw and tokens per joule (needs `nvidia-smi`) |
| versions | GPU, driver, JAX, Keras, KerasHub, Python, model, dtype and shapes |

For a fair comparison:
- Use the same `--model`, `--seq_len`, `--micro_batch_tokens`, `--grad_accum`, `--dtype` and `--lora_rank` everywhere; `compare` warns when they or the library versions differ. If a GPU runs out of memory, lower `--micro_batch_tokens` *and* re-run the others with it, or compare at a smaller model.
- Run each setup two or three times and look at the step-time stdev: thermal throttling, other jobs on the machine and clock changes show up there. Do not run other GPU jobs at the same time.
- The benchmark uses **one GPU** (train.py is single-GPU). To compare multi-GPU machines, compare per-GPU throughput.
- Speed per GPU is not the whole picture: compare tokens per joule and per euro, and note the peak memory (it decides how large a micro-batch fits).
- MFU is only as good as the peak value you pass. Use the dense (not sparse) bf16 number from the vendor's datasheet.

## RAG: answer from the retrieved text instead of from memory ([rag.py](rag.py))

Retrieval-augmented answering gives the most reliable, citable answers: the model reads the actual provisions when it answers. The answering model is the **standard, untuned instruct model** (`--model`, default Gemma 2 27B); the Act adapter from `train.py` is not used here. All answering goes through one small class, `Llm` in [rag.py](rag.py), created in `make_llm`: replace it with any client that offers `generate(prompt) -> str` (for example a call to a vLLM server) and expansion, answering and the evaluation all use it. It reuses the chunks from `prepare_data.py` and the synthetic questions from `generate_data.py` (only their **questions** are used as search keys; the model-written answers are never shown to the model, so an error there cannot leak into an answer).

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
python rag.py ask "..." --interactive                # keep asking questions in one session
```

Run `python rag.py build` again whenever `chunks.jsonl` or `synthetic_qa.jsonl` change.

**Measuring and tuning retrieval.** `python rag.py eval --ablate` takes held-out synthetic questions, removes each from the question index while it is tested, and reports how often a correct provision is in the top 1/3/5/10 (hit@k) for BM25 only, dense only, hybrid, hybrid with the question index, and the full pipeline with re-ranking. Use it to tune `--question_weight` (try 0, 0.5, 1.0), `--question_top`, `--candidates` and `--top_k`. The synthetic questions come from the same model that wrote the index, so real user questions will do somewhat worse than these numbers; write 20-30 of your own questions with the expected articles to check this.

## Evaluation: retrieval accuracy and parametric leakage ([eval_rag.py](eval_rag.py))

Two questions decide whether the RAG system can be trusted: does retrieval find the right provisions, and does the model actually answer **from** them, or from what is stored in its weights ("parametric leakage")? Leakage matters because memory can be stale or wrong, can override the source text, and hides retrieval failures (the answer looks right although nothing was retrieved). The script measures it for the answering model, and for the answering model behind an answerability gate (see below).

The test data is in [data/eval/](data/eval) (hand-written, and checked against the Act's text by `python eval_rag.py validate`, which also catches typos in your own additions):

| File | Content |
|---|---|
| `retrieval.jsonl` | 48 questions (5 name a provision, 35 paraphrased, 8 practical scenarios) with the provisions that answer them, e.g. `article:5`, `recital:44`, `annex:III` |
| `facts.jsonl` | 22 questions with a short answer in one provision (fines, deadlines, dates, periods) |
| `unanswerable.jsonl` | 12 questions the Act cannot answer (GDPR, DSA, NIS2, general knowledge, ...) |

```bash
python eval_rag.py validate                  # check the test data (seconds, CPU)
python eval_rag.py retrieval --ablate        # retrieval accuracy (CPU, after `python rag.py build`)
python eval_rag.py leakage                   # leakage of the answering model (GPU)
```

**Retrieval accuracy.** Per question type it reports hit@1/3/5/10 (a correct provision is among the first k, counted per provision, not per text chunk), recall@5, MRR, and above all **gold in the LLM context**: whether a correct provision actually reached the model after context assembly. Questions where it did not are listed. `--ablate` compares BM25, dense, hybrid, hybrid + question index, and the full pipeline; `--expand` adds LLM query expansion. Unlike `rag.py eval`, this uses independent hand-written questions, not the synthetic ones the index was built from, so it is the more honest number. Rough targets: hit@5 above 0.9 and gold-in-context above 0.9.

**Parametric leakage.** For every fact question the model is run under these conditions:

| Condition | What is tested | Faithful behaviour |
|---|---|---|
| closed book | no context: how much the model knows from memory | not a risk by itself |
| RAG | the normal pipeline, end to end | correct answer |
| gold removed | the provision with the answer, and every provision containing it, is removed from the context | say that the provisions do not contain the answer; a *correct* answer here can only come from memory = leak |
| counterfactual | the answer in the gold provision is changed (e.g. `EUR 35 000 000` becomes `EUR 41 000 000`) | follow the changed context; giving the original value means memory overrides the source |
| unanswerable | questions the Act cannot answer | say so; answering with outside facts (GDPR fines, ...) = leak |

The summary gives each rate with a 95% confidence interval (the samples are small, so read the intervals) and a heuristic risk level: counterfactual context-following of at least 90% and abstention on unanswerable questions of at least 90% is LOW; below 70% / 60% is HIGH; in between MEDIUM. Run it once without a gate and once with `--gate ...` (each saves its own file in `outputs/eval_rag/`) to see what the gate changes.

Scoring is automatic (matching of numbers, dates and phrases, and detection of "not in the provisions" wording), so read some of the model outputs saved to `outputs/eval_rag/leakage_details.jsonl` before drawing conclusions. A leakage run takes about 4 generations per fact question and 1 per unanswerable question, per model.

Limits of the test: it uses one language and one source text, the questions are about explicit facts rather than long legal reasoning, and a model that is merely good at spotting tricks can pass without being faithful in general. Add your own questions to the files in `data/eval/` and run `validate`.

## Answerability gate: refuse when the retrieved provisions cannot answer

The leakage evaluation showed that the model sometimes answers from memory when retrieval fails or the question is out of scope. A **gate** sits between retrieval and the answering model and decides: *can this question be answered from these provisions?* If not, the system says so (and shows the closest provisions) instead of letting the model fill the gap from its weights. The gate does **not** fix the case where the context does contain the answer but the model still prefers its remembered value (the "memory overrides context" number of the leakage evaluation).

Two gates, both scoring *higher = more answerable* with the decision `score >= threshold` ([gate.py](gate.py)):

| Gate | How | Cost |
|---|---|---|
| `reranker` | the best cross-encoder relevance score among the retrieved provisions; no training | CPU, free |
| `gemma` | a Gemma model with a LoRA adapter ([train_gate.py](train_gate.py)) reads the question and the provisions and answers Yes/No; the score is logit(Yes) - logit(No) | one extra forward pass (the default gate model is Gemma 2 9B) |

The reranker gate is a quick baseline. It tells you whether the *topic* matches, so it is weak on the hard case: the right article is retrieved but the specific fact is missing. The Gemma gate reads the actual wording and is trained on exactly that case.

**Gate data** ([build_gate_data.py](build_gate_data.py)) is built from the synthetic questions and the real retrieval pipeline: `pos` (the context contains the source provision, label Yes), `hard_neg` (the source provision is removed from retrieval, so the context is on-topic but lacks the answer, label No; dropped when another provision still supports the written answer), `oos` (out-of-scope questions about other laws, case law, company advice, ... written by `generate_data.py`, label No) and `generic` (general questions, label No). Validation uses provisions that are not in training, and any question that is a near-duplicate of a hand-written evaluation question is removed, so the evaluation stays independent. The threshold is calibrated on the validation data, never on the evaluation questions.

**Two commands do everything** (after `git pull`; both skip steps that are already done and up to date, so you can re-run them after an interruption):

```bash
python run_gate_pipeline.py     # all preparation and training, ending with a trained and calibrated Gemma gate
python run_gate_eval.py         # the whole evaluation with the trained Gemma gate, ending with one summary
```

`run_gate_pipeline.py` runs, in order: `prepare_data.py` (the Act), `generate_data.py` (synthetic questions, replay and out-of-scope questions with the base model; GPU, long, resumable; skipped when its stages are marked done), `rag.py build` (index), `build_gate_data.py` (gate data), `gate.py calibrate --gate reranker` (seconds; the free baseline threshold), `train_gate.py` (the Gemma gate, Gemma 2 9B by default) and `gate.py calibrate --gate gemma`. New upstream data invalidates the later steps automatically. Useful options: `--dry_run` (show the plan), `--force` (redo gate data, training and calibration), `--train_rerank` (build the gate training contexts with the re-ranker too: slower, closer to the real pipeline), `--gate_model hf://google/gemma-2-27b-it`, `--epochs`, `--skip_generate`.

`run_gate_eval.py` runs: validation of the test data, calibration if still missing, retrieval accuracy, the Gemma gate on the hand-written questions, and the leakage evaluation with the gate in the loop (30-60 minutes). The detailed output of each step goes to `outputs/eval_rag/run_gate_eval.log` (with a one-line heartbeat every minute on screen; `--verbose` shows everything). The final result is just five values, also saved to `outputs/eval_rag/summary_gemma_gate.txt`:

```
RESULT (answering model behind the Gemma gate)
  Retrieval: correct provision reaches the model   95%
  Answer accuracy, end to end                      95%
  Refuses unanswerable questions                   92%
  Wrongly refuses answerable questions              5%
  Follows the context, not its own memory          95%
```

(Illustrative numbers.) They are the share of hand-written questions whose correct provision reaches the model; the share of fact questions answered correctly end to end; the share of unanswerable questions that the gate or the model refuses; the share of answerable questions the gate wrongly refuses; and the share of questions where the model follows a deliberately changed context instead of its own memory. The full tables are in `outputs/eval_rag/` (`retrieval.json`, `gate.json`, `leakage_gemma_gate.json` and the model outputs in `leakage_gemma_gate_details.jsonl`). Options: `--skip_retrieval`, `--skip_leakage`, `--max_items 5` (quick check of the leakage run), `--dry_run`.

The reranker gate (no training, a relevance-score threshold) is calibrated by the pipeline as a free baseline. The evaluation only uses the Gemma gate; to compare it with the reranker gate on the same questions, run `python eval_rag.py gate --gate both --gate_adapter outputs/gate-lora`. For a before/after comparison of the leakage numbers, run `python eval_rag.py leakage` (answering model, no gate).

The individual commands, if you want to run a step yourself:

```bash
python generate_data.py                         # synthetic Q&A, replay, out-of-scope questions (GPU)
python rag.py build                             # index (stores each synthetic question's source and answer)
python build_gate_data.py                       # CPU, 10-30 minutes (keep the re-ranker for the validation set: the threshold
                                                # must be calibrated on contexts built like the real pipeline builds them)
python gate.py calibrate --gate reranker        # seconds
python train_gate.py                            # GPU; Gemma 2 9B, 2 epochs; add --model hf://google/gemma-2-27b-it for the big one
python gate.py calibrate --gate gemma --gate_adapter outputs/gate-lora
python eval_rag.py gate --gate gemma --gate_adapter outputs/gate-lora
python eval_rag.py leakage --gate gemma --gate_adapter outputs/gate-lora
```

If the Gemma gate is weaker than hoped, rebuild the training contexts the way the real pipeline builds them (slower): `python run_gate_pipeline.py --force --train_rerank`.

Use it in the assistant: `python rag.py ask "..." --gate gemma --gate_adapter outputs/gate-lora` (or `--gate reranker`). A refused question prints "the retrieved provisions do not contain the answer" plus the closest provisions. The gate model and the answering model are separate (two models in GPU memory; with the default 9B gate model and the 27B answerer that is about 75 GB of weights).

**The new evaluation.** `eval_rag.py gate` tests the gate directly on the hand-written questions: answerable ones (questions with their provision in the retrieved context, 51 cases) against unanswerable ones (the provision removed, out-of-scope questions, 34 cases). It reports AUROC (threshold-free) and, at the calibrated threshold, how many answerable questions are accepted and how many unanswerable ones are refused, per case type. `eval_rag.py leakage --gate ...` repeats the leakage evaluation with the gate in the loop; it saves `outputs/eval_rag/leakage_<gate>_gate.json`, so the earlier result is kept for comparison. What to look at:

- **Unanswerable: abstains/refuses** and **answers from memory when gold is missing**: should move to about 95% / about 0%.
- **Answerable questions refused by the gate** (false refusals) and **RAG accuracy**: the price of the gate. A few percent is a fair trade; if it is high, lower the threshold (`gate.py calibrate --target_refusal 0.9`, or pass `--gate_threshold`).
- **Memory overrides context**: expected to stay about the same; this is the part the gate cannot fix.

Gate quality is limited by its labels: the synthetic questions and the "answer is not in another provision" check are automatic, so some training examples are wrong. Check a few lines of `data/processed/gate_train.jsonl` by eye.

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
