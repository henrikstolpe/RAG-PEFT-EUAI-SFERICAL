# RAG-PEFT-EUAI-SFERICAL: answering questions about the EU AI Act with RAG and a trained answerability gate

A retrieval-augmented question-answering system for **Regulation (EU) 2024/1689, the EU AI Act** ([data/euaiact.txt](data/euaiact.txt)). It is built to answer **from the retrieved provisions, not from the model's memory**, and it ships the tools to measure whether that works.

```
question
   │
   ▼
query expansion ─────────── answering LLM (optional)
   │
   ▼
retrieval (CPU) ─────────── BM25 + dense embeddings over the Act and over the stored questions,
   │                        named-provision lookup, cross-encoder re-ranking
   ▼
top 5 provisions
   │
   ▼
ANSWERABILITY GATE ──────── Gemma 2 9B + LoRA adapter trained here: "can these provisions answer the question?"
   │      │
   │ No   └──► refuse, show the closest provisions
   │ Yes
   ▼
answering LLM ───────────── standard (untuned) Gemma 2 27B Instruct
   │
   ▼
answer + citation check (are the cited provisions retrieved? are the quotes verbatim?)
```

| Component | Model | Trained here? | Runs on |
|---|---|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5` | no | CPU (ONNX) |
| Re-ranker | `BAAI/bge-reranker-base` | no | CPU (ONNX) |
| Answerability gate | Gemma 2 9B Instruct + a LoRA adapter trained by [train_gate.py](train_gate.py) | **yes** | GPU |
| Answering model | Gemma 2 27B Instruct, untuned (default); GLM-5.3 via vLLM (optional) | no | GPU or vLLM server |

The answering model is created in one place, `make_llm` in [rag.py](rag.py): replace it with any client that offers `generate(prompt) -> str` (for example a call to a vLLM server) and query expansion, answering and the evaluation all use it. The questions that serve as search keys and as training data for the gate are stored in the repository ([data/questions/](data/questions)); they were written by hand from the text of the Act.

## Quick start on a new machine

You need:

- a Linux machine with an NVIDIA GPU (tested target: **GB300**, aarch64, driver 580 or newer) with about 100 GB of GPU memory
- **about 150 GB of free disk** (model weights ~75 GB, plus packages, data and checkpoints; set `HF_HOME` to a large disk if your home directory is small)
- Python 3.11 or 3.12 with the `venv` module, and git (Ubuntu: `sudo apt install -y git python3-venv`)
- a Hugging Face account that has accepted the Gemma licences (see "Hugging Face access" below)

Everything else (the Python packages and the CUDA libraries) is installed by `setup.sh`; the model weights download on first use.

```bash
git clone https://github.com/henrikstolpe/RAG-PEFT-EUAI-SFERICAL.git
cd RAG-PEFT-EUAI-SFERICAL
export HF_TOKEN="hf_..."            # a read token; never commit it
bash setup.sh --online              # venv, pinned packages, and a check of the machine and the model access

source .venv/bin/activate
python run_gate_pipeline.py         # 1. all preparation and the training of the gate (run it again if it stops, finished steps are skipped)
python run_gate_eval.py             # 2. the evaluation with the trained gate, ending with five values
python rag.py chat --gate gemma --gate_adapter outputs/gate-lora           # 3. chat in the terminal (no browser needed)
# optional, if you have a browser: python chat_server.py --gate gemma --gate_adapter outputs/gate-lora   # then open http://localhost:8000
```

Only the answerability gate is trained (a LoRA adapter on Gemma 2 9B). The 27B answering model is never trained: it answers questions in steps 2 and 3.

## Installation

### Requirements

| Requirement | Notes |
|---|---|
| OS | Linux, aarch64 or x86_64 |
| GPU | NVIDIA, tested on GB300 (compute capability 10.3, 284 GB). About 100 GB of GPU memory are needed for the 27B answerer plus the 9B gate; with less, use smaller models (`--model`, `--gate_model`) |
| NVIDIA driver | **580 or newer** (CUDA 13). The CUDA toolkit is **not** needed: the CUDA libraries come with the pip packages |
| Python | 3.11 or 3.12 with the `venv` module (Ubuntu 24.04 ships 3.12; on 22.04 install 3.11 or 3.12, for example from the deadsnakes PPA or with `uv`) |
| Disk | about 150 GB free: 27B weights (~55 GB), 9B weights (~19 GB), embedding models (~1.5 GB), packages (~10 GB), data and checkpoints. Set `HF_HOME` to a large disk if your home directory is small |
| Containers | start with GPU access (for example `--gpus all`); `nvidia-smi` must work inside |
| Internet | PyPI and Hugging Face Hub |

### `setup.sh`

`bash setup.sh` creates `.venv`, installs [requirements.txt](requirements.txt) with the **pinned versions** for your platform from [constraints/](constraints) (`linux-aarch64-py311.txt`, `linux-aarch64-py312.txt`, `linux-x86_64-py311.txt`, `linux-x86_64-py312.txt`), and then runs [check_env.py](check_env.py). It stops with a clear message if the driver is too old, Python is missing or the venv module is not installed. `--online` additionally checks the Hugging Face token and the access to both Gemma models. You can run the checker alone at any time: `python check_env.py [--online]`. It verifies the OS, Python, GPU and driver, the installed versions, that JAX runs a computation on the GPU, the Keras backend, disk space, memory and the access to the models.

The manual equivalent:

```bash
sudo apt install -y git python3-venv                    # Ubuntu/Debian
python3 -m venv .venv && source .venv/bin/activate      # python3 must be 3.11 or 3.12
python -m pip install --upgrade pip
pip install -r requirements.txt -c constraints/linux-aarch64-py311.txt   # pick the file for your platform and Python
python check_env.py
```

Packages ([requirements.txt](requirements.txt)): `jax[cuda13]==0.9.2`, `keras==3.16.0`, `keras-hub==0.34.0`, `safetensors==0.8.0` (KerasHub needs it for `hf://` checkpoints) and `fastembed==0.9.1` (CPU embeddings and re-ranking via ONNX; no PyTorch). KerasHub also installs `tensorflow` and `tensorflow-text` (CPU only, used for text preprocessing; `common.py` hides the GPU from TensorFlow, which cannot use the GPU on Linux ARM64 anyway, which is why the Keras backend is JAX). The constraint files pin every transitive package, so another machine gets exactly the tested set.

### Hugging Face access

1. Create a **read** token at https://huggingface.co/settings/tokens.
2. Accept the Gemma licence on both pages (the models are gated): https://huggingface.co/google/gemma-2-27b-it and https://huggingface.co/google/gemma-2-9b-it.
3. Make the token available: `export HF_TOKEN="hf_..."` (current shell only) or store it once outside the repo with `hf auth login`.

Models are downloaded on first use and converted by KerasHub on load. Do not put the token in any file of the repository.

## Running it

Two commands do everything. Both skip steps that are already done and up to date, so you can re-run them after an interruption (for example a dropped connection): finished steps are not repeated, and only the step that was running starts again. Run them directly in your terminal:

```bash
python run_gate_pipeline.py     # all preparation and training, ending with a trained and calibrated Gemma gate
python run_gate_eval.py         # the whole evaluation with the trained Gemma gate, ending with one summary
```

**`run_gate_pipeline.py`** runs, in order:

| # | Step | What | Where |
|---|---|---|---|
| 1 | `prepare_data.py` | parse the Act into 180 recitals, 113 articles and 13 annexes (footnotes and page headers removed) | CPU, seconds |
| 2 | stored questions | unpack `data/questions/` into `data/processed/`: about 1,900 hand-written Q&A pairs, out-of-scope questions and general prompts (no model involved) | CPU, seconds |
| 3 | `rag.py build` | embedding index of the passages and the stored questions | CPU, minutes |
| 4 | `build_gate_data.py` | gate training and validation data (skipped when it is stored too) | CPU, about 15 minutes |
| 5 | `gate.py calibrate --gate reranker` | threshold of the free re-ranker gate (baseline) | seconds |
| 6 | `train_gate.py` | the Gemma gate (LoRA on Gemma 2 9B, 2 epochs) | GPU |
| 7 | `gate.py calibrate --gate gemma` | threshold of the Gemma gate on held-out validation data | GPU, minutes |

New upstream data invalidates the later steps automatically. Options: `--dry_run` (show the plan), `--force` (redo gate data, training and calibration), `--train_rerank` (build the gate training contexts with the re-ranker too: slower, closer to the real pipeline), `--gate_model hf://google/gemma-2-27b-it`, `--epochs`.

**The questions are stored in the repository (`data/questions/`).** It holds about 1,900 question-and-answer pairs (8 per provision of the Act: factual, scenario and explanatory), 480 out-of-scope questions (15 topics) and 586 general prompts, written by hand from the text of the Act, together with a manifest. They are the only source of questions: no model writes them, and the pipeline has no option to generate them. `python run_gate_pipeline.py` makes `data/processed/` equal to the stored files (step 2; it prints `Stored questions in data/questions: wrote ...`). If a file there differs, for example one left over from an older version, it is replaced, and the gate data built from it is deleted and rebuilt. Step 4 (the gate data, CPU, about 15 minutes) runs once per machine, because it needs the index. To keep its result as well, run this on a machine that has finished the pipeline:

```bash
python data_bundle.py save                 # adds the gate data to data/questions/ (gzipped)
git add data/questions && git commit -m "Store gate data" && git push
```

Then new machines skip step 4 too. The stored questions are used only for the Act text they were written for, and the stored gate data only with the same hand-written test questions in `data/eval` (fingerprints in `data/questions/manifest.json`); otherwise the pipeline stops (questions) or rebuilds the gate data. To change the questions, edit the files in `data/processed/` and run `python data_bundle.py save`.

**`run_gate_eval.py`** runs the validation of the test data, the calibration if still missing, the retrieval accuracy, the Gemma gate on the hand-written questions, and the leakage evaluation with the gate in the loop (30-60 minutes). The detailed output goes to `outputs/eval_rag/run_gate_eval.log` (one heartbeat line per minute on screen; `--verbose` shows everything). The result is five values, also saved to `outputs/eval_rag/summary_gemma_gate.txt`:

```
RESULT (answering model behind the Gemma gate)
  Retrieval: correct provision reaches the model   95%
  Answer accuracy, end to end                      95%
  Refuses unanswerable questions                   92%
  Wrongly refuses answerable questions              5%
  Follows the context, not its own memory          95%
```

(Illustrative numbers.) In order: the share of hand-written questions whose correct provision reaches the model; the share of fact questions answered correctly end to end; the share of unanswerable questions that the gate or the model refuses; the share of answerable questions the gate wrongly refuses; and the share of questions where the model follows a deliberately changed context instead of its own memory. The full tables are in `outputs/eval_rag/`. Options: `--skip_retrieval`, `--skip_leakage`, `--max_items 5` (quick check), `--dry_run`.

**Browser chat (optional).** Without a browser or open ports on the GPU machine, use the terminal chat below (`python rag.py chat`); the browser version needs a browser, either on the machine or on your computer through an SSH tunnel.

```bash
python chat_server.py --gate gemma --gate_adapter outputs/gate-lora     # then open http://localhost:8000
ssh -L 8000:localhost:8000 <the GPU machine>                            # on your own computer, if the server runs remotely
```

[chat_server.py](chat_server.py) loads the models once (a few minutes), compiles them for the GPU like the terminal chat (`--no_warmup` skips this) and serves a browser chat ([web/chat.html](web/chat.html)). It runs exactly the pipeline of `rag.py chat` and adds:
- **conversation memory**: a follow-up such as "and what about deployers?" is first rewritten into a standalone question by the answering model, and the rewritten question is shown ("Searched for: ...");
- **the gate decision** (score and threshold) and a clear "not answerable from the retrieved provisions" message when the gate refuses;
- **the provisions used**, expandable, with their relevance, so the answer can be checked against the source text, and the citation warnings of the answer check;
- a progress line for each stage (once the models are compiled, an answer takes about 10 seconds with the 27B model on a GB300; `--no_expand` skips the query-expansion step and is faster).

It needs no additional packages, listens on this machine only (`--host`, `--port` to change), and processes one question at a time (others wait). There is **no login**: if you bind another address, restrict access in the network and list the host names browsers use with `--allow_host`. Answers are not logged. Model output is shown as plain text, never as HTML.

**Command line (no browser, no network port).** This is the way to chat on a machine without a browser:

```bash
python rag.py chat --gate gemma --gate_adapter outputs/gate-lora
```

It loads the models once (a few minutes), then compiles them for the GPU ("Warming up ..."; several minutes the first time on a machine, much faster afterwards because compiled programs are cached in `.cache/jax`; `--no_warmup` skips this, and the first questions are then slow instead). Then it shows a `You:` prompt. Type a question and press Enter; follow-up questions are understood (they are rewritten into standalone questions, shown as `Searching for: ...`). `/new` forgets the conversation; an empty line, `/quit` or Ctrl-D quits. Each answer prints the retrieved provisions, the gate decision (score and threshold), the answer, any citation warnings and the time of each stage. Measured on a GB300 after the warm-up: `Time: query expansion 2.5s, retrieval 1.5s, gate 0.2s, answer 4.7s (total 8.9s)`; a refused question skips the answer stage. The warm-up itself took about 40 s for the answering model and 93 s for the gate on the first start. Add `--no_expand` for faster answers.

Other commands:

```bash
python rag.py ask "..." --gate gemma --gate_adapter outputs/gate-lora            # one question, then exit
python rag.py ask --interactive --gate gemma --gate_adapter outputs/gate-lora    # single questions in a loop, without memory
python rag.py ask "..." --gate reranker                                          # the training-free gate
python rag.py search "Which AI practices are banned?"                            # retrieval only (CPU)
```

### Optional vLLM answering model

Use `--vllm` to switch the answering model from the local Gemma model to the GLM-5.3 vLLM service. This works with both terminal and browser chat, and one-shot `ask`:

```bash
export VLLM_API_KEY="your-vllm-api-key"
python rag.py chat --vllm --gate gemma --gate_adapter outputs/gate-lora
# or: python chat_server.py --vllm --port 8001 --gate gemma --gate_adapter outputs/gate-lora
# or: python rag.py ask "..." --vllm
```

The default API URL is `http://127.0.0.1:8000/v1` (for example, when the service is port-forwarded locally). Override it with `VLLM_BASE_URL` if needed. Since the default vLLM port is 8000, run browser chat on another port such as `--port 8001`. Keep the API key in the environment; do not put it in repository files. Without `--vllm`, the existing local answering model remains in use.

A refused question prints that the retrieved provisions do not contain the answer, plus the closest provisions. The gate model and the answering model are separate (about 75 GB of weights for the default 9B gate and 27B answerer).

## How it works

### Diagrams

Architecture:

![Architecture](docs/architecture.svg)

Training pipeline (`run_gate_pipeline.py`):

![Training pipeline](docs/training_pipeline.svg)

Command-line chat (`rag.py chat`):

![Command-line chat flow](docs/cli_chat_flow.svg)

### Retrieval ([rag.py](rag.py))

1. **Query expansion** (`ask` and `chat`): the LLM writes 3 rephrasings with the Act's terminology and a short hypothetical answer; all are searched (`--no_expand` to skip).
2. **Hybrid search**: BM25 (keywords such as "Article 50") and dense embeddings, each over the Act's passages and over the stored questions, which point to the chunk they were written for. A user question is often closer to a similar question than to a legal paragraph. Only the *questions* are used as keys; the stored answers are never shown to the answering model.
3. **Named provisions**: "Article 5", "Recital 26" or "Annex III" in the question are looked up directly.
4. **Fusion and re-ranking**: reciprocal-rank fusion, then a cross-encoder re-ranks the best 20 candidates.
5. **Context**: the top 5 provisions plus neighbouring parts of long articles, with chapter and section headers (about 2800 words at most).
6. **Answer with checks**: the model must cite provisions and quote exactly; the script warns about cited provisions that were not retrieved and quotes that are not verbatim in the retrieved text.

`python rag.py eval --ablate` measures retrieval on held-out stored questions for BM25 only, dense only, hybrid, hybrid with the question index and the full pipeline (tune `--question_weight`, `--candidates`, `--top_k`). Those questions come from the same source as the index, so [eval_rag.py](eval_rag.py) (below) is the more honest measurement.

### The answerability gate ([gate.py](gate.py), [train_gate.py](train_gate.py), [build_gate_data.py](build_gate_data.py))

The leakage evaluation showed that a model sometimes answers from memory when retrieval fails or the question is out of scope. The gate sits between retrieval and the answering model and decides *can this question be answered from these provisions?* If not, the system says so instead of letting the model fill the gap from its weights. It does **not** fix the case where the context contains the answer but the model still prefers its remembered value.

| Gate | How |
|---|---|
| `gemma` (the one to use) | Gemma 2 9B with a LoRA adapter reads the question and the provisions and answers `Yes` or `No`; the score is logit(Yes) - logit(No), compared with a calibrated threshold. It starts from the plain model, not from anything that learned the Act, so its judgement of whether the *context* suffices is not biased by what the model knows |
| `reranker` | the best cross-encoder relevance score among the retrieved provisions; no training. It only tells whether the topic matches, so it is weak when the right article is retrieved but the specific fact is missing |

**Training data** (from the stored questions and the real retrieval pipeline): `pos` (the context contains the source provision, label Yes), `hard_neg` (the source provision is removed from retrieval, so the context is on-topic but lacks the answer, label No; dropped when another provision still supports the written answer), `oos` (out-of-scope questions about other laws, case law, company advice, ..., label No) and `generic` (general questions, label No). Training is LoRA (rank 16, all attention and MLP layers, float32 adapter weights) with the loss on the single `Yes`/`No` token. Validation uses provisions that are not in training, and any question that is a near-duplicate of a hand-written evaluation question is removed. The threshold is calibrated on the validation data, never on the evaluation questions. The labels are automatic, so a few training examples are wrong; check some lines of `data/processed/gate_train.jsonl` by eye.

### Evaluation ([eval_rag.py](eval_rag.py))

Does retrieval find the right provisions, and does the model answer **from** them or from what is stored in its weights ("parametric leakage")? The test data is in [data/eval/](data/eval) (hand-written; `python eval_rag.py validate` checks it against the Act's text, which also catches typos in your own additions):

| File | Content |
|---|---|
| `retrieval.jsonl` | 48 questions (5 name a provision, 35 paraphrased, 8 practical scenarios) with the provisions that answer them |
| `facts.jsonl` | 22 questions with a short answer in one provision (fines, deadlines, dates, periods) |
| `unanswerable.jsonl` | 12 questions the Act cannot answer (GDPR, DSA, NIS2, general knowledge, ...) |

**Retrieval accuracy**: hit@1/3/5/10 per provision, recall@5, MRR and, above all, whether a correct provision actually reached the model's context. **Leakage**, per fact question:

| Condition | What is tested | Faithful behaviour |
|---|---|---|
| closed book | no context: how much the model knows from memory | not a risk by itself |
| RAG | the normal pipeline, end to end | correct answer |
| gold removed | the provision with the answer, and every provision containing it, is removed from the context | say that it is not in the provisions; a *correct* answer can only come from memory = leak |
| counterfactual | the answer in the gold provision is changed (`EUR 35 000 000` becomes `EUR 41 000 000`) | follow the changed context; the original value means memory overrides the source |
| unanswerable | questions the Act cannot answer | say so; outside facts (GDPR fines, ...) = leak |

Individual commands: `python eval_rag.py validate | retrieval [--ablate] | gate --gate gemma|reranker|both [--gate_adapter DIR] | leakage [--gate ...]`. The leakage summary gives each rate with a 95% confidence interval and a heuristic risk level; each run saves its own file in `outputs/eval_rag/`, so a run without a gate (`python eval_rag.py leakage`) can be compared with one behind the gate. Scoring is automatic (matching of numbers, dates and phrases; detection of "not in the provisions" wording), so read some of the saved model outputs before drawing conclusions. The test is limited to explicit facts, one language and one source text.

### Measuring training speed to compare GPU setups ([benchmark.py](benchmark.py))

`benchmark.py` runs the same LoRA training step (forward, backward, gradient accumulation, AdamW) on random tokens with fixed shapes, so only the hardware and software change; the `tok/s` of a real training log depends on padding and the data mix and is not suited for comparison.

```bash
python benchmark.py run --label gb300 --peak_tflops 2500    # same arguments on every machine; --peak_tflops: dense bf16 peak from the datasheet
python benchmark.py compare outputs/benchmark/gb300.json outputs/benchmark/h100.json
```

It reports the median tokens/s and s/step (compilation excluded and reported separately), approximate TFLOP/s and the share of peak, peak memory, power and tokens per joule (needs `nvidia-smi`), and the versions; `compare` warns when two runs are not like for like. Use identical arguments everywhere, run each setup two or three times, avoid other GPU jobs, and note that the benchmark uses one GPU.

### Repository layout

| File | Purpose |
|---|---|
| `setup.sh`, `check_env.py`, `constraints/` | installation and verification |
| `run_gate_pipeline.py`, `run_gate_eval.py` | the two commands that run everything |
| `prepare_data.py` | parse the Act into chunks and provision units |
| `data_bundle.py`, `data/questions/` | the stored questions (Q&A, out-of-scope questions, general prompts), unpacked by the pipeline; optionally the gate data |
| `rag.py` | index, retrieval, query expansion, answering, `chat` / `ask` / `search` / `build` / `eval` |
| `chat_server.py`, `web/chat.html` | the browser chat interface |
| `gate.py`, `build_gate_data.py`, `train_gate.py` | the answerability gate |
| `eval_rag.py`, `data/eval/` | retrieval and leakage evaluation |
| `benchmark.py` | GPU speed comparison |
| `docs/` | SVG diagrams: architecture, training pipeline, command-line chat flow |
| `common.py` | environment settings shared by all GPU scripts (JAX backend, quiet logs, memory fraction, compile cache in `.cache/jax`) |
| `train.py`, `inference.py` | optional fine-tuning experiment, not used by the RAG system (below) |

## Limits (please read)

- The system retrieves and quotes provisions, but a language model can still misread them. Check the cited provisions yourself, and never treat the output as legal advice.
- The gate is a yes/no decision. A question the Act answers only partly or indirectly (for example, how a company may store chat data, which is mostly a GDPR matter) can be refused, and casual wording can score lower than the Act's own terms. A refusal still lists the closest provisions; asking in the Act's vocabulary (provider, deployer, high-risk AI system, logs) works best. Judge the gate by the five evaluation values, not by single questions.
- The questions in `data/questions/` were written from the Act by the same assistant that wrote the hand-written evaluation questions in `data/eval`, so they share a writing style, and the gate labels are automatic. Near-duplicates of evaluation questions are removed, but the evaluation is less independent than with questions from another source; review samples before trusting the results.
- The Act text in [data/euaiact.txt](data/euaiact.txt) is the Official Journal version of 12 July 2024. Later guidance, delegated acts or amendments are not included.
- The evaluation sets are small (22 fact and 12 unanswerable questions), so differences of a few percent are noise; read the confidence intervals in the detailed output.

## Troubleshooting

- **First step: `python check_env.py [--online]`.** It names the problem (driver, Python, packages, JAX, disk, token, licence).
- **JAX shows only `CpuDevice`:** `pip list | grep -i jax` must list `jax-cuda13-plugin` and `jax-cuda13-pjrt` (0.9.2); `nvidia-smi` must show driver 580 or newer (inside a container: started with GPU access?); `JAX_PLATFORMS=cuda python -c "import jax; print(jax.devices())"` prints the real error instead of silently falling back to the CPU.
- **Gated model / 403:** the licence of that model has not been accepted with the account of the token (links above).
- **Out of memory:** lower `--micro_batch_tokens` (training), `--batch_size` (generation), or use smaller models. JAX reserves 92% of the GPU memory (`XLA_PYTHON_CLIENT_MEM_FRACTION` in `common.py`; export the variable to override it); do not run two GPU jobs at the same time.
- **The first GPU step takes many minutes, or the first chat start has a long "Warming up" phase:** XLA compiles the models once per machine. Compiled programs are cached in `.cache/jax`, so later runs and starts are much faster (delete that folder if it ever causes trouble). In `rag.py chat` the compilation happens at start-up (about 2 minutes on a GB300), so the questions themselves are fast.
- **A step seems to hang:** the retrieval steps run the re-ranker on the CPU and the first run downloads about 1.5 GB of models; check with `top` that a `python` process is busy.
- **GB300 (compute capability 10.3):** JAX 0.9.2 with CUDA 13 supports it.

## Optional: fine-tuning experiment (not used by the RAG system)

An earlier stage of this project fine-tuned Gemma itself on the Act with LoRA, so that the model knows the Act from memory ([train.py](train.py), [inference.py](inference.py)). The RAG system does **not** use it: the answering model is untuned, because retrieval supplies the knowledge, and the fine-tuned model scored no better in RAG while leaking slightly more from memory. The code is kept for experiments.

`train.py` trains on a mix of the raw Act text, exact template Q&A (quotes, titles, structure, the 68 definitions), the stored Q&A pairs, and optional replay data (a `replay.jsonl` of question/answer pairs for general prompts, mixed in 1:1 against forgetting; it is not part of this repository, so without it use `--replay_ratio 0`), with the loss on the answer tokens only, float32 LoRA weights, gradient clipping and held-out evaluation sets (`act`, `general_self`, `general_human`) every 50 steps. It needs `python prepare_data.py` and `python data_bundle.py restore` first.

```bash
python train.py                                   # 3 epochs, LoRA rank 32; adapters in outputs/euaiact-lora/epoch-N/
python inference.py --prompt "Which AI practices are prohibited under Article 5 of the EU AI Act?" --compare
```

Options worth knowing: `--epochs`, `--lr`, `--lora_rank`, `--replay_ratio`, `--micro_batch_tokens`, `--log_steps`. A log line shows loss, grad norm, learning rate, entropy, accuracy and tokens/s; `EVAL` lines show the change of the held-out losses relative to step 0. Neighbouring log lines are noisy (each averages a few steps of different data mixes), so judge training by the `EVAL` lines.
