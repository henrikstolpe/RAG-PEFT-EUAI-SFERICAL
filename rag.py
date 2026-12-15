"""Retrieval-augmented answering about the EU AI Act.

Retrieval pipeline (see README):
  1. Query expansion: the LLM rewrites the question and writes a hypothetical answer (optional, `ask` only).
  2. Hybrid search over four signals: BM25 and dense embeddings, each over (a) the Act's passages and
     (b) the stored questions (data/questions), which point to the chunk they were written from.
  3. Direct lookup of provisions named in the question ("Article 50", "Recital 26", "Annex III").
  4. Reciprocal-rank fusion, cross-encoder re-ranking of the best candidates, and context assembly
     (sibling parts of long articles are added, chapter/section headers are kept).
  5. Answer generation that must cite provisions, followed by a check of the citations and quotes.

Commands:
  python rag.py build              build the embedding index (CPU)
  python rag.py search "question"  show the retrieved provisions only (CPU, no LLM)
  python rag.py ask "question"     retrieve and answer with Gemma (GPU)
  python rag.py chat               terminal chat with conversation memory (GPU)
  python rag.py eval               measure retrieval quality on the stored questions (CPU)
"""
import argparse
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from gate import add_gate_args, make_gate
from prepare_data import split_paragraphs

STOP = set("a an and are as at be by for from has have in is it its of on or that the their this to was were which "
           "with shall may must not under such any all other these those than also into over can".split())
try:
    from py_rust_stemmers import SnowballStemmer

    _stemmer = SnowballStemmer("english")

    def stem(word):
        return _stemmer.stem_word(word)
except Exception:  # the stemmer ships with fastembed; fall back to no stemming
    def stem(word):
        return word


def tokenize(text):
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs, k1=1.4, b=0.75):
        self.k1, self.b, self.n = k1, b, len(docs)
        self.len = np.array([len(d) for d in docs], dtype=np.float64)
        self.avg = float(self.len.mean()) if self.n else 1.0
        self.post = defaultdict(list)
        for i, d in enumerate(docs):
            for t, f in Counter(d).items():
                self.post[t].append((i, f))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}

    def scores(self, query_tokens):
        s = np.zeros(self.n)
        for t in set(query_tokens):
            for i, f in self.post.get(t, ()):
                s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class Embedder:
    """Dense embeddings on CPU via fastembed (ONNX, no PyTorch needed)."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, name, cache_dir):
        from fastembed import TextEmbedding

        self.name = name
        self.model = TextEmbedding(name, cache_dir=str(cache_dir))

    def encode(self, texts, query=False):
        if query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        arr = np.array(list(self.model.embed(texts, batch_size=32)), dtype=np.float32)
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)


class Reranker:
    """Cross-encoder re-ranking on CPU via fastembed."""

    def __init__(self, name, cache_dir):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=name, cache_dir=str(cache_dir))

    def score(self, query, docs):
        return list(self.model.rerank(query, docs))


def read_jsonl(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chunk_words(c):
    return len(c["text"].split())


def unit_chunk_indices(unit_id, chunk_ids, chunks):
    """Map a Q&A unit id (an article/annex chunk id, or a recital range) to chunk indices."""
    if unit_id in chunk_ids:
        return [chunk_ids[unit_id]]
    m = re.match(r"^rec-(\d+)-(\d+)$", unit_id)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return [i for i, c in enumerate(chunks) if c["kind"] == "recital" and a <= c["number"] <= b]
    return []


def passage_text(c, body):
    ctx = f" ({c['context']})" if c.get("context") else ""
    part = f" part {c['part']}/{c['parts']}" if c["parts"] > 1 else ""
    return f"{c['label']}{part}{ctx}\n{body}"


class RagIndex:
    def __init__(self, chunks, passages, questions, p_emb=None, q_emb=None, embedder=None, reranker=None):
        self.chunks, self.passages, self.questions = chunks, passages, questions
        self.p_emb, self.q_emb, self.embedder, self.reranker = p_emb, q_emb, embedder, reranker
        self.n_chunks = len(chunks)
        self.ref_index = {}
        for i, c in enumerate(chunks):
            self.ref_index.setdefault((c["kind"], str(c["number"])), []).append(i)
        self.bm25_chunks = BM25([tokenize(c["label"] + " " + c.get("context", "") + " " + c["text"]) for c in chunks])
        self.bm25_questions = BM25([tokenize(q["question"]) for q in questions]) if questions else None
        self.p2c = np.array([p["chunk"] for p in passages], dtype=np.int64)
        self.qc_q = np.array([i for i, q in enumerate(questions) for _ in q["chunks"]], dtype=np.int64)
        self.qc_c = np.array([c for q in questions for c in q["chunks"]], dtype=np.int64)

    # ---------- build / save / load ----------
    @classmethod
    def build(cls, data_dir, embedder):
        data_dir = Path(data_dir)
        chunks = read_jsonl(data_dir / "chunks.jsonl")
        if not chunks:
            raise SystemExit(f"{data_dir}/chunks.jsonl not found. Run `python prepare_data.py` first.")
        chunk_ids = {c["id"]: i for i, c in enumerate(chunks)}
        passages = []
        for i, c in enumerate(chunks):
            for body in split_paragraphs(c["text"].split("\n"), max_words=200):
                passages.append({"chunk": i, "text": passage_text(c, body)})
        questions = []
        for r in read_jsonl(data_dir / "synthetic_qa.jsonl"):
            idxs = unit_chunk_indices(r["unit"], chunk_ids, chunks)
            if idxs:
                questions.append({"question": r["question"], "chunks": idxs, "source": r["source"],
                                  "unit": r["unit"], "answer": r["answer"]})
        print(f"{len(chunks)} chunks, {len(passages)} passages, {len(questions)} stored questions")
        if not questions:
            print("NOTE: no synthetic_qa.jsonl found; the index uses the Act's text only (run `python data_bundle.py restore`).")
        t0 = time.time()
        p_emb = embedder.encode([p["text"] for p in passages])
        q_emb = embedder.encode([q["question"] for q in questions]) if questions else np.zeros((0, p_emb.shape[1]), np.float32)
        print(f"Embedded in {time.time() - t0:.0f}s")
        return cls(chunks, passages, questions, p_emb, q_emb, embedder)

    def save(self, index_dir, embed_model):
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(index_dir / "embeddings.npz", p_emb=self.p_emb, q_emb=self.q_emb)
        meta = {"embed_model": embed_model, "chunk_ids": [c["id"] for c in self.chunks],
                "passages": self.passages, "questions": self.questions}
        (index_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, index_dir, data_dir, embedder=None, reranker=None):
        meta_path = Path(index_dir) / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"{index_dir} not found. Run `python rag.py build` first.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = read_jsonl(Path(data_dir) / "chunks.jsonl")
        if [c["id"] for c in chunks] != meta["chunk_ids"]:
            raise SystemExit("The index does not match data/processed/chunks.jsonl. Run `python rag.py build` again.")
        emb = np.load(Path(index_dir) / "embeddings.npz")
        index = cls(chunks, meta["passages"], meta["questions"], emb["p_emb"], emb["q_emb"], embedder, reranker)
        return index, meta["embed_model"]

    # ---------- retrieval ----------
    def _rank(self, scores, top=30, positive=False):
        order = np.argsort(-scores)[:top]
        return [int(i) for i in order if np.isfinite(scores[i]) and (scores[i] > 0 or not positive)]

    def _chunk_max(self, item_scores, item_to_chunk, items=None):
        out = np.full(self.n_chunks, -np.inf)
        np.maximum.at(out, item_to_chunk, item_scores if items is None else item_scores[items])
        return out

    def signals(self, text, kind, cfg, exclude_q=None):
        """Ranked chunk lists from each retrieval signal for one query text."""
        out = []
        if cfg["bm25"] and kind != "hyde":
            toks = tokenize(text)
            out.append(("bm25", self._rank(self.bm25_chunks.scores(toks), positive=True)))
            if cfg["questions"] and self.bm25_questions:
                qs = self.bm25_questions.scores(toks)
                if exclude_q is not None:
                    qs[exclude_q] = -np.inf
                out.append(("bm25_q", self._rank(self._chunk_max(qs, self.qc_c, self.qc_q), top=cfg["q_top"], positive=True)))
        if cfg["dense"] and self.embedder is not None:
            e = self.embedder.encode([text], query=(kind != "hyde"))[0]
            out.append(("dense", self._rank(self._chunk_max(self.p_emb @ e, self.p2c))))
            if cfg["questions"] and len(self.q_emb) and kind != "hyde":
                qs = self.q_emb @ self.embedder.encode([text])[0]
                if exclude_q is not None:
                    qs[exclude_q] = -np.inf
                out.append(("dense_q", self._rank(self._chunk_max(qs, self.qc_c, self.qc_q), top=cfg["q_top"])))
        return out

    def referenced(self, question):
        """Chunks of provisions that the question names explicitly."""
        refs = []
        for m in re.finditer(r"\b(?:Articles?|Art\.)\s+((?:\d+(?:\([^)]*\))*\s*(?:,|and|or|to|–|-)?\s*)+)", question, re.I):
            for n in re.findall(r"\d+", re.sub(r"\([^)]*\)", "", m.group(1))):
                refs += self.ref_index.get(("article", n), [])
        for m in re.finditer(r"\bRecitals?\s+((?:\(?\d+\)?\s*(?:,|and|or|to|–|-)?\s*)+)", question, re.I):
            for n in re.findall(r"\d+", m.group(1)):
                refs += self.ref_index.get(("recital", n), [])
        for m in re.finditer(r"\bAnnex\s+([IVXL]+)\b", question):
            refs += self.ref_index.get(("annex", m.group(1)), [])
        return list(dict.fromkeys(refs))

    def retrieve(self, question, expansions=(), top_k=5, candidates=20, context_words=2800, exclude_q=None, cfg=None,
                 exclude_chunks=()):
        cfg = {"bm25": True, "dense": True, "questions": True, "rerank": True, "q_top": 10, "q_weight": 1.0, **(cfg or {})}
        excluded = set(exclude_chunks)
        queries = [(question, 2.0, "query")] + [(t, 1.0, k) for t, k in expansions]
        fused, evidence = defaultdict(float), defaultdict(set)
        for text, weight, kind in queries:
            for name, ranking in self.signals(text, kind, cfg, exclude_q):
                w = weight * (cfg["q_weight"] if name.endswith("_q") else 1.0)
                for r, ci in enumerate(ranking):
                    if ci in excluded:
                        continue
                    fused[ci] += w / (60 + r + 1)
                    evidence[ci].add(name)
        pinned = [ci for ci in self.referenced(question) if ci not in excluded]
        for ci in pinned:
            evidence[ci].add("named in question")
            fused[ci] += 0.5
        order = sorted(fused, key=lambda i: -fused[i])
        cand = list(dict.fromkeys(order[:candidates] + pinned))

        final = {ci: fused[ci] for ci in cand}
        best = {}  # best re-ranker score per candidate chunk (cross-encoder logits; higher = more relevant)
        if cfg["rerank"] and self.reranker is not None and cand:
            cand_set = set(cand)
            pairs = [(p["chunk"], p["text"]) for p in self.passages if p["chunk"] in cand_set]
            scores = self.reranker.score(question, [t for _, t in pairs])
            for (ci, _), s in zip(pairs, scores):
                best[ci] = max(best.get(ci, -1e9), float(s))
            rerank_rank = {ci: r for r, ci in enumerate(sorted(best, key=lambda i: -best[i]))}
            fuse_rank = {ci: r for r, ci in enumerate(cand)}
            final = {ci: 1.0 / (60 + fuse_rank[ci]) + 2.0 / (60 + rerank_rank.get(ci, len(cand))) for ci in cand}
            for ci in cand:
                if ci in best:
                    evidence[ci].add(f"rerank {best[ci]:.2f}")
        for ci in pinned:
            final[ci] = final.get(ci, 0.0) + 1.0
        ranking = sorted(final, key=lambda i: -final[i])

        selected, words = [], 0
        for ci in ranking:
            w = chunk_words(self.chunks[ci])
            if len(selected) < top_k and words + w <= context_words:
                selected.append(ci)
                words += w
        for ci in list(selected):  # add the neighbouring parts of long articles/annexes when they fit
            c = self.chunks[ci]
            for nb in (ci - 1, ci + 1):
                if 0 <= nb < self.n_chunks and nb not in selected and nb not in excluded:
                    o = self.chunks[nb]
                    if o["kind"] == c["kind"] and o["number"] == c["number"] and words + chunk_words(o) <= context_words:
                        selected.append(nb)
                        words += chunk_words(o)
        scored = [best[ci] for ci in selected if ci in best]
        return {"ranking": ranking, "selected": sorted(selected), "scores": final, "evidence": evidence,
                "rerank_best": best, "top_rerank": max(scored) if scored else None}

    def context(self, selected):
        blocks = []
        for n, ci in enumerate(selected, 1):
            c = self.chunks[ci]
            where = f" [{c['context']}]" if c.get("context") else ""
            part = f" (part {c['part']} of {c['parts']})" if c["parts"] > 1 else ""
            blocks.append(f"[{n}] {c['label']}{part}{where}\n{c['text']}")
        return "\n\n".join(blocks)


# ---------- LLM backends ----------
ANSWER_LENGTH = 6144  # one fixed generate() shape: the model is compiled once for expansion and answering
VLLM_MODEL_ID = "zai-org/GLM-5.3"
VLLM_DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"


def chat_prompt(text):
    return f"<start_of_turn>user\n{text}<end_of_turn>\n<start_of_turn>model\n"


class Llm:
    """The answering model: the standard (untuned) instruct model, run locally with KerasHub.

    Everything else (query expansion, answering, the evaluation) only calls `generate(prompt) -> str`, so this class
    can be replaced by any other client with that one method, for example a call to a vLLM server (see `make_llm`).
    """

    def __init__(self, model_name):
        import common  # noqa: F401  (sets environment variables before keras is imported)
        import keras_hub

        common.require_gpu()
        self.model = keras_hub.models.GemmaCausalLM.from_preset(model_name, dtype="bfloat16")
        self.model.compile(sampler="greedy")
        tok = self.model.preprocessor.tokenizer
        self.stop = (tok.token_to_id("<end_of_turn>"), tok.end_token_id)

    def generate(self, prompt):
        out = self.model.generate(chat_prompt(prompt), max_length=ANSWER_LENGTH, stop_token_ids=self.stop, strip_prompt=True)
        return out.split("<end_of_turn>")[0].strip()

    def warmup(self):
        """Compile the generation function now (the first call otherwise takes much longer than later ones)."""
        self.generate("Say hello.")


class VllmLlm:
    """OpenAI-compatible vLLM client with the same generate(prompt) interface."""

    def __init__(self):
        self.api_key = os.environ.get("VLLM_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set VLLM_API_KEY in the environment to use --vllm.")
        self.base_url = os.environ.get("VLLM_BASE_URL", VLLM_DEFAULT_BASE_URL).rstrip("/")
        if not self.base_url:
            raise ValueError("VLLM_BASE_URL must not be empty.")

    def generate(self, prompt):
        payload = json.dumps({
            "model": VLLM_MODEL_ID,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": ANSWER_LENGTH,
        }).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")
            raise RuntimeError(f"vLLM request failed with HTTP {error.code}: {detail}") from error
        try:
            answer = result["choices"][0]["message"]["content"]
        except (IndexError, KeyError, TypeError) as error:
            raise RuntimeError("vLLM returned an invalid chat-completions response.") from error
        if not isinstance(answer, str):
            raise RuntimeError("vLLM returned a non-text answer.")
        return answer.strip()


def make_llm(args):
    """The single place where the answering model is created; replace it to use a different backend."""
    if getattr(args, "vllm", False):
        return VllmLlm()
    import common

    return Llm(getattr(args, "model", None) or common.DEFAULT_MODEL)


def expand_question(llm, question, n):
    prompt = (f"A user asks a question about the EU Artificial Intelligence Act (Regulation (EU) 2024/1689):\n\n{question}\n\n"
              f"Write {n} alternative formulations of this question that use the precise terminology of the regulation "
              f"(for example provider, deployer, high-risk AI system, general-purpose AI model, notified body), one per line, "
              f"without numbering. Then write a line starting with 'HYPOTHETICAL ANSWER:' followed by a short answer "
              f"(2-3 sentences) written in the style of the regulation's text.")
    text = llm.generate(prompt)
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", l).strip() for l in text.splitlines() if l.strip()]
    expansions = []
    for l in lines:
        if l.upper().startswith("HYPOTHETICAL ANSWER"):
            hyde = l.split(":", 1)[-1].strip()
            if hyde:
                expansions.append((hyde, "hyde"))
        elif len(l) > 10 and len([e for e in expansions if e[1] == "query"]) < n:
            expansions.append((l, "query"))
    return expansions


def answer_prompt(context, question):
    return ("You are an expert on the EU Artificial Intelligence Act (Regulation (EU) 2024/1689). Answer the question using "
            "ONLY the provisions below.\n- Cite the provisions you rely on, for example (Article 9(2)) or (Recital 47).\n"
            "- Quote key wording exactly when precision matters, in quotation marks.\n"
            "- If the provisions do not contain the answer, say so clearly. Do not guess or add outside knowledge.\n\n"
            f"PROVISIONS:\n{context}\n\nQUESTION: {question}")


def llm_answer(llm, context, question):
    return llm.generate(answer_prompt(context, question))


def answer_question(llm, index, question, ret):
    return llm_answer(llm, index.context(ret["selected"]), question)


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[‘’“”\"']", "'", s.lower())).strip()


def check_answer(index, answer, selected):
    available = {(index.chunks[i]["kind"], str(index.chunks[i]["number"]).upper()) for i in selected}
    cited = {(m.group(1).lower(), m.group(2).upper()) for m in re.finditer(r"\b(Article|Recital|Annex)\s+(\d+|[IVXL]+)\b", answer)}
    missing = sorted(cited - available)
    ctx = norm(index.context(selected))
    quotes = [q for q in re.findall(r"[“\"]([^”\"]{40,})[”\"]", answer) if norm(q) not in ctx]
    warnings = []
    if missing:
        warnings.append("cites provisions that were not retrieved (fine if mentioned in the retrieved text): "
                        + ", ".join(f"{k} {v}" for k, v in missing))
    warnings += [f"quote not found verbatim in the retrieved text: “{q[:80]}...”" for q in quotes]
    return warnings


def ask_once(index, llm, gate, question, expand=True, n_expansions=3, top_k=5, candidates=20, cfg=None, progress=None):
    """The whole pipeline for one question (expansion, retrieval, gate, answer, checks).

    Used by `rag.py ask` and by the chat server. `progress(stage)` is called with a short description of each stage.
    """
    say = progress or (lambda stage: None)
    timings, t_mark = {}, [time.perf_counter()]

    def done(name):
        now = time.perf_counter()
        timings[name] = now - t_mark[0]
        t_mark[0] = now

    expansions = []
    if expand:
        say("Rewriting the question with the terminology of the Act")
        expansions = expand_question(llm, question, n_expansions)
        done("query expansion")
    say("Searching the Act")
    ret = index.retrieve(question, expansions, top_k=top_k, candidates=candidates, cfg=cfg)
    context = index.context(ret["selected"])
    done("retrieval")
    result = {"question": question, "expansions": expansions, "ret": ret, "context": context, "gate": None,
              "answer": None, "warnings": [], "status": "answered", "timings": timings}
    if gate is not None:
        say("Checking whether the retrieved provisions can answer the question")
        ok, score = gate.decide(question, context, ret)
        done("gate")
        result["gate"] = {"name": gate.name, "score": float(score), "threshold": float(gate.threshold), "answerable": bool(ok)}
        if not ok:
            result["status"] = "refused"
            return result
    say("Writing the answer")
    result["answer"] = llm_answer(llm, context, question)
    done("answer")
    result["warnings"] = check_answer(index, result["answer"], ret["selected"])
    return result


def standalone_question(llm, question, history):
    """Rewrite a follow-up question so that it can be understood without the conversation.

    `history` is a list of (role, text) pairs, role "user" or "assistant". Shared by the chat server and `rag.py chat`.
    """
    turns = history[-6:]
    if not turns:
        return question
    convo = "\n".join(f"{'User' if r == 'user' else 'Assistant'}: {c[:600]}" for r, c in turns)
    prompt = ("Below is a conversation about the EU Artificial Intelligence Act (Regulation (EU) 2024/1689), followed by "
              "a new question. Rewrite the new question as a complete, standalone question that can be understood "
              "without the conversation: keep its meaning, add the missing subject from the conversation and do not "
              "answer it. If it is already standalone, repeat it unchanged. Reply with the question only.\n\n"
              f"CONVERSATION:\n{convo}\n\nNEW QUESTION: {question}\n\nSTANDALONE QUESTION:")
    lines = [l.strip() for l in llm.generate(prompt).splitlines() if l.strip()]
    rewritten = lines[0] if lines else ""
    return rewritten if 8 <= len(rewritten) <= 600 else question


# ---------- CLI ----------
def make_index(args, need_dense=True):
    cache = Path(args.cache_dir)
    embedder = Embedder(args.embed_model, cache) if need_dense else None
    reranker = None if args.no_rerank else Reranker(args.rerank_model, cache)
    index, built_with = RagIndex.load(args.index_dir, args.data_dir, embedder, reranker)
    if need_dense and built_with != args.embed_model:
        raise SystemExit(f"The index was built with {built_with}, not {args.embed_model}. Run `python rag.py build` again.")
    return index


def print_retrieval(index, ret, show_text):
    print("Retrieved provisions:")
    for ci in ret["selected"]:
        c = index.chunks[ci]
        part = f" (part {c['part']}/{c['parts']})" if c["parts"] > 1 else ""
        print(f"  - {c['label']}{part} | score {ret['scores'].get(ci, 0):.4f} | {', '.join(sorted(ret['evidence'].get(ci, [])))}")
        if show_text:
            print("    " + c["text"][:300].replace("\n", " ") + "...")


def cmd_build(args):
    embedder = Embedder(args.embed_model, Path(args.cache_dir))
    index = RagIndex.build(args.data_dir, embedder)
    index.save(args.index_dir, args.embed_model)
    print(f"Index written to {args.index_dir}")


def cfg_from_args(args):
    return {"questions": not args.no_questions, "q_top": args.question_top, "q_weight": args.question_weight}


def cmd_search(args):
    index = make_index(args, need_dense=not args.no_dense)
    cfg = {**cfg_from_args(args), "dense": not args.no_dense}
    ret = index.retrieve(args.question, top_k=args.top_k, candidates=args.candidates, cfg=cfg)
    print_retrieval(index, ret, show_text=True)


REFUSAL_TEXT = ("The retrieved provisions do not contain the answer to this question, so no answer is given. "
                "The closest provisions are listed above.")


def print_result(index, result):
    if result["expansions"]:
        print("Query expansion:\n" + "\n".join(f"  [{k}] {t}" for t, k in result["expansions"]))
    print_retrieval(index, result["ret"], show_text=False)
    if result["gate"]:
        g = result["gate"]
        print(f"Answerability gate ({g['name']}): score {g['score']:.2f}, threshold {g['threshold']:.2f} -> "
              f"{'answerable' if g['answerable'] else 'NOT answerable'}")
    if result["status"] == "refused":
        print(f"\n{REFUSAL_TEXT}\n")
    else:
        print(f"\n{result['answer']}\n")
        for w in result["warnings"]:
            print(f"WARNING: {w}")
    t = result.get("timings")
    if t:
        print("Time: " + ", ".join(f"{k} {v:.1f}s" for k, v in t.items()) + f" (total {sum(t.values()):.1f}s)")


def cmd_ask(args):
    if not args.question and not args.interactive:
        raise SystemExit("Give a question, or use `python rag.py chat` for a conversation.")
    index = make_index(args)
    llm = make_llm(args)
    gate = make_gate(args)
    cfg = cfg_from_args(args)
    question = args.question
    while True:
        if not question:
            question = input("\nQuestion (empty to quit): ").strip()
            if not question:
                break
        result = ask_once(index, llm, gate, question, expand=not args.no_expand, n_expansions=args.expansions,
                          top_k=args.top_k, candidates=args.candidates, cfg=cfg)
        print_result(index, result)
        if not args.interactive:
            break
        question = ""


def warm_up(llm, gate):
    """Compile the GPU code of the models before the first question (a few minutes the first time on a machine)."""
    for name, model in (("answering model", llm), ("gate", gate)):
        if hasattr(model, "warmup"):
            t0 = time.time()
            print(f"Warming up the {name} (compiling for the GPU; slow only the first time) ...", flush=True)
            model.warmup()
            print(f"  done in {time.time() - t0:.0f}s", flush=True)


def cmd_chat(args):
    """Terminal chat with conversation memory: the same pipeline as the web chat, no browser or network port needed."""
    index = make_index(args)
    llm = make_llm(args)
    gate = make_gate(args)
    cfg = cfg_from_args(args)
    if not args.no_warmup:
        warm_up(llm, gate)
    history = []
    print("\nEU AI Act assistant. Ask a question; follow-ups are understood. "
          "/new forgets the conversation, an empty line or Ctrl-D quits.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in ("/quit", "/exit"):
            break
        if question.lower() == "/new":
            history = []
            print("Conversation cleared.")
            continue
        searched = standalone_question(llm, question, history)
        if searched != question:
            print(f"Searching for: {searched}")
        result = ask_once(index, llm, gate, searched, expand=not args.no_expand, n_expansions=args.expansions,
                          top_k=args.top_k, candidates=args.candidates, cfg=cfg,
                          progress=lambda stage: print(f"  ... {stage}", flush=True))
        print_result(index, result)
        history += [("user", question), ("assistant", REFUSAL_TEXT if result["status"] == "refused" else result["answer"])]


ABLATION_CONFIGS = [("BM25 only (chunks)", {"dense": False, "questions": False, "rerank": False}),
                    ("dense only (chunks)", {"bm25": False, "questions": False, "rerank": False}),
                    ("hybrid (chunks)", {"questions": False, "rerank": False}),
                    ("hybrid + question index", {"rerank": False}),
                    ("hybrid + question index + rerank", {})]


def common_parser():
    """Arguments shared by all commands (also used by eval_rag.py)."""
    common_args = argparse.ArgumentParser(add_help=False)
    common_args.add_argument("--data_dir", default="data/processed")
    common_args.add_argument("--index_dir", default="data/rag_index")
    common_args.add_argument("--cache_dir", default=".cache/fastembed", help="Where fastembed stores downloaded models")
    common_args.add_argument("--embed_model", default="BAAI/bge-base-en-v1.5")
    common_args.add_argument("--rerank_model", default="BAAI/bge-reranker-base",
                             help="Cross-encoder; Xenova/ms-marco-MiniLM-L-12-v2 is a much smaller, faster alternative")
    common_args.add_argument("--top_k", type=int, default=5, help="Provisions given to the LLM (plus neighbouring parts)")
    common_args.add_argument("--candidates", type=int, default=20, help="Candidates passed to the re-ranker")
    common_args.add_argument("--no_rerank", action="store_true")
    common_args.add_argument("--no_questions", action="store_true", help="Do not use the stored-question index")
    common_args.add_argument("--question_top", type=int, default=10, help="Chunks taken from each stored-question ranking")
    common_args.add_argument("--question_weight", type=float, default=1.0,
                             help="Weight of the stored-question signals in the fusion (tune with `eval --ablate`)")
    return common_args


def cmd_eval(args):
    index = make_index(args)
    if not index.questions:
        raise SystemExit("No stored questions in the index; run `python data_bundle.py restore` and `python rag.py build` first.")
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(len(index.questions), size=min(args.n, len(index.questions)), replace=False)
    configs = ABLATION_CONFIGS if args.ablate else ABLATION_CONFIGS[-1:]
    print(f"Retrieval on {len(sample)} stored questions (each question is removed from the question index "
          f"while it is tested). hit@k = a gold provision is among the top k:")
    for name, cfg in configs:
        if cfg.get("rerank", True) and index.reranker is None:
            continue
        hits, mrr = Counter(), 0.0
        for qi in sample:
            q = index.questions[int(qi)]
            ret = index.retrieve(q["question"], top_k=args.top_k, candidates=args.candidates, exclude_q=int(qi),
                                 cfg={**cfg_from_args(args), **cfg})
            rank = next((r for r, ci in enumerate(ret["ranking"]) if ci in set(q["chunks"])), None)
            if rank is not None:
                mrr += 1.0 / (rank + 1)
                for k in (1, 3, 5, 10):
                    hits[k] += rank < k
        n = len(sample)
        print(f"  {name:36s} hit@1 {hits[1] / n:.3f} | hit@3 {hits[3] / n:.3f} | hit@5 {hits[5] / n:.3f} | "
              f"hit@10 {hits[10] / n:.3f} | MRR {mrr / n:.3f}", flush=True)


def main():
    common_args = common_parser()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", parents=[common_args], help="build the embedding index").set_defaults(fn=cmd_build)
    s = sub.add_parser("search", parents=[common_args], help="retrieval only")
    s.add_argument("question")
    s.add_argument("--no_dense", action="store_true", help="BM25 only, no embedding model needed")
    s.set_defaults(fn=cmd_search)
    a = sub.add_parser("ask", parents=[common_args], help="retrieve and answer with Gemma")
    a.add_argument("question", nargs="?", default="")
    a.add_argument("--interactive", action="store_true", help="keep asking single questions (no memory); see `chat`")
    c = sub.add_parser("chat", parents=[common_args], help="terminal chat with conversation memory")
    c.add_argument("--no_warmup", action="store_true", help="Skip compiling the models at start-up (the first questions are then slow)")
    for sp in (a, c):
        sp.add_argument("--model", default=None, help="KerasHub preset or hf:// handle of the answering model (default: common.DEFAULT_MODEL, untuned)")
        sp.add_argument("--vllm", action="store_true", help="Use the remote GLM-5.3 vLLM API (requires VLLM_API_KEY)")
        sp.add_argument("--no_expand", action="store_true", help="Skip LLM query expansion")
        sp.add_argument("--expansions", type=int, default=3)
        add_gate_args(sp)
    a.set_defaults(fn=cmd_ask)
    c.set_defaults(fn=cmd_chat)
    e = sub.add_parser("eval", parents=[common_args], help="retrieval quality on the stored questions")
    e.add_argument("--n", type=int, default=100)
    e.add_argument("--ablate", action="store_true", help="Also run simpler configurations for comparison")
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(fn=cmd_eval)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
