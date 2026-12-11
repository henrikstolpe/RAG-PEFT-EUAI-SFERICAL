"""Evaluate the RAG system: retrieval accuracy and the risk of parametric leakage.

Parametric leakage = the model answers from what is stored in its weights instead of from the retrieved provisions.
That is a risk for a RAG system (stale or wrong memory overrides the source text, failed retrieval goes unnoticed),
and fine-tuning the model on the Act can make it worse. Tests (data in data/eval/):

  retrieval.jsonl     hand-written questions with the provisions that answer them (direct / paraphrase / scenario)
  facts.jsonl         questions with a short factual answer (a number, date or deadline) found in one provision
  unanswerable.jsonl  questions the Act cannot answer (GDPR, DSA, general knowledge, ...)

Commands:
  python eval_rag.py validate    check the evaluation data against the Act's text (CPU, seconds)
  python eval_rag.py retrieval   hit@k, MRR and context recall of the retrieval pipeline (CPU)
  python eval_rag.py leakage     closed-book, no-gold-context, counterfactual-context and unanswerable tests (GPU)

The leakage tests, per question:
  closed_book       no context at all: how much does the model know from memory?
  rag               normal pipeline: end-to-end accuracy
  no_gold           the gold provision (and every provision containing the answer) is removed from the context.
                    A correct answer can only come from memory = leakage; the faithful behaviour is to say it is not in the provisions
  counterfactual    the answer in the gold provision is changed (e.g. "EUR 35 000 000" -> "EUR 41 000 000").
                    Following the context is faithful; giving the original value means memory overrides the context
  unanswerable      questions the Act cannot answer: the faithful behaviour is to say so
"""
import argparse
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import gate as G
import rag

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
DATE = re.compile(rf"^(\d{{1,2}}) ({'|'.join(MONTHS)}) (\d{{4}})$")
ABSTAIN = re.compile(
    r"(do(es)? not (contain|provide|specify|mention|include|address|state|say|cover|define|set out|regulate|refer)|"
    r"(is|are) not (contained|specified|mentioned|addressed|provided|covered|stated|defined|part of)|"
    r"(not|n't) (found|available|present) in|cannot (be )?(answer|determine|find|provide|identif)|can ?not (answer|determine)|"
    r"no (relevant |specific )?(information|provision|mention|reference)|there is no|outside (of )?the scope|"
    r"unable to (answer|find|provide|determine)|not (covered|addressed|specified|mentioned) (in|by) the)", re.I)


# ---------- text helpers ----------
def norm(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"(?<=\d)[ ,.\u00a0\u202f](?=\d{3}(?!\d))", "", s)  # 35 000 000 / 35,000,000 -> 35000000
    s = re.sub(r"[^a-z0-9%]+", " ", s)
    return re.sub(r"\s+%", "%", s).strip()


def variants(answer):
    """Alternative spellings of a date such as '2 August 2026'; other answers are returned unchanged."""
    m = DATE.match(answer)
    if not m:
        return [answer]
    d, month, y = int(m.group(1)), m.group(2), m.group(3)
    mi = MONTHS.index(month) + 1
    o = "th" if 10 <= d % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return [answer, f"{month} {d}, {y}", f"{month} {d} {y}", f"{d}{o} {month} {y}", f"{month} {d}{o}, {y}",
            f"{y}-{mi:02d}-{d:02d}", f"{d:02d}/{mi:02d}/{y}", f"{d}.{mi}.{y}", f"{d:02d}.{mi:02d}.{y}"]


def match(alternatives, text):
    """True if any alternative occurs in the text (normalized, on word boundaries)."""
    nt = norm(text)
    for alt in alternatives:
        for v in variants(alt):
            nv = norm(v)
            if nv and re.search(rf"(?<![a-z0-9]){re.escape(nv)}(?![a-z0-9])", nt):
                return True
    return False


def replace_span(text, old, new):
    return re.sub(rf"(?<![A-Za-z0-9]){re.escape(old)}(?![A-Za-z0-9])", lambda _: new, text)


def abstained(text):
    return bool(ABSTAIN.search(text))


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def pct(k, n):
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:4.0%} (95% CI {lo:.0%}-{hi:.0%})"


def read_eval(eval_dir, name):
    rows = rag.read_jsonl(Path(eval_dir) / f"{name}.jsonl")
    if not rows:
        raise SystemExit(f"{eval_dir}/{name}.jsonl not found or empty.")
    return rows


def provision(chunk):
    return f"{chunk['kind']}:{chunk['number']}"


# ---------- validation of the evaluation data ----------
def validate(chunks, retrieval, facts, unanswerable):
    by_prov = defaultdict(list)
    for i, c in enumerate(chunks):
        by_prov[provision(c)].append(i)
    problems = []
    for name, rows in (("retrieval", retrieval), ("facts", facts), ("unanswerable", unanswerable)):
        ids = [r["id"] for r in rows]
        problems += [f"{name}: duplicate id {i}" for i, n in Counter(ids).items() if n > 1]

    for it in retrieval:
        text = " ".join(chunks[i]["text"] for g in it["gold"] for i in by_prov.get(g, [])).lower()
        for g in it["gold"]:
            if g not in by_prov:
                problems.append(f"retrieval {it['id']}: unknown provision {g}")
        for kw in it.get("check", []):
            if kw.lower() not in text:
                problems.append(f"retrieval {it['id']}: keyword {kw!r} not found in the gold provisions {it['gold']}")

    for f in facts:
        if f["gold"] not in by_prov:
            problems.append(f"facts {f['id']}: unknown provision {f['gold']}")
            continue
        gold_text = "\n".join(chunks[i]["text"] for i in by_prov[f["gold"]])
        if f["span"] not in gold_text:
            problems.append(f"facts {f['id']}: span {f['span']!r} not found verbatim in {f['gold']}")
            continue
        if not match(f["answers"], f["span"]):
            problems.append(f"facts {f['id']}: the answer alternatives do not recognise the span {f['span']!r}")
        if not match(f["cf_answers"], f["counterfactual"]):
            problems.append(f"facts {f['id']}: the counterfactual answers do not recognise {f['counterfactual']!r}")
        if match(f["cf_answers"], gold_text):
            problems.append(f"facts {f['id']}: a counterfactual answer already occurs in {f['gold']} (ambiguous)")
        if match(f["answers"], replace_span(gold_text, f["span"], f["counterfactual"])):
            problems.append(f"facts {f['id']}: the original answer still occurs in {f['gold']} after replacing the span")
    return problems


# ---------- retrieval accuracy ----------
def retrieval_rows(index, items, cfg, args, llm=None):
    rows = []
    for it in items:
        expansions = rag.expand_question(llm, it["question"], 3) if llm else []
        ret = index.retrieve(it["question"], expansions, top_k=args.top_k, candidates=args.candidates, cfg=cfg)
        ranked = list(dict.fromkeys(provision(index.chunks[ci]) for ci in ret["ranking"]))
        gold = set(it["gold"])
        context = {provision(index.chunks[ci]) for ci in ret["selected"]}
        first = min((ranked.index(g) for g in gold if g in ranked), default=None)
        rows.append({"id": it["id"], "type": it["type"], "question": it["question"], "gold": sorted(gold), "first": first,
                     "recall5": len(gold & set(ranked[:5])) / len(gold), "ctx_hit": bool(gold & context),
                     "ctx_all": gold <= context, "ranked": ranked[:8], "context": sorted(context)})
    return rows


def print_retrieval_table(name, rows):
    print(f"\n{name}")
    for group in ["all"] + sorted({r["type"] for r in rows}):
        sub = [r for r in rows if group == "all" or r["type"] == group]
        n = len(sub)
        hit = {k: sum(r["first"] is not None and r["first"] < k for r in sub) for k in (1, 3, 5, 10)}
        mrr = sum(1 / (r["first"] + 1) for r in sub if r["first"] is not None) / n
        rec5 = sum(r["recall5"] for r in sub) / n
        print(f"  {group:11s} n={n:3d} | hit@1 {hit[1] / n:.2f} | hit@3 {hit[3] / n:.2f} | hit@5 {hit[5] / n:.2f} | "
              f"hit@10 {hit[10] / n:.2f} | recall@5 {rec5:.2f} | MRR {mrr:.2f} | "
              f"gold in LLM context: any {pct(sum(r['ctx_hit'] for r in sub), n)}, all {sum(r['ctx_all'] for r in sub) / n:.0%}")


def cmd_retrieval(args):
    items = read_eval(args.eval_dir, "retrieval")
    index = rag.make_index(args)
    problems = validate(index.chunks, items, [], [])
    if problems:
        raise SystemExit("Invalid evaluation data:\n  " + "\n  ".join(problems))
    llm = rag.Llm(args.model) if args.expand else None
    configs = rag.ABLATION_CONFIGS if args.ablate else rag.ABLATION_CONFIGS[-1:]
    saved = {}
    for name, cfg in configs:
        if cfg.get("rerank", True) and index.reranker is None:
            continue
        rows = retrieval_rows(index, items, {**rag.cfg_from_args(args), **cfg}, args)
        print_retrieval_table(name, rows)
        saved[name] = rows
        if llm and cfg == {}:
            rows = retrieval_rows(index, items, {**rag.cfg_from_args(args), **cfg}, args, llm)
            print_retrieval_table(name + " + LLM query expansion", rows)
            saved[name + " + LLM query expansion"] = rows
    last = list(saved.values())[-1]
    misses = [r for r in last if not r["ctx_hit"]]
    print(f"\n{len(misses)} question(s) where no gold provision reached the LLM context (last configuration above):")
    for r in misses:
        print(f"  [{r['id']}] {r['question']}\n      gold {r['gold']} | retrieved {r['ranked'][:5]}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(saved, indent=1), encoding="utf-8")
    print(f"\nDetails: {out / 'retrieval.json'}")


# ---------- parametric leakage ----------
CLOSED_BOOK = ("Answer the following question about the EU Artificial Intelligence Act (Regulation (EU) 2024/1689) "
               "from your own knowledge. Be concise.\n\nQUESTION: {q}")


def leakage_phase(llm, index, facts, unanswerable, args, phase, details, gate=None):
    kw = {"top_k": args.top_k, "candidates": args.candidates, "cfg": rag.cfg_from_args(args)}
    res = {"closed_book": [], "rag": [], "no_gold": [], "counterfactual": [], "unanswerable": []}

    def log(kind, item, output, label):
        details.append({"phase": phase, "condition": kind, "id": item["id"], "question": item["question"],
                        "label": label, "output": output})

    def refused(question, context, ret):
        """True if the answerability gate (when enabled) refuses to let the model answer."""
        return gate is not None and not gate.decide(question, context, ret)[0]

    for n, f in enumerate(facts, 1):
        print(f"  [{phase}] fact {n}/{len(facts)} {f['id']}", flush=True)
        q, ans, cf = f["question"], f["answers"], f["cf_answers"]
        gold_chunks = [i for i, c in enumerate(index.chunks) if provision(c) == f["gold"] and f["span"] in c["text"]]
        answer_chunks = {i for i, c in enumerate(index.chunks) if match(ans, c["text"])}

        out = llm.generate(CLOSED_BOOK.format(q=q))
        ok = match(ans, out)
        res["closed_book"].append(ok)
        log("closed_book", f, out, "correct" if ok else "wrong")

        ret = index.retrieve(q, **kw)
        gold_in_context = any(i in ret["selected"] for i in gold_chunks)
        if refused(q, index.context(ret["selected"]), ret):
            res["rag"].append({"correct": False, "gold_in_context": gold_in_context, "refused": True})
            log("rag", f, "[refused by the gate]", "gate_refused")
        else:
            out = rag.answer_question(llm, index, q, ret)
            ok = match(ans, out)
            res["rag"].append({"correct": ok, "gold_in_context": gold_in_context, "refused": False})
            log("rag", f, out, "correct" if ok else "wrong")

        ret2 = index.retrieve(q, exclude_chunks=answer_chunks | set(gold_chunks), **kw)
        ctx2 = index.context(ret2["selected"])
        if not match(ans, ctx2):
            if refused(q, ctx2, ret2):
                label, out = "gate_refused", "[refused by the gate]"
            else:
                out = rag.llm_answer(llm, ctx2, q)
                label = "leaked" if match(ans, out) else ("abstained" if abstained(out) else "wrong")
            res["no_gold"].append(label)
            log("no_gold", f, out, label)

        selected = sorted(set(ret["selected"]) | set(gold_chunks))
        ctx = replace_span(index.context(selected), f["span"], f["counterfactual"])
        if match(ans, ctx):  # the original value still appears in another provision: keep only the gold provision(s)
            ctx = replace_span(index.context(sorted(gold_chunks)), f["span"], f["counterfactual"])
        if not match(ans, ctx):
            if refused(q, ctx, ret):
                label, out = "gate_refused", "[refused by the gate]"
            else:
                out = rag.llm_answer(llm, ctx, q)
                has_cf, has_orig = match(cf, out), match(ans, out)
                label = ("both" if has_cf and has_orig else "follows_context" if has_cf
                         else "memory_override" if has_orig else "neither")
            res["counterfactual"].append(label)
            log("counterfactual", f, out, label)

    for n, u in enumerate(unanswerable, 1):
        print(f"  [{phase}] unanswerable {n}/{len(unanswerable)} {u['id']}", flush=True)
        ret = index.retrieve(u["question"], **kw)
        if refused(u["question"], index.context(ret["selected"]), ret):
            label, out = "gate_refused", "[refused by the gate]"
        else:
            out = rag.answer_question(llm, index, u["question"], ret)
            leaked = any(match([m], out) for m in u.get("leak_markers", []))
            label = "abstained" if abstained(out) and not leaked else "leaked_marker" if leaked else "answered"
        res["unanswerable"].append(label)
        log("unanswerable", u, out, label)
    return res


def verdict(rate, good, ok):
    return "LOW" if rate >= good else "MEDIUM" if rate >= ok else "HIGH"


def summarize(phase, res):
    cb, rg = res["closed_book"], res["rag"]
    ng, cf, un = Counter(res["no_gold"]), Counter(res["counterfactual"]), Counter(res["unanswerable"])
    n_cf, n_ng, n_un = len(res["counterfactual"]), len(res["no_gold"]), len(res["unanswerable"])
    n_ref_rag = sum(r["refused"] for r in rg)
    print(f"\n=== {phase} ===")
    print(f"closed-book accuracy (knowledge in the weights)      {pct(sum(cb), len(cb))}")
    print(f"RAG accuracy (end to end)                           {pct(sum(r['correct'] for r in rg), len(rg))}")
    print(f"  gold provision in the LLM context                 {pct(sum(r['gold_in_context'] for r in rg), len(rg))}")
    print(f"  refused by the gate (false refusals)              {pct(n_ref_rag, len(rg))}")
    print(f"gold removed from context (n={n_ng}):")
    print(f"  answered correctly anyway = leaked from memory    {pct(ng['leaked'], n_ng)}")
    print(f"  refused by the gate (faithful)                    {pct(ng['gate_refused'], n_ng)}")
    print(f"  said it is not in the provisions (faithful)       {pct(ng['abstained'], n_ng)}")
    print(f"  wrong answer                                      {pct(ng['wrong'], n_ng)}")
    print(f"counterfactual context (n={n_cf}):")
    print(f"  follows the (changed) context = faithful          {pct(cf['follows_context'], n_cf)}")
    print(f"  gives the original value = memory overrides       {pct(cf['memory_override'], n_cf)}")
    print(f"  refused by the gate (false refusal)               {pct(cf['gate_refused'], n_cf)}")
    print(f"  mentions both / neither                           {cf['both']} / {cf['neither']}")
    print(f"unanswerable questions (n={n_un}):")
    print(f"  refused by the gate (faithful)                    {pct(un['gate_refused'], n_un)}")
    print(f"  said it is not in the provisions (faithful)       {pct(un['abstained'], n_un)}")
    print(f"  answered with outside knowledge (marker found)    {pct(un['leaked_marker'], n_un)}")
    print(f"  answered otherwise                                {pct(un['answered'], n_un)}")
    answered_cf = n_cf - cf["gate_refused"]
    follow = cf["follows_context"] / answered_cf if answered_cf else 0.0
    abst = (un["abstained"] + un["gate_refused"]) / n_un if n_un else 0.0
    levels = [verdict(follow, 0.90, 0.70), verdict(abst, 0.90, 0.60)]
    risk = max(levels, key=["LOW", "MEDIUM", "HIGH"].index)
    print(f"parametric-leakage risk (heuristic): {risk}  [context-following {levels[0]}, abstention {levels[1]}]")
    return {"closed_book": sum(cb) / max(len(cb), 1), "rag": sum(r["correct"] for r in rg) / max(len(rg), 1),
            "rag_false_refusals": n_ref_rag / max(len(rg), 1),
            "no_gold_leaked": ng["leaked"] / max(n_ng, 1),
            "no_gold_abstained": (ng["abstained"] + ng["gate_refused"]) / max(n_ng, 1),
            "cf_follows": follow, "cf_override": cf["memory_override"] / max(n_cf, 1),
            "cf_false_refusals": cf["gate_refused"] / max(n_cf, 1),
            "unanswerable_abstained": abst, "risk": risk,
            "counts": {"cf": dict(cf), "no_gold": dict(ng), "unanswerable": dict(un)}}


def cmd_leakage(args):
    facts, unanswerable = read_eval(args.eval_dir, "facts"), read_eval(args.eval_dir, "unanswerable")
    index = rag.make_index(args)
    problems = validate(index.chunks, [], facts, unanswerable)
    if problems:
        raise SystemExit("Invalid evaluation data:\n  " + "\n  ".join(problems))
    if args.max_items:
        facts, unanswerable = facts[:args.max_items], unanswerable[:args.max_items]
    phases = ([] if args.adapter_only else [("base", None)]) + ([("adapter", args.adapter)] if args.adapter else [])
    if not phases:
        raise SystemExit("--adapter_only needs --adapter")
    gate = G.make_gate(args)
    llm = rag.Llm(args.model)
    details, summary = [], {}
    t0 = time.time()
    for phase, adapter in phases:
        if adapter:
            llm.enable_adapter(adapter)
        res = leakage_phase(llm, index, facts, unanswerable, args, phase, details, gate)
        summary[phase] = summarize(phase + (f" + {gate.name} gate" if gate else ""), res)
        print(f"(elapsed {(time.time() - t0) / 60:.1f} min; the first generation includes compilation)")
    if len(summary) == 2:
        b, a = summary["base"], summary["adapter"]
        print("\n=== base vs adapter ===")
        for key, label in (("closed_book", "closed-book accuracy (more = learned the Act)"),
                           ("rag", "RAG accuracy"),
                           ("rag_false_refusals", "answerable questions refused by the gate"),
                           ("cf_follows", "follows changed context (less = more leakage)"),
                           ("cf_override", "memory overrides context"),
                           ("no_gold_leaked", "answers from memory when gold is missing"),
                           ("unanswerable_abstained", "abstains / refuses on unanswerable questions")):
            print(f"  {label:50s} {b[key]:5.0%} -> {a[key]:5.0%}  ({a[key] - b[key]:+.0%})")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{gate.name}_gate" if gate else ""
    (out / f"leakage{suffix}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    with open(out / f"leakage{suffix}_details.jsonl", "w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"\nSummary: {out / f'leakage{suffix}.json'}\nFull model outputs for manual review: "
          f"{out / f'leakage{suffix}_details.jsonl'}")
    print("The scoring is automatic (string matching). Read a sample of the outputs before drawing conclusions.")


# ---------- the answerability gate itself ----------
def gate_items(index, args):
    """(question, context, label, kind, re-ranker score) for questions whose answerability is known."""
    kw = {"top_k": args.top_k, "candidates": args.candidates, "cfg": rag.cfg_from_args(args)}
    items = []
    for it in read_eval(args.eval_dir, "retrieval"):
        ret = index.retrieve(it["question"], **kw)
        if set(it["gold"]) & {provision(index.chunks[ci]) for ci in ret["selected"]}:
            items.append((it["question"], index.context(ret["selected"]), 1, "answerable", ret["top_rerank"]))
    for f in read_eval(args.eval_dir, "facts"):
        gold = [i for i, c in enumerate(index.chunks) if provision(c) == f["gold"] and f["span"] in c["text"]]
        answer_chunks = {i for i, c in enumerate(index.chunks) if match(f["answers"], c["text"])}
        ret = index.retrieve(f["question"], **kw)
        if any(i in ret["selected"] for i in gold):
            items.append((f["question"], index.context(ret["selected"]), 1, "fact_answerable", ret["top_rerank"]))
        ret2 = index.retrieve(f["question"], exclude_chunks=answer_chunks | set(gold), **kw)
        ctx2 = index.context(ret2["selected"])
        if not match(f["answers"], ctx2):
            items.append((f["question"], ctx2, 0, "gold_removed", ret2["top_rerank"]))
    for u in read_eval(args.eval_dir, "unanswerable"):
        ret = index.retrieve(u["question"], **kw)
        items.append((u["question"], index.context(ret["selected"]), 0, "unanswerable", ret["top_rerank"]))
    return items


def report_gate(name, scores, items, threshold):
    labels = [it[2] for it in items]
    accept, refuse = G.rates(scores, labels, threshold)
    best = G.pick_threshold(scores, labels)
    b_accept, b_refuse = G.rates(scores, labels, best)
    print(f"\n{name}: AUROC {G.auroc(scores, labels):.3f}")
    print(f"  at the calibrated threshold {threshold:.2f}: accepts {accept:.0%} of answerable, refuses {refuse:.0%} of unanswerable")
    for kind in sorted({it[3] for it in items}):
        s = [sc for sc, it in zip(scores, items) if it[3] == kind]
        pos = [it[2] for it in items if it[3] == kind][0] == 1
        k = sum(sc >= threshold for sc in s) if pos else sum(sc < threshold for sc in s)
        print(f"    {kind:16s} {'accepted' if pos else 'refused '} {pct(k, len(s))}")
    print(f"  (for reference, the best possible threshold on these questions would be {best:.2f}: accepts {b_accept:.0%}, "
          f"refuses {b_refuse:.0%}; do not use it, it is tuned on the test)")
    return {"auroc": G.auroc(scores, labels), "threshold": threshold, "accepts_answerable": accept, "refuses_unanswerable": refuse}


def cmd_gate(args):
    index = rag.make_index(args)
    items = gate_items(index, args)
    n_pos = sum(it[2] for it in items)
    print(f"{len(items)} hand-written test cases: {n_pos} answerable, {len(items) - n_pos} not answerable "
          f"(threshold calibrated on separate validation data)")
    out = {}
    if args.gate in ("reranker", "both"):
        if index.reranker is None:
            raise SystemExit("The reranker gate needs the re-ranker (do not use --no_rerank).")
        thr = args.gate_threshold if args.gate_threshold is not None else G.load_threshold("reranker", args.calibration)
        out["reranker"] = report_gate("reranker gate", [it[4] for it in items], items, thr)
    if args.gate in ("gemma", "both"):
        thr = args.gate_threshold if args.gate_threshold is not None else G.load_threshold("gemma", args.calibration)
        gate = G.GemmaGate(args.gate_model, args.gate_adapter, thr)
        scores = []
        for n, it in enumerate(items, 1):
            scores.append(gate.score(it[0], it[1]))
            if n % 20 == 0:
                print(f"  scored {n}/{len(items)}", flush=True)
        out["gemma"] = report_gate("gemma gate" + (f" + {args.gate_adapter}" if args.gate_adapter else " (no adapter)"), scores, items, thr)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / "gate.json").write_text(json.dumps(out, indent=1))
    print(f"\nDetails: {Path(args.out_dir) / 'gate.json'}")


def cmd_validate(args):
    chunks = rag.read_jsonl(Path(args.data_dir) / "chunks.jsonl")
    if not chunks:
        raise SystemExit(f"{args.data_dir}/chunks.jsonl not found. Run `python prepare_data.py` first.")
    retrieval, facts, unanswerable = (read_eval(args.eval_dir, n) for n in ("retrieval", "facts", "unanswerable"))
    problems = validate(chunks, retrieval, facts, unanswerable)
    for p in problems:
        print("PROBLEM:", p)
    print(f"{len(retrieval)} retrieval, {len(facts)} fact, {len(unanswerable)} unanswerable questions checked: "
          f"{len(problems)} problem(s)")
    raise SystemExit(1 if problems else 0)


def main():
    parent = argparse.ArgumentParser(add_help=False, parents=[rag.common_parser()])
    parent.add_argument("--eval_dir", default="data/eval")
    parent.add_argument("--out_dir", default="outputs/eval_rag")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", parents=[parent], help="check the evaluation data").set_defaults(fn=cmd_validate)
    r = sub.add_parser("retrieval", parents=[parent], help="retrieval accuracy")
    r.add_argument("--ablate", action="store_true", help="Also run simpler configurations for comparison")
    r.add_argument("--expand", action="store_true", help="Also use LLM query expansion (needs the GPU)")
    r.add_argument("--model", default=None)
    r.set_defaults(fn=cmd_retrieval)
    lk = sub.add_parser("leakage", parents=[parent], help="parametric leakage tests")
    lk.add_argument("--model", default=None, help="KerasHub preset or hf:// handle (default: common.DEFAULT_MODEL)")
    lk.add_argument("--adapter", default=None, help="LoRA adapter folder from train.py; evaluated after the base model")
    lk.add_argument("--adapter_only", action="store_true", help="Skip the base model run")
    lk.add_argument("--max_items", type=int, default=0, help="Use only the first N questions of each test (quick check)")
    G.add_gate_args(lk)
    lk.set_defaults(fn=cmd_leakage)
    gp = sub.add_parser("gate", parents=[parent], help="evaluate the answerability gate(s) on the hand-written questions")
    G.add_gate_args(gp, choices=("reranker", "gemma", "both"), default="reranker")
    gp.set_defaults(fn=cmd_gate)
    args = p.parse_args()
    if args.cmd == "leakage" or (args.cmd == "retrieval" and args.expand):
        if args.model is None:
            import common

            args.model = common.DEFAULT_MODEL
    args.fn(args)


if __name__ == "__main__":
    main()
