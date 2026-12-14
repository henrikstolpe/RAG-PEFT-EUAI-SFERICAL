"""Parse the EU AI Act text into chunks and build exact (template-based) training data.

Needs no GPU and no third-party packages. Writes to --out_dir:
  chunks.jsonl    structured chunks (recitals, articles, annexes) with metadata
  qa_units.jsonl  the provision units that the stored questions (data/questions) refer to by id
  docs.jsonl      raw-text training documents (every chunk, with a context header)
  template.jsonl  exact Q&A built by templates (quotes, titles, structure, definitions)
"""
import argparse
import json
import random
import re
from pathlib import Path

ACT = "Regulation (EU) 2024/1689 (Artificial Intelligence Act)"
MAX_WORDS = 520  # keeps a chunk plus its header well below 1024 tokens

PAGE_MARKERS = [re.compile(p) for p in (
    r"^Official Journal$", r"^of the European Union$", r"^EN$", r"^L series$", r"^2024/1689 12\.7\.2024$",
    r"^EN OJ L, 12\.7\.2024$", r"^OJ L, 12\.7\.2024 EN$",
)]
ELI = re.compile(r"^(\d+/144 )?ELI: \S+( \d+/144)?$")
ITEM = re.compile(r"^(\d+\.|\([a-z]{1,4}\)|\(\d+\)|\([ivx]+\)|[-–•])\s")
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


def roman_to_int(s):
    total = 0
    for i, ch in enumerate(s):
        v = ROMAN[ch]
        total += -v if i + 1 < len(s) and ROMAN[s[i + 1]] > v else v
    return total


FOOTNOTE_START = re.compile(
    r"^\((\d+)\) (OJ [A-Z]|Regulation \(|Directive \(|Directive \d|Council |Commission |Position of|Decision |Judgment|"
    r"Opinion|European |Proposal|Case |Communication|Recommendation|Treaty|Charter|Joint|Framework|UN |United|Report|"
    r"Common|Text |Convention|Agreement|Directive|Regulation)")


def clean_lines(raw):
    """Drop Official Journal page headers/footers and footnotes (numbered (1), (2), ... in order)."""
    lines = [l.rstrip() for l in raw]
    out, expected, i = [], 1, 0
    while i < len(lines):
        line = lines[i]
        if ELI.match(line) or any(p.match(line) for p in PAGE_MARKERS):
            i += 1
            continue
        m = FOOTNOTE_START.match(line)
        if m and int(m.group(1)) == expected:
            expected += 1
            prev, extra = line, 0
            i += 1
            while (not prev.endswith(".") and extra < 3 and i < len(lines) and not ELI.match(lines[i])
                   and not re.match(r"^\(\d+\)\s", lines[i])):
                prev, extra, i = lines[i], extra + 1, i + 1
            continue
        out.append(line)
        i += 1
    print(f"Removed footnotes up to ({expected - 1}).")
    return out


def reflow(lines):
    """Join hard-wrapped lines into paragraphs; list items start new paragraphs."""
    paras = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if paras and not ITEM.match(line):
            prev = paras[-1]
            if prev.endswith("-") and line[:1].islower():
                paras[-1] = prev + line
            else:
                paras[-1] = prev + " " + line
        else:
            paras.append(line)
    return paras


def words(text):
    return len(text.split())


def pretty_title(s):
    s = s.strip().strip("`").strip()
    if s.isupper():
        s = s.lower().capitalize()
        for pat, rep in ((r"\bai\b", "AI"), (r"\beu\b", "EU"), (r"\bunion\b", "Union")):
            s = re.sub(pat, rep, s)
    return s


def split_paragraphs(paras, max_words=MAX_WORDS):
    """Pack paragraphs into parts of at most max_words (very long paragraphs are cut at sentence/clause ends)."""
    pieces = []
    for p in paras:
        if words(p) <= max_words:
            pieces.append(p)
            continue
        cur = ""
        for sent in re.split(r"(?<=[.;:])\s+", p):
            if cur and words(cur) + words(sent) > max_words:
                pieces.append(cur)
                cur = sent
            else:
                cur = f"{cur} {sent}".strip()
        if cur:
            pieces.append(cur)
    parts, cur = [], []
    for p in pieces:
        if cur and sum(words(x) for x in cur) + words(p) > max_words:
            parts.append(cur)
            cur = []
        cur.append(p)
    if cur:
        parts.append(cur)
    return ["\n".join(part) for part in parts]


def parse(lines):
    start = next(i for i, l in enumerate(lines) if l.startswith("(1) "))
    adopted = next(i for i, l in enumerate(lines) if l.startswith("HAVE ADOPTED THIS REGULATION"))
    first_annex = next(i for i, l in enumerate(lines) if i > adopted and re.match(r"^ANNEX I$", l))

    preamble = reflow(lines[:start])
    recitals, expected = {}, 1
    for line in lines[start:adopted]:
        m = re.match(r"^\((\d+)\)\s", line)
        if m and int(m.group(1)) == expected:
            recitals[expected] = [line[m.end():]]
            expected += 1
        else:
            recitals[expected - 1].append(line)
    recitals = {n: " ".join(reflow(v)) for n, v in recitals.items()}

    articles, annexes = {}, {}
    chapters, sections = {}, {}  # chapters[num] = title; sections[(chapter, num)] = title
    art_chapter, art_section = {}, {}
    cur, chap, sect, exp_art, exp_chap = None, None, None, 1, 1
    body = lines[adopted + 1:first_annex]
    i = 0
    while i < len(body):
        line = body[i]
        m_chap = re.match(r"^CHAPTER ([IVXL]+)$", line)
        m_sec = re.match(r"^SECTION (\d+)$", line)
        m_art = re.match(r"^Article (\d+)$", line)
        if m_chap and roman_to_int(m_chap.group(1)) == exp_chap:
            chap = m_chap.group(1)
            chapters[chap] = pretty_title(body[i + 1])
            sect, exp_chap, i, cur = None, exp_chap + 1, i + 2, None
            continue
        if m_sec and chap:
            sect = int(m_sec.group(1))
            sections[(chap, sect)] = pretty_title(body[i + 1])
            i, cur = i + 2, None
            continue
        if m_art and int(m_art.group(1)) == exp_art:
            cur = exp_art
            articles[cur] = {"title": pretty_title(body[i + 1]), "lines": []}
            art_chapter[cur], art_section[cur] = chap, sect
            exp_art += 1
            i += 2
            continue
        if cur is not None:
            articles[cur]["lines"].append(line)
        i += 1

    rest, cur = lines[first_annex:], None
    i = 0
    while i < len(rest):
        m = re.match(r"^ANNEX ([IVXL]+)$", rest[i])
        if m and roman_to_int(m.group(1)) == len(annexes) + 1:
            cur = m.group(1)
            annexes[cur] = {"title": pretty_title(rest[i + 1]), "lines": []}
            i += 2
            continue
        if cur:
            annexes[cur]["lines"].append(rest[i])
        i += 1

    return {"preamble": preamble, "recitals": recitals, "articles": articles, "annexes": annexes,
            "chapters": chapters, "sections": sections, "art_chapter": art_chapter, "art_section": art_section}


def make_chunks(p):
    chunks = []

    def ctx(chap, sect):
        parts = []
        if chap:
            parts.append(f"Chapter {chap} — {p['chapters'][chap]}")
        if chap and sect:
            parts.append(f"Section {sect} — {p['sections'][(chap, sect)]}")
        return " › ".join(parts)

    chunks.append({"id": "preamble", "kind": "preamble", "number": 0, "label": "Preamble",
                   "context": "", "text": "\n".join(p["preamble"]), "part": 1, "parts": 1})
    for n, text in p["recitals"].items():
        parts = split_paragraphs([text])
        for k, part in enumerate(parts, 1):
            chunks.append({"id": f"rec-{n:03d}-{k}", "kind": "recital", "number": n, "label": f"Recital {n}",
                           "context": "Recitals", "text": part, "part": k, "parts": len(parts)})
    for n, a in p["articles"].items():
        chap, sect = p["art_chapter"][n], p["art_section"][n]
        parts = split_paragraphs(reflow(a["lines"]))
        for k, text in enumerate(parts, 1):
            chunks.append({"id": f"art-{n:03d}-{k}", "kind": "article", "number": n,
                           "label": f"Article {n} — {a['title']}", "title": a["title"], "chapter": chap, "section": sect,
                           "context": ctx(chap, sect), "text": text, "part": k, "parts": len(parts)})
    for x, a in p["annexes"].items():
        parts = split_paragraphs(reflow(a["lines"]))
        for k, text in enumerate(parts, 1):
            chunks.append({"id": f"annex-{x}-{k}", "kind": "annex", "number": x,
                           "label": f"Annex {x} — {a['title']}", "title": a["title"], "context": "Annexes",
                           "text": text, "part": k, "parts": len(parts)})
    return chunks


def header(c):
    lines = [ACT]
    if c["context"]:
        lines.append(c["context"])
    label = c["label"] + (f" (part {c['part']} of {c['parts']})" if c["parts"] > 1 else "")
    lines.append(label)
    return "\n".join(lines)


def make_qa_units(chunks):
    """Group consecutive short recitals into units (the stored questions can then cover cross-references)."""
    units, group = [], []

    def flush():
        if group:
            a, b = group[0]["number"], group[-1]["number"]
            label = f"Recital {a}" if a == b else f"Recitals {a}–{b}"
            text = "\n\n".join(f"({c['number']}) {c['text']}" for c in group)
            units.append({"id": f"rec-{a:03d}-{b:03d}", "label": label,
                          "header": f"{ACT}\nRecitals\n{label}", "text": text})
            group.clear()

    for c in chunks:
        if c["kind"] == "recital":
            if group and sum(words(x["text"]) for x in group) + words(c["text"]) > MAX_WORDS:
                flush()
            group.append(c)
            continue
        flush()
        units.append({"id": c["id"], "label": c["label"] + (f" (part {c['part']} of {c['parts']})" if c["parts"] > 1 else ""),
                      "header": header(c), "text": c["text"]})
    flush()
    return units


def template_examples(p, chunks, rng):
    ex = []

    def add(q, a, src="template"):
        ex.append({"source": src, "question": q, "answer": a})

    names = ["the EU AI Act", "the AI Act", "Regulation (EU) 2024/1689"]
    name = lambda: rng.choice(names)

    for c in chunks:
        if c["kind"] == "preamble":
            continue
        body = f"{c['label']}" + (f" (part {c['part']} of {c['parts']})" if c["parts"] > 1 else "") + f"\n\n{c['text']}"
        if c["kind"] == "recital":
            part = f" (part {c['part']} of {c['parts']})" if c["parts"] > 1 else ""
            q = rng.choice([f"What does recital {c['number']}{part} of {name()} say?",
                            f"Quote recital {c['number']}{part} of {name()}.",
                            f"Give me the text of recital ({c['number']}){part} of {name()}."])
            add(q, f"Recital {c['number']}{part} of Regulation (EU) 2024/1689 states:\n\n{c['text']}", "recite")
        else:
            kind = "Article" if c["kind"] == "article" else "Annex"
            part = f" part {c['part']} of {c['parts']} of" if c["parts"] > 1 else ""
            q = rng.choice([f"Quote{part} {kind} {c['number']} of {name()}.",
                            f"What is the full text of{part} {kind} {c['number']} of {name()}?",
                            f"Reproduce{part} {kind} {c['number']} ({c['title']}) of {name()}."])
            add(q, body, "recite")

    arts = p["articles"]
    for n, a in arts.items():
        chap, sect = p["art_chapter"][n], p["art_section"][n]
        where = f"Chapter {chap} ({p['chapters'][chap]})" + (f", Section {sect} ({p['sections'][(chap, sect)]})" if sect else "")
        add(f"What is the title of Article {n} of {name()}?", f"Article {n} of the AI Act is titled “{a['title']}”.")
        add(f"Which article of {name()} is titled “{a['title']}”?", f"That is Article {n} of Regulation (EU) 2024/1689 (the AI Act).")
        add(f"In which chapter of {name()} is Article {n} ({a['title']}) located?", f"Article {n} ({a['title']}) is in {where} of the AI Act.")

    nums = list(arts)
    for chap, title in p["chapters"].items():
        in_chap = [n for n in nums if p["art_chapter"][n] == chap]
        listing = "\n".join(f"- Article {n}: {arts[n]['title']}" for n in in_chap)
        add(f"Which articles does Chapter {chap} of {name()} contain?",
            f"Chapter {chap} of the AI Act, “{title}”, contains Articles {in_chap[0]} to {in_chap[-1]}:\n{listing}")
        add(f"What is Chapter {chap} of {name()} about?", f"Chapter {chap} of the AI Act is titled “{title}” and covers Articles {in_chap[0]} to {in_chap[-1]}.")
    for (chap, sect), title in p["sections"].items():
        in_sec = [n for n in nums if p["art_chapter"][n] == chap and p["art_section"][n] == sect]
        listing = "\n".join(f"- Article {n}: {arts[n]['title']}" for n in in_sec)
        add(f"Which articles are in Section {sect} (“{title}”) of Chapter {chap} of {name()}?",
            f"Section {sect} of Chapter {chap} (“{title}”) contains Articles {in_sec[0]} to {in_sec[-1]}:\n{listing}")

    chap_list = "\n".join(f"- Chapter {c}: {t}" for c, t in p["chapters"].items())
    add(f"List the chapters of {name()}.", f"The AI Act (Regulation (EU) 2024/1689) has {len(p['chapters'])} chapters:\n{chap_list}")
    annex_list = "\n".join(f"- Annex {x}: {a['title']}" for x, a in p["annexes"].items())
    add(f"List the annexes of {name()} with their titles.", f"The AI Act has {len(p['annexes'])} annexes:\n{annex_list}")
    add(f"How many articles, recitals and annexes does {name()} have?",
        f"The AI Act (Regulation (EU) 2024/1689) has {len(arts)} articles in {len(p['chapters'])} chapters, {len(p['recitals'])} recitals and {len(p['annexes'])} annexes.")
    for x, a in p["annexes"].items():
        add(f"What is Annex {x} of {name()} titled?", f"Annex {x} of the AI Act is titled “{a['title']}”.")

    # Article 3 definitions: "(n) ‘term’ means ..."
    defs = []
    for para in reflow(arts[3]["lines"]):
        m = re.match(r"^\((\d+)\) ‘(.+?)’", para)
        if m:
            defs.append((int(m.group(1)), m.group(2), para[para.index("‘"):]))
    for n, term, full in defs:
        add(f"How does {name()} define “{term}”?", f"Article 3({n}) of the AI Act defines it as follows: {full}", "definition")
        add(f"What does Article 3({n}) of {name()} define?", f"Article 3({n}) of the AI Act defines the term “{term}”: {full}", "definition")
    return ex, len(defs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/euaiact.txt")
    ap.add_argument("--out_dir", default="data/processed")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.input).read_text(encoding="utf-8").splitlines()
    p = parse(clean_lines(raw))
    chunks = make_chunks(p)
    rng = random.Random(args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    units = make_qa_units(chunks)
    docs = [{"source": "doc", "text": f"{header(c)}\n\n{c['text']}"} for c in chunks]
    toc = [ACT, "Table of contents"]
    for chap, title in p["chapters"].items():
        toc.append(f"Chapter {chap} — {title}")
        for sect in [s for (c, s) in p["sections"] if c == chap]:
            toc.append(f"  Section {sect} — {p['sections'][(chap, sect)]}")
        toc += [f"  Article {n}: {p['articles'][n]['title']}" for n in p["articles"] if p["art_chapter"][n] == chap]
    toc += [f"Annex {x}: {a['title']}" for x, a in p["annexes"].items()]
    docs.append({"source": "doc", "text": "\n".join(toc)})
    template, n_defs = template_examples(p, chunks, rng)

    for name, rows in (("chunks", chunks), ("qa_units", units), ("docs", docs), ("template", template)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    longest = max(chunks, key=lambda c: words(c["text"]))
    print(f"recitals {len(p['recitals'])} | articles {len(p['articles'])} | annexes {len(p['annexes'])} | "
          f"chapters {len(p['chapters'])} | sections {len(p['sections'])} | definitions {n_defs}")
    print(f"chunks {len(chunks)} | qa_units {len(units)} | docs {len(docs)} | template examples {len(template)}")
    print(f"longest chunk: {longest['id']} with {words(longest['text'])} words")
    print(f"Wrote {out}/")


if __name__ == "__main__":
    main()
