"""Does a boilerplate filter help in SMALL batches? Draw many random small batches (each holding >=1 true copy pair) from the
TUNING corpora (sample, dev, dev2 - never test) and count wrong links (false positives) and kept true pairs for each setting."""
import json, logging, random, sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); logging.disable(logging.CRITICAL)
from integrity.boilerplate import apply_template_filter
from integrity.config import IngestConfig, MatchConfig
from integrity.embedding import Embedder
from integrity.evaluation import CORPORA, load_corpus
from integrity.peer import pairwise_doc_scores


class Memo:
    """Embeds each distinct text once (hundreds of overlapping batches reuse the same sentences)."""
    def __init__(self, e): self.e, self.cache = e, {}
    def encode(self, texts):
        new = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if new:
            for t, v in zip(new, self.e.encode(new)): self.cache[t] = v
        return np.array([self.cache[t] for t in texts]) if texts else np.zeros((0, 0), "float32")


def prompt_flag(name, manifest):
    docs = manifest["documents"]
    if name == "sample":
        return {d: "boilerplate_header" in v.get("labels", []) for d, v in docs.items()}
    return {d: v.get("has_prompt_header", False) for d, v in docs.items()}


def draw(corpus, flags, n, rng):
    usable = {d.doc_id for d in corpus.docs if d.usable}
    pairs = [p for p in corpus.positives if p[0] in usable and p[1] in usable]
    chosen = set(rng.choice(pairs))
    rest = sorted(usable - chosen); rng.shuffle(rest)
    chosen |= set(rest[: max(0, n - len(chosen))])
    return chosen


def evaluate(batch_docs, positives, emb, mcfg, icfg, thr=0.75):
    docs = apply_template_filter(batch_docs, mcfg, icfg, embedder=emb)
    usable = [d for d in docs if d.usable and d.chunks]
    chunks = [c for d in usable for c in d.chunks]
    if not chunks: return 0, 0, 0
    scores = pairwise_doc_scores(chunks, emb.encode([c.text for c in chunks]))
    ids = {d.doc_id for d in batch_docs}
    pos = {p for p in positives if p[0] in ids and p[1] in ids}
    flagged = {k for k, s in scores.items() if s >= thr}
    return len(flagged & pos), len(flagged - pos), len(pos)


FINAL = "--final" in sys.argv
FRACS, THRS = ((0.4,), (0.85,)) if FINAL else ((0.4, 0.5, 0.6), (0.80, 0.85, 0.90))
NAMES = ("test",) if FINAL else ("sample", "dev", "dev2")


def main():
    icfg, base = IngestConfig(), MatchConfig()
    emb = Memo(Embedder(base.embedding_model))
    corpora = {n: load_corpus(n) for n in NAMES}
    flags = {n: prompt_flag(n, c.manifest) for n, c in corpora.items()}
    variants = {
        "A no filter": replace(base, template_min_batch=10**6, template_semantic=False),
        "B lexical only (current)": replace(base, template_semantic=False),
    }
    for f in FRACS:
        for t in THRS:
            variants[f"C semantic frac={f} thr={t}"] = replace(base, template_semantic_fraction=f, template_semantic_threshold=t)
    sizes, draws = (5, 6, 8, 10, 12, 15, 18), 10
    rng = random.Random(7)
    rows = []                                    # (variant, corpus, size, prompt_share, tp, fp, npos)
    for name, c in corpora.items():
        for n in sizes:
            for _ in range(draws):
                ids = draw(c, flags[name], n, rng)
                bd = [d for d in c.docs if d.doc_id in ids]
                written = [d for d in bd if d.kind in ("pdf", "docx") and d.usable]
                share = sum(flags[name].get(d.doc_id, False) for d in written) / max(1, len(written))
                for v, cfg in variants.items():
                    tp, fp, npos = evaluate(bd, c.positives, emb, cfg, icfg)
                    rows.append((v, name, n, share, tp, fp, npos))
    out = ["# Small-batch boilerplate experiment", "",
           f"{len(rows)//len(variants)} random batches (sizes {sizes}, {draws} per size per corpus; corpora "+", ".join(NAMES)+"; each batch holds >=1 true pair). "
           "Per variant: wrong links (FP) summed over batches, and true pairs kept (TP of all true pairs present). Threshold 0.75.", ""]
    def table(title, sel):
        out.extend([f"## {title}", "", "| variant | batches | FP (wrong links) | TP kept | true pairs |", "|---|---|---|---|---|"])
        for v in variants:
            r = [x for x in rows if x[0] == v and sel(x)]
            out.append(f"| {v} | {len(r)} | {sum(x[5] for x in r)} | {sum(x[4] for x in r)} | {sum(x[6] for x in r)} |")
        out.append("")
    table("All batches", lambda x: True)
    table("Tiny batches (size 5-6)", lambda x: x[2] <= 6)
    table("Medium batches (size 8-12)", lambda x: 8 <= x[2] <= 12)
    table("Larger small batches (size 15-18)", lambda x: x[2] >= 15)
    table("Prompt in < 70% of written docs", lambda x: x[3] < 0.7)
    table("Prompt in >= 70% of written docs", lambda x: x[3] >= 0.7)
    Path(ROOT / "evaluation" / ("small_batch_boilerplate_TEST.md" if FINAL else "small_batch_boilerplate.md")).write_text("\n".join(out))
    print("\n".join(out))

main()
