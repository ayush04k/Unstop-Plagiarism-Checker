"""Final numbers for EVALUATION.md: pair-level confusion matrices for every corpus at the frozen settings."""
import json, logging, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); logging.disable(logging.CRITICAL)
from integrity.config import IngestConfig, MatchConfig
from integrity.embedding import Embedder
from integrity.evaluation import load_corpus, score_pairs, metrics_at, auc, margin

mc, ic = MatchConfig(), IngestConfig(); emb = Embedder(mc.embedding_model)
rows, detail = [], []
tot = dict(tp=0, fp=0, fn=0, tn=0)
for name in ("sample", "dev", "dev2", "test"):
    c = load_corpus(name); sc = score_pairs(c, emb, mc, ic); m = metrics_at(sc, c.positives, mc.similarity_threshold)
    tn = len(sc) - m.tp - m.fp - m.fn; lo, hi, gap = margin(sc, c.positives)
    role = "held-out test" if name == "test" else "tuning"
    rows.append(f"| {name} ({role}) | {len(c.docs)} | {len(sc)} | {m.tp} | {m.fp} | {m.fn} | {tn} | {m.precision:.2f} | {m.recall:.2f} | {m.f1:.2f} | {auc(sc, c.positives):.3f} | {gap:+.2f} |")
    detail.append(f"- **{name}**: recall by type " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in m.recall_by_type.items())
                  + "".join(f"; MISSED {t} {a}~{b} at {s:.2f}" for (a, b), s, t in m.missed)
                  + "".join(f"; FALSE POSITIVE {a}~{b} at {s:.2f}" for (a, b), s in m.false_positives))
    for k in tot: tot[k] += dict(tp=m.tp, fp=m.fp, fn=m.fn, tn=tn)[k]
p = tot["tp"] / max(1, tot["tp"] + tot["fp"]); r = tot["tp"] / max(1, tot["tp"] + tot["fn"])
out = ["| corpus | docs | doc pairs scored | TP | FP | FN | TN | precision | recall | F1 | AUC | score gap |", "|---|---|---|---|---|---|---|---|---|---|---|---|"] + rows
out.append(f"| **all four pooled** | | {sum(tot.values())} | {tot['tp']} | {tot['fp']} | {tot['fn']} | {tot['tn']} | {p:.2f} | {r:.2f} | {2*p*r/max(1e-9,p+r):.2f} | | |")
(ROOT / "evaluation" / "results_table.md").write_text("\n".join(out) + "\n\n" + "\n".join(detail) + "\n")
print("\n".join(out)); print("\n".join(detail))

# why was the dev partial copy missed?
c = load_corpus("dev"); import numpy as np
from integrity.boilerplate import apply_template_filter
docs = {d.doc_id: d for d in apply_template_filter(c.docs, mc, ic, embedder=emb)}
a, b = docs["sub_017.pdf"], docs["sub_028.pdf"]
print("\nMISSED PAIR", a.doc_id, len(a.chunks), "chunks;", b.doc_id, len(b.chunks), "chunks", "template words removed:", a.stats.get("template_words_removed"), b.stats.get("template_words_removed"))
va, vb = emb.encode([x.text for x in a.chunks]), emb.encode([x.text for x in b.chunks]); s = va @ vb.T
i, j = np.unravel_index(s.argmax(), s.shape); print("best", round(float(s[i, j]), 2)); print("A:", a.chunks[i].text[:350]); print("B:", b.chunks[j].text[:350])
print([x for x in c.manifest["true_pairs"] if "sub_017.pdf" in (x["a"], x["b"])])
