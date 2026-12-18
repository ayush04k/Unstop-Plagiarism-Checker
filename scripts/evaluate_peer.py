"""Pair-level evaluation of peer similarity. Dev/sample for tuning; `--final` runs the held-out test split once."""
import argparse, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.disable(logging.CRITICAL)
from integrity.config import IngestConfig, MatchConfig
from integrity.embedding import Embedder
from integrity.evaluation import load_corpus, score_pairs, metrics_at, margin, auc

def report(name, mc, ic, emb):
    c = load_corpus(name); sc = score_pairs(c, emb, mc, ic)
    m = metrics_at(sc, c.positives, mc.similarity_threshold); lo, hi, gap = margin(sc, c.positives)
    out = [f"## {name}  (threshold {mc.similarity_threshold}, template fraction {mc.template_min_fraction})",
           f"- documents {len(c.docs)}, scored pairs {len(sc)}, true pairs {len(c.positives)}",
           f"- TP {m.tp}  FP {m.fp}  FN {m.fn}  precision {m.precision:.2f}  recall {m.recall:.2f}  F1 {m.f1:.2f}",
           f"- AUC {auc(sc, c.positives):.3f}; lowest true pair {lo:.2f}, highest innocent pair {hi:.2f}, gap {gap:+.2f}",
           "- recall by type: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in m.recall_by_type.items())]
    out += [f"- FALSE POSITIVE {a} ~ {b}: {s:.2f}" for (a, b), s in m.false_positives]
    out += [f"- MISSED ({t}) {a} ~ {b}: {s:.2f}" for (a, b), s, t in m.missed]
    return "\n".join(out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true"); a = ap.parse_args()
    mc, ic = MatchConfig(), IngestConfig(); emb = Embedder(mc.embedding_model)
    text = "# Peer-similarity evaluation\n\n" + "\n\n".join(report(n, mc, ic, emb) for n in ("sample", "dev"))
    if a.final:
        text += "\n\n### HELD-OUT TEST (run once, after settings were frozen on sample+dev)\n\n" + report("test", mc, ic, emb)
    Path("evaluation").mkdir(exist_ok=True)
    Path("evaluation/peer_eval_final.md" if a.final else "evaluation/peer_eval_dev.md").write_text(text + "\n")
    print(text)
