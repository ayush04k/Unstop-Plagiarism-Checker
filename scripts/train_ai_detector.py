"""Fit the logistic regression on the TRAIN split of evaluation_data/ai_text/samples.jsonl, then evaluate once on
the held-out TEST split plus two out-of-domain checks. Writes integrity/ai_weights.json and evaluation/ai_detector.md."""
import json, logging, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); logging.disable(logging.CRITICAL)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix
from integrity.ai_detect import LM, extract_features, FEATURES
from integrity.config import AIConfig

cfg = AIConfig(); lm = LM(cfg.lm_name, cfg.max_tokens)
cache = ROOT / ".cache" / "ai_features.npz"
rows = [json.loads(l) for l in open(ROOT / "evaluation_data/ai_text/samples.jsonl")]
if cache.exists():
    X = np.load(cache)["X"]
else:
    X = np.array([extract_features(lm, r["text"]) for r in rows]); cache.parent.mkdir(exist_ok=True); np.savez(cache, X=X)
y = np.array([r["label"] for r in rows]); split = np.array([r["split"] for r in rows])
tr, te = split == "train", split == "test"
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
clf = LogisticRegression(C=1.0, max_iter=1000).fit((X[tr] - mu) / sd, y[tr])
(ROOT / cfg.weights_file).write_text(json.dumps({"features": FEATURES, "mean": mu.tolist(), "std": sd.tolist(),
    "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "lm": cfg.lm_name, "trained_on": "HC3 wiki_csai+finance, train split"}, indent=1))

def evaluate(mask, label):
    p = clf.predict_proba((X[mask] - mu) / sd)[:, 1]; t = y[mask]
    cm = confusion_matrix(t, p >= 0.5)
    tn, fp, fn, tp = cm.ravel()
    return (f"**{label}** (n={mask.sum()}): AUC {roc_auc_score(t, p):.3f}, accuracy {(tn+tp)/mask.sum():.3f}, "
            f"human flagged as AI (FP) {fp}/{tn+fp}, AI missed (FN) {fn}/{fn+tp}", p, t)
out = ["# AI-generation estimator evaluation", "",
       f"Model: {cfg.lm_name} features ({len(FEATURES)}) + logistic regression. Train {tr.sum()} samples, held-out test {te.sum()} (split by question).", ""]
line, p_te, t_te = evaluate(te, "Held-out test"); out.append("- " + line)
out.append("- coefficients (standardised): " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(FEATURES, clf.coef_[0])))
for src in ("wiki_csai", "finance"):
    m = te & np.array([r["src"] == src for r in rows])
    out.append("- " + evaluate(m, f"test subset {src}")[0])
for thr in (0.3, 0.5, 0.7, 0.9):
    pred = p_te >= thr
    out.append(f"- threshold {thr}: precision {(pred & (t_te==1)).sum()/max(1,pred.sum()):.2f}, recall {(pred & (t_te==1)).sum()/(t_te==1).sum():.2f}, human flagged {(pred & (t_te==0)).sum()}/{(t_te==0).sum()}")
# out-of-domain check 1: Wikipedia pool articles (human, encyclopedic) in 180-word windows
pool = sorted((ROOT / "evaluation_data/wikipedia_pool").glob("*.txt"))
wins = []
for f in pool:
    body = " ".join(f.read_text().split("\n\n", 1)[-1].split()[:2000]).split(" ")
    for i in range(0, min(len(body), 1800) - 180, 360):
        wins.append(" ".join(body[i:i + 180]))
Xw = np.array([extract_features(lm, w) for w in wins]); pw = clf.predict_proba((Xw - mu) / sd)[:, 1]
out += ["", f"Out-of-domain check A, Wikipedia windows (all human): {len(wins)} windows, mean P(AI) {pw.mean():.3f}, flagged >=0.5: {(pw>=0.5).sum()} ({100*(pw>=0.5).mean():.1f}%)"]
(ROOT / "evaluation").mkdir(exist_ok=True); (ROOT / "evaluation/ai_detector.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
