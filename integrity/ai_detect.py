"""AI-generation estimator.

Idea: language models write predictable text. We let a small LM (distilgpt2) read a passage and measure how
surprised it is by each word, then feed 9 summary numbers to a logistic regression trained on human-vs-ChatGPT
text. The output is a probability, NOT a verdict: it is a noisy signal, weakest on short, edited or newer-model text.
"""
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import AIConfig
from .error_tracking import RECOVERED, track_exception
from .models import ExtractedDocument

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ["mean_logprob", "std_logprob", "frac_top1", "frac_top10", "frac_rank_100plus",
            "sentence_logprob_std", "type_token_ratio", "mean_sentence_len", "std_sentence_len"]


class LM:
    """Lazy wrapper around a causal LM: returns per-token log-probabilities and ranks."""

    def __init__(self, name: str, max_tokens: int):
        self.name, self.max_tokens = name, max_tokens
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._torch = torch
            self._tok = AutoTokenizer.from_pretrained(self.name)
            self._model = AutoModelForCausalLM.from_pretrained(self.name).eval()

    def score(self, text: str):
        self._load()
        torch = self._torch
        ids = self._tok(text, return_tensors="pt", truncation=True, max_length=self.max_tokens)["input_ids"]
        bos = torch.tensor([[self._tok.bos_token_id]])
        full = torch.cat([bos, ids], dim=1)
        with torch.no_grad():
            logits = self._model(full).logits[0, :-1]
        logp = torch.log_softmax(logits, dim=-1)
        target = ids[0]
        tok_logp = logp[torch.arange(len(target)), target]
        ranks = (logp > tok_logp.unsqueeze(1)).sum(dim=1)
        return tok_logp.numpy(), ranks.numpy(), [self._tok.decode(t) for t in target]


def extract_features(lm: LM, text: str) -> np.ndarray:
    lp, ranks, _ = lm.score(text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 3]
    sent_lens = np.array([len(s.split()) for s in sentences] or [0], dtype=float)
    # per-sentence mean log-prob ("burstiness"): humans alternate predictable and surprising sentences
    sent_lp = []
    for s in sentences[:12]:
        l, _, _ = lm.score(s)
        if len(l):
            sent_lp.append(float(np.mean(l)))
    words = re.findall(r"[A-Za-z']+", text.lower())
    return np.array([
        lp.mean(), lp.std(), (ranks == 0).mean(), (ranks < 10).mean(), (ranks >= 100).mean(),
        np.std(sent_lp) if len(sent_lp) > 1 else 0.0,
        len(set(words)) / max(1, len(words)), sent_lens.mean(), sent_lens.std(),
    ], dtype=float)


@dataclass
class AIResult:
    doc_id: str
    probability: float = 0.0
    reliable: bool = False
    note: str = ""
    window_probabilities: List[float] = field(default_factory=list)
    flagged_windows: List[dict] = field(default_factory=list)


class AIEstimator:
    def __init__(self, cfg: Optional[AIConfig] = None):
        self.cfg = cfg or AIConfig()
        self.lm = LM(self.cfg.lm_name, self.cfg.max_tokens)
        self.weights = None
        path = ROOT / self.cfg.weights_file
        try:
            self.weights = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            track_exception("ai.load_weights", e, RECOVERED, note="AI estimate disabled until scripts/train_ai_detector.py is run")

    def window_probability(self, text: str) -> float:
        x = (extract_features(self.lm, text) - np.array(self.weights["mean"])) / np.array(self.weights["std"])
        z = float(np.dot(x, self.weights["coef"]) + self.weights["intercept"])
        return 1.0 / (1.0 + math.exp(-z))

    def windows(self, doc: ExtractedDocument) -> List[dict]:
        """Group consecutive chunks of a document into ~window_words windows (never crossing documents)."""
        out, cur, words = [], [], 0
        for c in doc.chunks:
            cur.append(c)
            words += c.n_words
            if words >= self.cfg.window_words:
                out.append({"text": " ".join(x.text for x in cur), "label": cur[0].location_label(), "chunks": [x.chunk_id for x in cur]})
                cur, words = [], 0
        if cur and (words >= self.cfg.min_words or not out):
            out.append({"text": " ".join(x.text for x in cur), "label": cur[0].location_label(), "chunks": [x.chunk_id for x in cur]})
        return out

    def estimate(self, docs: List[ExtractedDocument]) -> Dict[str, AIResult]:
        results = {d.doc_id: AIResult(d.doc_id) for d in docs}
        if self.weights is None:
            for r in results.values():
                r.note = "AI estimator not calibrated (weights file missing)"
            return results
        for d in docs:
            r = results[d.doc_id]
            try:
                if not d.usable:
                    r.note = "no usable text"
                    continue
                total = sum(c.n_words for c in d.chunks)
                if total < self.cfg.min_words:
                    r.note = f"only {total} words: too short for a reliable AI estimate"
                    continue
                wins = self.windows(d)
                probs = [self.window_probability(w["text"]) for w in wins]
                r.window_probabilities = [round(p, 3) for p in probs]
                r.probability = round(float(np.mean(probs)), 3)
                r.reliable = total >= 2 * self.cfg.window_words * 0.5
                r.flagged_windows = [{"location": w["label"], "probability": round(p, 3), "excerpt": w["text"][:160]}
                                     for w, p in zip(wins, probs) if p >= 0.5]
                if not r.reliable:
                    r.note = f"{total} words: single short window, treat as weak evidence"
            except Exception as e:               # one bad document must not stop the batch
                track_exception("ai.estimate", e, "unexpected", d.doc_id)
                r.note = f"estimator error: {type(e).__name__}"
        return results
