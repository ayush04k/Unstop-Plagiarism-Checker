"""Sample a small, balanced human-vs-ChatGPT calibration set from HC3 (Hello-SimpleAI/HC3, CC BY-SA 4.0).

Raw files (.raw/, ~15 MB) are downloaded by the README commands and are not committed; the sampled subset is.
Split is by QUESTION, so the human and AI answers to one question never land on both sides (no leakage).
"""
import json, random
from pathlib import Path
OUT = Path(__file__).resolve().parent.parent / "evaluation_data" / "ai_text"
RAW = OUT / ".raw"
WORDS = 180                       # every sample is cut to its first 180 words (the window size the detector scores)
rng = random.Random(0)
rows = []
for name, n_q in (("wiki_csai", 260), ("finance", 260)):
    qs = [json.loads(l) for l in open(RAW / f"{name}.jsonl")]
    qs = [q for q in qs if q["human_answers"] and q["chatgpt_answers"]
          and len(q["human_answers"][0].split()) >= WORDS and len(q["chatgpt_answers"][0].split()) >= WORDS]
    rng.shuffle(qs)
    for k, q in enumerate(qs[:n_q]):
        qid = f"{name}-{k}"
        rows.append({"qid": qid, "label": 0, "text": " ".join(q["human_answers"][0].split()[:WORDS]), "src": name})
        rows.append({"qid": qid, "label": 1, "text": " ".join(q["chatgpt_answers"][0].split()[:WORDS]), "src": name})
qids = sorted({r["qid"] for r in rows}); rng.shuffle(qids)
test_q = set(qids[: len(qids) // 3])
for r in rows:
    r["split"] = "test" if r["qid"] in test_q else "train"
with open(OUT / "samples.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "samples;", sum(r["split"] == "train" for r in rows), "train,", sum(r["split"] == "test" for r in rows), "test")
