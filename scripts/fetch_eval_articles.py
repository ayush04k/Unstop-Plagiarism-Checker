"""Download a pool of Wikipedia articles used to build the larger dev/test evaluation corpora.

python scripts/fetch_eval_articles.py      # resumable: skips articles already saved

Articles are deliberately a MIX: many in the same business/operations domain (so independent documents are
topically similar = hard negatives, like real answers to one case) plus unrelated topics (easy negatives).
Text is CC BY-SA 4.0; attribution list is written to evaluation_data/wikipedia_pool/SOURCES.md.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_wikipedia_kb as wk  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "evaluation_data" / "wikipedia_pool"

TITLES = [
    # business / operations / logistics: same domain => hard negatives
    "Logistics", "Warehouse", "Kanban", "Six Sigma", "Total quality management", "Procurement",
    "Demand forecasting", "Economies of scale", "Assembly line", "Intermodal container", "Freight transport",
    "Quality control", "Operations management", "Enterprise resource planning", "Customer relationship management",
    "Price elasticity of demand", "Marketing mix", "Market segmentation", "Competitive advantage",
    "Strategic management", "SWOT analysis", "Porter's five forces analysis", "Balanced scorecard",
    "Corporate social responsibility", "E-commerce", "Franchising",
    # unrelated topics: easy negatives
    "Photosynthesis", "Plate tectonics", "Volcano", "Coffee", "Solar power", "Wind power", "Electric car",
    "Telescope", "Printing press", "Antibiotic", "Glacier", "Chess", "Jazz", "Marathon", "Renaissance",
    "Honey bee", "Coral reef", "Mount Everest", "Bridge", "Tea",
]


def main():
    POOL.mkdir(parents=True, exist_ok=True)
    rows = []
    for title in TITLES:
        slug = title.lower().replace(" ", "_").replace("'", "")
        path = POOL / f"{slug}.txt"
        if path.exists():
            rows.append((title, path.read_text(encoding="utf-8").splitlines()[1]))
            continue
        try:
            art = wk.fetch(title)
        except Exception as exc:               # report and continue; the generator uses whatever was fetched
            print(f"FAILED {title}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        text = art["text"][:9000].rsplit("\n", 1)[0]
        source_line = f"Source: {art['url']} (revision {art['revision_id']}). Wikipedia, CC BY-SA 4.0."
        path.write_text(f"{art['title']}\n{source_line}\n\n{text}\n", encoding="utf-8")
        rows.append((art["title"], source_line))
        print(f"ok  {art['title']:34} {len(text):5} chars", flush=True)
        time.sleep(2)
    (POOL / "SOURCES.md").write_text(
        "# Evaluation article pool (Wikipedia, CC BY-SA 4.0)\n\n" + "\n".join(f"- **{t}** - {s}" for t, s in rows) + "\n",
        encoding="utf-8")
    print(f"{len(rows)} articles in pool")


if __name__ == "__main__":
    main()
