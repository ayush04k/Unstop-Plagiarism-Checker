"""Download Wikipedia article snapshots into reference_kb/wikipedia/ (the OFFLINE fallback library).

Run once:  python scripts/fetch_wikipedia_kb.py
The snapshots are committed to the repo, so graders do not need internet to reproduce results.

Licence: Wikipedia text is CC BY-SA 4.0. Each snapshot records its title, URL, revision id and retrieval
date, and reference_kb/SOURCES.md is generated for attribution.
"""
import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reference_kb" / "wikipedia"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "IntegrityEngineAssessment/0.1 (educational plagiarism-detection prototype)"
MAX_CHARS = 12000   # keep the repo small; the lead + first sections are enough for matching

TITLES = [
    "Vertical integration", "Just-in-time manufacturing", "Bicycle", "Supply chain management",
    "Inventory", "Urban agriculture", "Community gardening", "Outsourcing", "Bullwhip effect",
]


def fetch(title: str) -> dict:
    params = {
        "action": "query", "format": "json", "redirects": 1, "titles": title,
        "prop": "extracts|info|revisions", "explaintext": 1, "inprop": "url", "rvprop": "ids",
    }
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": USER_AGENT})
    for attempt in range(1, 7):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 6:
                raise
            # Rate limited: obey the server's Retry-After (seconds), with a small safety margin.
            wait = int(exc.headers.get("Retry-After", "10")) + 2
            print(f"  429 for '{title}', waiting {wait}s (attempt {attempt}/6)", file=sys.stderr)
            time.sleep(wait)
    page = next(iter(data["query"]["pages"].values()))
    return {
        "title": page["title"], "url": page["fullurl"], "page_id": page["pageid"],
        "revision_id": page["revisions"][0]["revid"], "text": page["extract"].strip(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    rows = []
    for title in TITLES:
        try:
            art = fetch(title)
        except Exception as exc:   # report and continue: partial snapshots are still useful
            print(f"FAILED {title}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        text = art["text"][:MAX_CHARS].rsplit("\n", 1)[0]       # cut on a line boundary
        slug = art["title"].lower().replace(" ", "_")
        header = (f"{art['title']}\nSource: {art['url']} (revision {art['revision_id']}, retrieved {today}). "
                  f"Text from Wikipedia, licensed CC BY-SA 4.0.\n\n")
        (OUT / f"{slug}.txt").write_text(header + text + "\n", encoding="utf-8")
        rows.append((art["title"], art["url"], art["revision_id"], len(text)))
        print(f"ok  {art['title']:28} {len(text):6} chars")
        time.sleep(3)   # be polite: spread requests out

    lines = ["# Reference knowledge base: sources and licences\n",
             "`wikipedia/` snapshots are text from Wikipedia, licensed under "
             "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retrieved "
             f"{today} through the public MediaWiki API; truncated to {MAX_CHARS} characters.\n",
             "| Article | URL | Revision |", "|---|---|---|"]
    lines += [f"| {t} | {u} | {r} |" for t, u, r, _ in rows]
    lines += ["", "The three `.txt` files at the top level of `reference_kb/` are original synthetic articles "
              "written for this project (no licence restrictions)."]
    (ROOT / "reference_kb" / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
