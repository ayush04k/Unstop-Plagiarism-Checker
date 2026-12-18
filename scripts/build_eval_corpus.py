"""Build larger evaluation corpora (dev = for tuning, test = held out) from the Wikipedia pool.

python scripts/build_eval_corpus.py --split dev
python scripts/build_eval_corpus.py --split test

WHY TWO SETS: if you choose thresholds on a set and also report accuracy on that same set, the accuracy is
flattering (overfitting). Standard practice: tune on DEV, then report ONCE on TEST, which was never used for tuning.

Document kinds (all with neutral file names so nothing leaks the answer):
  independent   - a different Wikipedia article each (many in the same business domain => hard negatives)
  exact_copy    - body copied verbatim into a new file (format may differ: PDF <-> DOCX)
  partial_copy  - 2 copied paragraphs mixed into otherwise unrelated text
  paraphrase_mild / paraphrase_strong - back-translated English->German->English (1 or 2 rounds)
  cross_modal   - a video (2 voices) reading one paragraph of a source aloud
A configurable share of the written documents repeats a shared "challenge prompt" (boilerplate).
"""
import argparse
import hashlib
import json
import random
import re
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as bd  # noqa: E402  (re-uses the PDF/DOCX/MP4 renderers)
from integrity.text_utils import split_sentences  # noqa: E402

POOL = ROOT / "evaluation_data" / "wikipedia_pool"
CACHE = ROOT / "evaluation_data" / ".cache"

PROMPTS = {
    "dev2": ("VENTURE CUP 2026 - SEMI-FINAL: BRIGHTPATH LEARNING\n"
             "Case brief: Brightpath Learning sells online revision courses to secondary-school students in five "
             "countries. Sign-ups are rising, but most students quit after the first month and acquisition costs "
             "keep climbing as competitors discount aggressively. The founders must decide where to invest next.\n"
             "Question instructions: Keep your answer within two pages. Explain why students leave, recommend one "
             "main change and two supporting steps, estimate the financial result and describe the main risks. "
             "Name every external source in a references list at the end."),
    "dev": ("INNOVATION CHALLENGE 2027 - ROUND 2: HARBOURLIGHT FOODS\n"
            "Case brief: Harbourlight Foods is a regional producer of packaged soups and sauces with factories in "
            "three countries. Sales are stable, but profit per unit has fallen for six consecutive quarters as "
            "packaging, energy and transport costs have risen faster than shelf prices. The board wants a plan "
            "that protects margins without reducing product quality.\n"
            "Question instructions: Limit your submission to two pages. Identify the main causes of the decline, "
            "recommend one primary response with two supporting actions, estimate its financial effect and explain "
            "the main risks. Cite every external source in a references list at the end of your document."),
    "test": ("STRATEGY OPEN 2028 - FINAL: NORTHSTAR MOBILITY\n"
             "Case brief: Northstar Mobility rents electric scooters and bicycles in twelve mid-sized cities. "
             "Ridership grew strongly last year, yet maintenance, battery replacement and vehicle theft now consume "
             "most of the extra revenue, and several city councils are tightening permit rules. Leadership must "
             "decide how to keep growing without eroding profit.\n"
             "Question instructions: Submissions may not exceed two pages. Diagnose the underlying problems, propose "
             "one main strategy and two supporting measures, quantify the expected benefit and set out the key "
             "risks. List every outside source you used in a references section."),
}
HEADERS = {"dev": "Innovation Challenge 2027", "test": "Strategy Open 2028", "dev2": "Venture Cup 2026"}
# split config: seed, number of base docs, relationship counts, share of written docs that repeat the prompt
SPLITS = {
    "dev": dict(seed=11, n_base=22, exact=3, partial=3, mild=3, strong=3, cross=5, header_fraction=0.85, donors=3),
    "dev2": dict(seed=53, n_base=14, exact=2, partial=2, mild=2, strong=2, cross=3, header_fraction=0.50, donors=2),   # tuning set with a LOW prompt share
    "test": dict(seed=29, n_base=14, exact=2, partial=2, mild=2, strong=2, cross=3, header_fraction=0.60, donors=2),
}
TEAMS = ["Atlas", "Birch", "Cedar", "Delta", "Echo", "Fjord", "Garnet", "Harbor", "Iris", "Juniper", "Kite", "Lotus",
         "Maple", "Nova", "Onyx", "Pine", "Quartz", "Raven", "Sage", "Tundra", "Umber", "Vale", "Willow", "Yarrow"]
_STOP_SECTIONS = {"see also", "references", "external links", "notes", "further reading", "bibliography"}


# ------------------------------------------------------------------------------ article text -> paragraphs
def load_paragraphs(path: Path):
    paragraphs, skipping = [], False
    for line in path.read_text(encoding="utf-8").split("\n\n", 1)[1].splitlines():
        line = line.strip()
        heading = re.match(r"^=+\s*(.*?)\s*=+$", line)
        if heading:
            skipping = heading.group(1).lower() in _STOP_SECTIONS
            continue
        if not skipping and len(line) >= 90 and line.endswith("."):
            paragraphs.append(line)
    return paragraphs


def compose_pages(paragraphs, min_words=300, max_words=430):
    """Take paragraphs until ~300+ words, then split into two pages of similar size."""
    chosen, total = [], 0
    for p in paragraphs:
        w = len(p.split())
        if total >= min_words or total + w > max_words:
            if total >= min_words:
                break
            continue
        chosen.append(p)
        total += w
    half = max(1, len(chosen) // 2)
    return [chosen[:half], chosen[half:]] if len(chosen) > 1 else [chosen, []]


# ------------------------------------------------------------------------------ back-translation paraphrase
class Paraphraser:
    def __init__(self):
        self._models = None
        CACHE.mkdir(parents=True, exist_ok=True)
        self._cache_file = CACHE / "paraphrases.json"
        self._cache = json.loads(self._cache_file.read_text()) if self._cache_file.exists() else {}

    def _load(self):
        if self._models is None:
            from transformers import MarianMTModel, MarianTokenizer
            self._models = {}
            for key, name in (("en-de", "Helsinki-NLP/opus-mt-en-de"), ("de-en", "Helsinki-NLP/opus-mt-de-en")):
                self._models[key] = (MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).eval())

    def _translate(self, key, texts):
        import torch
        tok, model = self._models[key]
        batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            out = model.generate(**batch, num_beams=2, max_new_tokens=256)
        return tok.batch_decode(out, skip_special_tokens=True)

    def paraphrase_paragraph(self, text: str, rounds: int) -> str:
        key = hashlib.sha1(f"{rounds}|{text}".encode()).hexdigest()
        if key in self._cache:
            return self._cache[key]
        self._load()
        sentences = split_sentences(text)
        for _ in range(rounds):
            sentences = self._translate("de-en", self._translate("en-de", sentences))
        result = " ".join(s.strip() for s in sentences)
        self._cache[key] = result
        self._cache_file.write_text(json.dumps(self._cache))
        return result


# ------------------------------------------------------------------------------ builder
def spoken_excerpt(paragraph: str, max_words=85):
    out, n = [], 0
    for s in split_sentences(paragraph):
        w = len(s.split())
        if n + w > max_words and n >= 45:
            break
        out.append(s)
        n += w
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, required=True)
    args = ap.parse_args()
    cfg = SPLITS[args.split]
    rng = random.Random(cfg["seed"])
    out_dir = ROOT / "evaluation_data" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        old.unlink()

    # disjoint article pools per split, decided by a fixed order so dev and test never share an article
    all_articles = sorted(POOL.glob("*.txt"))
    random.Random(1234).shuffle(all_articles)
    start = cfg_total("dev") if args.split == "test" else 0   # dev and dev2 (both tuning sets) share articles; test never does
    needed = cfg["n_base"] + cfg["donors"]
    articles = all_articles[start:start + needed]
    base, donors = articles[:cfg["n_base"]], articles[cfg["n_base"]:]
    assert len(base) == cfg["n_base"] and len(donors) == cfg["donors"], "not enough pool articles"

    prompt, header_label = PROMPTS[args.split], HEADERS[args.split]
    voices = {"us": bd.ensure_voice()}
    from piper import PiperVoice
    voices["gb"] = PiperVoice.load(str(bd.VOICE_DIR / "en_GB-alan-medium.onnx"))
    para = Paraphraser()

    docs, pairs, counter = {}, [], [0]
    team_pool = TEAMS[:]
    rng.shuffle(team_pool)

    def new_name(ext):
        counter[0] += 1
        return f"sub_{counter[0]:03d}.{ext}"

    def write_written(pages, relation, **meta):
        ext = rng.choice(["pdf", "docx"])
        name = new_name(ext)
        with_prompt = rng.random() < cfg["header_fraction"]
        team = f"Team {team_pool[(counter[0]) % len(team_pool)]}"
        (bd.render_pdf if ext == "pdf" else bd.render_docx)(out_dir / name, team, pages, with_prompt, prompt, header_label)
        docs[name] = dict(kind=ext, relation=relation, has_prompt_header=with_prompt,
                          labels=["boilerplate_header"] if with_prompt else [], **meta)
        return name

    # 1) independent base documents
    base_info = []
    for art in base:
        pages = compose_pages(load_paragraphs(art))
        name = write_written(pages, "independent", article=art.stem)
        base_info.append((name, pages))

    # 2) derived documents; each source is used at most once, so there are no "families" to reason about
    order = list(range(len(base_info)))
    rng.shuffle(order)
    cursor = iter(order)

    for _ in range(cfg["exact"]):
        src_name, pages = base_info[next(cursor)]
        dst = write_written(pages, "exact_copy", derived_from=src_name)
        pairs.append(dict(a=src_name, b=dst, type="exact_copy", expected_match=True))

    for donor in donors[:cfg["partial"]]:
        src_name, pages = base_info[next(cursor)]
        copied = (pages[1] or pages[0])[:2]
        donor_paras = load_paragraphs(donor)
        own = compose_pages(donor_paras, min_words=140, max_words=220)
        mixed = [own[0] + copied[:1], copied[1:] + own[1]]
        dst = write_written(mixed, "partial_copy", derived_from=src_name, copied_words=sum(len(c.split()) for c in copied))
        pairs.append(dict(a=src_name, b=dst, type="partial_copy", expected_match=True))

    for rounds, label, count in ((1, "paraphrase_mild", cfg["mild"]), (2, "paraphrase_strong", cfg["strong"])):
        for _ in range(count):
            src_name, pages = base_info[next(cursor)]
            reworded = [[para.paraphrase_paragraph(p, rounds) for p in page] for page in pages]
            dst = write_written(reworded, label, derived_from=src_name)
            pairs.append(dict(a=src_name, b=dst, type=label, expected_match=True))

    for i in range(cfg["cross"]):
        src_name, pages = base_info[next(cursor)]
        page_idx = 1 if pages[1] else 0
        candidates = [p for p in pages[page_idx] if len(p.split()) >= 50] or pages[page_idx]
        text = spoken_excerpt(rng.choice(candidates))
        name = new_name("mp4")
        voice_key = "us" if i % 2 == 0 else "gb"
        bd.render_mp4(out_dir / name, text, voices[voice_key], lead_silence_ms=rng.choice([0, 800, 1500]))
        docs[name] = dict(kind="mp4", relation="cross_modal", derived_from=src_name, voice=voice_key,
                          source_page=page_idx + 1, labels=[], spoken_words=len(text.split()))
        pairs.append(dict(a=src_name, b=name, type="cross_modal", expected_match=True))

    written = [d for d in docs.values() if d["kind"] != "mp4"]
    manifest = dict(
        description=f"Generated {args.split} evaluation corpus (see scripts/build_eval_corpus.py). Text: Wikipedia, CC BY-SA 4.0.",
        split=args.split, seed=cfg["seed"], config=cfg,
        actual_prompt_fraction_of_written_docs=round(sum(d["has_prompt_header"] for d in written) / len(written), 3),
        documents=docs, true_pairs=pairs,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{args.split}: {len(docs)} documents, {len(pairs)} positive pairs, "
          f"prompt in {manifest['actual_prompt_fraction_of_written_docs']:.0%} of written docs")


def cfg_total(split):
    return SPLITS[split]["n_base"] + SPLITS[split]["donors"]


if __name__ == "__main__":
    main()
