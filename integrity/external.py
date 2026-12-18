"""External-similarity engine: does this submission copy something published outside the batch?

Reference text comes from two places, searched together:
  1. OFFLINE library  (reference_kb/): always searched, so results are reproducible without internet.
  2. ONLINE free APIs (Wikipedia, arXiv, OpenAlex; no keys, no payment): searched with a few keyword queries per
     document. Any failure (no network, HTTP error, rate limit, bad JSON) is recorded in the exception ledger as
     RECOVERED and the run continues with whatever is left. Nothing here ever raises.

Matching is the same idea as peer matching: embed reference passages, and a document chunk is "externally matched"
when its best cosine >= threshold. external % = matched words / scored words of that document.
"""
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from .chunking import chunk_units
from .config import ExternalConfig, IngestConfig
from .embedding import Embedder
from .error_tracking import RECOVERED, track_exception
from .models import Chunk, ExtractedDocument, Unit
from .text_utils import split_sentences

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "IntegrityEngineAssessment/0.1 (educational plagiarism-detection prototype)"

_STOP = set("""about above after again against because before being below between both cannot could does doing down during
each from further have having here herself himself into itself more most other ought over same should some such than that
their theirs them themselves then there these they this those through under until very were what when where which while
whom with would your yours yourself yourselves also however therefore thus while within without across among""".split())


class SourceError(Exception):
    """An online source could not be used (network, HTTP status, malformed reply)."""


@dataclass
class Passage:
    source: str            # "wikipedia" | "arxiv" | "openalex" | "local_kb"
    title: str
    url: str
    text: str


@dataclass
class ExternalMatch:
    chunk_id: str
    location: str
    score: float
    source: str
    title: str
    url: str
    matched_text: str      # the document's chunk
    reference_text: str    # the closest reference passage


@dataclass
class DocExternalResult:
    doc_id: str
    external_similarity_percentage: float = 0.0
    matches: List[ExternalMatch] = field(default_factory=list)
    scored_words: int = 0
    sources_used: List[str] = field(default_factory=list)
    online_failures: List[str] = field(default_factory=list)


# ----------------------------------------------------------------------------------------------------- HTTP
class Http:
    """Polite HTTP GET: user agent, timeout, retries with back-off, Retry-After, per-host minimum interval, cache."""

    def __init__(self, cfg: ExternalConfig):
        self.cfg = cfg
        self._last: Dict[str, float] = {}
        self.cache_dir = Path(cfg.cache_dir) if cfg.cache_dir else None
        if self.cache_dir:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.cache_dir = None

    def get(self, url: str) -> bytes:
        key = hashlib.sha256(url.encode()).hexdigest()[:24]
        if self.cache_dir and (self.cache_dir / key).exists():
            return (self.cache_dir / key).read_bytes()
        host = urllib.parse.urlparse(url).netloc
        last_err: Optional[Exception] = None
        for attempt in range(1, self.cfg.retries + 1):
            wait = self.cfg.min_interval_s.get(host, self.cfg.default_interval_s) - (time.time() - self._last.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.time()
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                    body = resp.read()
                if self.cache_dir:
                    try:
                        (self.cache_dir / key).write_bytes(body)
                    except OSError:
                        pass
                return body
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 503):
                    retry_after = e.headers.get("Retry-After", "")
                    time.sleep(min(float(retry_after) if retry_after.isdigit() else 2 * attempt, self.cfg.max_backoff_s))
                elif 400 <= e.code < 500:
                    break                          # our request is wrong; retrying will not help
                else:
                    time.sleep(attempt)
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last_err = e
                time.sleep(attempt)
        raise SourceError(f"{host}: {type(last_err).__name__}: {last_err}")


# --------------------------------------------------------------------------------------------------- sources
class OnlineSource:
    name = "online"

    def __init__(self, http: Http, cfg: ExternalConfig):
        self.http, self.cfg = http, cfg

    def search(self, query: str) -> List[Passage]:            # pragma: no cover - interface
        raise NotImplementedError

    def _json(self, url: str) -> dict:
        try:
            return json.loads(self.http.get(url))
        except json.JSONDecodeError as e:
            raise SourceError(f"{self.name}: malformed JSON ({e})")


class WikipediaSource(OnlineSource):
    name = "wikipedia"
    API = "https://en.wikipedia.org/w/api.php"

    def search(self, query: str) -> List[Passage]:
        q = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": query, "format": "json",
                                    "srlimit": self.cfg.hits_per_query, "srprop": ""})
        hits = self._json(f"{self.API}?{q}").get("query", {}).get("search", [])
        out = []
        for hit in hits[: self.cfg.hits_per_query]:
            title = hit.get("title", "")
            q2 = urllib.parse.urlencode({"action": "query", "format": "json", "titles": title, "prop": "extracts",
                                         "explaintext": 1, "redirects": 1})
            pages = self._json(f"{self.API}?{q2}").get("query", {}).get("pages", {})
            for page in pages.values():
                text = page.get("extract") or ""
                if text:
                    words = text.split()
                    out.append(Passage(self.name, title, "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                                       " ".join(words[: self.cfg.max_words_per_page])))
        return out


class ArxivSource(OnlineSource):
    name = "arxiv"
    API = "https://export.arxiv.org/api/query"

    def search(self, query: str) -> List[Passage]:
        q = urllib.parse.urlencode({"search_query": "all:" + query, "max_results": self.cfg.hits_per_query})
        try:
            root = ET.fromstring(self.http.get(f"{self.API}?{q}"))
        except ET.ParseError as e:
            raise SourceError(f"arxiv: malformed XML ({e})")
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out = []
        for entry in root.findall("a:entry", ns):
            title = " ".join((entry.findtext("a:title", "", ns) or "").split())
            summary = " ".join((entry.findtext("a:summary", "", ns) or "").split())
            if summary:
                out.append(Passage(self.name, title, entry.findtext("a:id", "", ns) or "", f"{title}. {summary}"))
        return out


class OpenAlexSource(OnlineSource):
    name = "openalex"
    API = "https://api.openalex.org/works"

    def search(self, query: str) -> List[Passage]:
        q = urllib.parse.urlencode({"search": query, "per-page": self.cfg.hits_per_query,
                                    "select": "title,doi,id,abstract_inverted_index"})
        out = []
        for work in self._json(f"{self.API}?{q}").get("results", []):
            inv = work.get("abstract_inverted_index") or {}
            if not inv:
                continue
            slots = {pos: word for word, positions in inv.items() for pos in positions}
            abstract = " ".join(slots[i] for i in sorted(slots))
            title = work.get("title") or ""
            out.append(Passage(self.name, title, work.get("doi") or work.get("id") or "", f"{title}. {abstract}"))
        return out


ONLINE_SOURCES = {"wikipedia": WikipediaSource, "arxiv": ArxivSource, "openalex": OpenAlexSource}


def load_local_kb(kb_dir: Path) -> List[Passage]:
    """Read every .txt under reference_kb/. Line 1 = title; an optional 'Source: <url> ...' line follows."""
    out: List[Passage] = []
    for path in sorted(Path(kb_dir).rglob("*.txt")):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            track_exception("external.local_kb", e, RECOVERED, note=str(path))
            continue
        if not lines:
            continue
        title = lines[0].replace("(synthetic reference article)", "").strip()
        url = ""
        body_start = 1
        if len(lines) > 1 and lines[1].startswith("Source:"):
            m = re.search(r"https?://\S+", lines[1])
            url = m.group(0) if m else ""
            body_start = 2
        kind = "local_kb"
        out.append(Passage(kind, title, url or f"reference_kb/{path.name}", "\n".join(lines[body_start:]).strip()))
    return out


# ------------------------------------------------------------------------------------------------- engine
def make_query(text: str, n_words: int) -> str:
    """Pick the most distinctive-looking words of a chunk (long, not a stop word) for a keyword search."""
    seen, words = set(), []
    for w in re.findall(r"[A-Za-z][A-Za-z\-]{4,}", text):
        lw = w.lower()
        if lw not in _STOP and lw not in seen:
            seen.add(lw)
            words.append(lw)
    words.sort(key=len, reverse=True)
    return " ".join(words[:n_words])


def passages_to_chunks(passages: List[Passage], ing_cfg: IngestConfig) -> (List[Chunk], List[Passage]):
    chunks, owners = [], []
    for i, p in enumerate(passages):
        units = []
        for s in split_sentences(p.text):
            w = s.split()
            for k in range(0, len(w), 60):               # tables / lists have no full stops: cut at 60 words so nothing is truncated
                piece = " ".join(w[k:k + 60])
                if piece:
                    units.append(Unit(text=piece))
        for c in chunk_units(f"ref{i}", "reference", units, ing_cfg):
            chunks.append(c)
            owners.append(p)
    return chunks, owners


class ExternalEngine:
    def __init__(self, cfg: ExternalConfig, ing_cfg: IngestConfig, embedder: Embedder,
                 online_sources: Optional[List[OnlineSource]] = None, kb_dir: Optional[Path] = None):
        self.cfg, self.ing_cfg, self.embedder = cfg, ing_cfg, embedder
        self.http = Http(cfg)
        if online_sources is not None:
            self.online = online_sources
        elif cfg.online:
            self.online = [ONLINE_SOURCES[n](self.http, cfg) for n in cfg.sources if n in ONLINE_SOURCES]
        else:
            self.online = []
        self.kb_dir = Path(kb_dir) if kb_dir else ROOT / "reference_kb"
        self.status: Dict[str, str] = {}      # source name -> "ok" | "failed: ..." | "disabled"
        self._t0 = time.monotonic()
        self._budget_noted = False

    def _gather_online(self, doc: ExtractedDocument, result: DocExternalResult) -> List[Passage]:
        passages: Dict[str, Passage] = {}
        if time.monotonic() - self._t0 > self.cfg.max_online_seconds:
            if not self._budget_noted:
                self._budget_noted = True
                track_exception("external.online.budget", TimeoutError(
                    f"online search budget of {self.cfg.max_online_seconds:.0f}s used up"), RECOVERED, doc.doc_id,
                    note="remaining documents are checked against the offline library only")
            result.online_failures.append("online time budget exhausted; offline library only")
            return []
        step = max(1, len(doc.chunks) // max(1, self.cfg.queries_per_doc))
        probes = doc.chunks[::step][: self.cfg.queries_per_doc]
        for src in self.online:
            if self.status.get(src.name, "").startswith("failed") and self.cfg.stop_source_after_failure:
                continue                      # source is down: do not hammer it for every document
            ok = False
            for chunk in probes:
                for n_words in self.cfg.query_word_counts:
                    q = make_query(chunk.text, n_words)
                    if not q:
                        continue
                    try:
                        found = src.search(q)
                        ok = True
                    except Exception as e:      # broad on purpose: a flaky source must never stop the run
                        track_exception(f"external.online.{src.name}", e, RECOVERED, doc.doc_id,
                                        note="falling back to remaining sources / offline library")
                        result.online_failures.append(f"{src.name}: {type(e).__name__}: {e}")
                        self.status[src.name] = f"failed: {type(e).__name__}"
                        found = None
                    if found is None:
                        break
                    for p in found:
                        passages.setdefault(p.url or p.title, p)
                    if found:
                        break                  # got hits with the specific query; no need for the looser one
                if self.status.get(src.name, "").startswith("failed"):
                    break
            if ok and not self.status.get(src.name, "").startswith("failed"):
                self.status[src.name] = "ok"
                result.sources_used.append(src.name)
        return list(passages.values())

    def analyze(self, docs: List[ExtractedDocument]) -> Dict[str, DocExternalResult]:
        self._t0 = time.monotonic()
        results: Dict[str, DocExternalResult] = {d.doc_id: DocExternalResult(d.doc_id) for d in docs}
        usable = [d for d in docs if d.usable]
        if not usable:
            return results
        kb = load_local_kb(self.kb_dir)
        for d in usable:
            results[d.doc_id].scored_words = sum(c.n_words for c in d.chunks)
            if kb:
                results[d.doc_id].sources_used.append("local_kb")
        if not self.online:
            self.status = {n: "disabled" for n in self.cfg.sources}
        try:
            doc_chunks = [c for d in usable for c in d.chunks]
            doc_vecs = self.embedder.encode([c.text for c in doc_chunks])
            owner_doc = {c.chunk_id: c.doc_id for c in doc_chunks}
            best: Dict[str, tuple] = {}                        # chunk_id -> (score, passage, reference chunk text)

            def compare(passages: List[Passage]):
                ref_chunks, owners = passages_to_chunks(passages, self.ing_cfg)
                if not ref_chunks:
                    return
                sims = doc_vecs @ self.embedder.encode([c.text for c in ref_chunks]).T
                for i, c in enumerate(doc_chunks):
                    j = int(np.argmax(sims[i]))
                    s = float(sims[i, j])
                    if s > best.get(c.chunk_id, (-1,))[0]:
                        best[c.chunk_id] = (s, owners[j], ref_chunks[j].text)

            compare(kb)
            for d in usable:                                   # online search is per document (its own queries)
                if self.online:
                    compare(self._gather_online(d, results[d.doc_id]))
            by_chunk = {c.chunk_id: c for c in doc_chunks}
            for cid, (score, passage, ref_text) in best.items():
                if score >= self.cfg.similarity_threshold:
                    c = by_chunk[cid]
                    r = results[owner_doc[cid]]
                    r.matches.append(ExternalMatch(cid, c.location_label(), round(score, 4), passage.source,
                                                   passage.title, passage.url, c.text, ref_text))
            for r in results.values():
                words = {c.chunk_id: c.n_words for d in usable if d.doc_id == r.doc_id for c in d.chunks}
                r.matches.sort(key=lambda m: -m.score)
                matched = sum(words.get(m.chunk_id, 0) for m in r.matches)
                r.external_similarity_percentage = round(100.0 * matched / r.scored_words, 1) if r.scored_words else 0.0
        except Exception as e:                                 # the engine itself must not take the run down
            track_exception("external.analyze", e, "unexpected")
        return results
