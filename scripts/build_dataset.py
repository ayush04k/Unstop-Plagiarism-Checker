"""Build the synthetic sample dataset + dataset_manifest.json (+ local reference KB).

Run:  python scripts/build_dataset.py

Requires: reportlab, python-docx, piper-tts, ffmpeg on PATH, and a Piper voice model
(downloaded automatically to scripts/.piper_voice on first run).
The generated files are committed to the repo, so graders do NOT need to re-run this.
"""
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

sys.path.insert(0, str(Path(__file__).parent))
import dataset_content as C  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sample_submissions"
KB = ROOT / "reference_kb"
VOICE_DIR = Path(__file__).parent / ".piper_voice"
VOICE = "en_US-lessac-medium"


# ----------------------------------------------------------------------------- Wikipedia helpers
def wiki_paragraphs(slug):
    """Paragraphs of a saved Wikipedia snapshot, header lines removed, '== heading ==' lines stopping the lead."""
    raw = (ROOT / "reference_kb" / "wikipedia" / f"{slug}.txt").read_text(encoding="utf-8")
    body = raw.split("\n\n", 1)[1]
    lead = body.split("\n== ", 1)[0]
    return [ln.strip() for ln in lead.splitlines() if ln.strip()]


def wiki_spoken_bicycle():
    """First paragraph + first three sentences of the second (about 70 words, ~25 s of speech)."""
    paras = wiki_paragraphs("bicycle")
    sentences = re.split(r"(?<=[.!?])\s+", paras[1])
    return paras[0] + " " + " ".join(sentences[:3])


# ----------------------------------------------------------------------------- renderers
def render_pdf(path, team, pages, with_prompt, prompt=None, header_label="Meridian Case Competition 2026"):
    """pages: list of list-of-paragraphs. Page 1 starts with the shared case prompt."""
    styles = getSampleStyleSheet()
    body = styles["BodyText"]
    body.fontSize, body.leading = 11, 16

    def deco(canvas, doc):  # running header + footer = junk the extractor must strip
        canvas.setFont("Helvetica", 8)
        canvas.drawString(50, 810, f"{header_label}  |  {team}")
        canvas.drawString(50, 30, f"Page {doc.page}  |  Confidential - submitted for judging")

    story = []
    for i, page in enumerate(pages):
        if i == 0 and with_prompt:
            for line in (prompt or C.CASE_PROMPT).split("\n"):
                story += [Paragraph(line, body), Spacer(1, 8)]
            story.append(Spacer(1, 10))
        for para in page:
            story += [Paragraph(para, body), Spacer(1, 10)]
        if i < len(pages) - 1:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, topMargin=70, bottomMargin=60).build(
        story, onFirstPage=deco, onLaterPages=deco)


def render_docx(path, team, pages, with_prompt, prompt=None, header_label="Meridian Case Competition 2026"):
    doc = Document()
    sec = doc.sections[0]
    sec.header.paragraphs[0].text = f"{header_label} | {team}"
    sec.footer.paragraphs[0].text = "Confidential - submitted for judging"
    for i, page in enumerate(pages):
        if i == 0 and with_prompt:
            for line in (prompt or C.CASE_PROMPT).split("\n"):
                doc.add_paragraph(line)
        for para in page:
            doc.add_paragraph(para)
        if i < len(pages) - 1:
            doc.add_page_break()  # explicit breaks => page numbers are well defined for DOCX
    doc.save(str(path))


def ensure_voice():
    if not (VOICE_DIR / f"{VOICE}.onnx").exists():
        subprocess.run([sys.executable, "-m", "piper.download_voices", VOICE,
                        "--download-dir", str(VOICE_DIR)], check=True)
    from piper import PiperVoice
    return PiperVoice.load(str(VOICE_DIR / f"{VOICE}.onnx"))


def render_mp4(path, text, voice, lead_silence_ms=0, tail_s=1.0):
    wav = path.with_suffix(".wav")
    with wave.open(str(wav), "wb") as f:
        voice.synthesize_wav(text, f)
    af = f"adelay={lead_silence_ms}|{lead_silence_ms}," if lead_silence_ms else ""
    af += f"apad=pad_dur={tail_s}"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x202020:s=640x360:r=10",
         "-i", str(wav), "-af", af, "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", str(path)], check=True)
    wav.unlink()


def render_silent_mp4(path, seconds=10):
    """Video with NO audio stream at all (degraded input)."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
         f"color=c=0x303030:s=640x360:r=10:d={seconds}", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-an", str(path)], check=True)


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    KB.mkdir(exist_ok=True)
    A = C.ANSWERS

    # --- PDFs
    render_pdf(OUT / "case_alpha.pdf", "Team Aurora", A["alpha"], True)
    render_pdf(OUT / "case_alpha_copy.pdf", "Team Borealis", A["alpha"], True)  # exact copy of body
    render_pdf(OUT / "case_beta.pdf", "Team Cobalt", A["beta"], True)
    render_pdf(OUT / "case_gamma.pdf", "Team Dune", A["gamma"], True)
    render_pdf(OUT / "case_delta.pdf", "Team Ember", A["delta"], True)
    (OUT / "empty_zero_byte.pdf").write_bytes(b"")  # Scenario 3

    # --- DOCX
    render_docx(OUT / "case_epsilon.docx", "Team Flint", A["epsilon"], True)
    render_docx(OUT / "case_zeta.docx", "Team Grove", A["zeta"], True)
    render_docx(OUT / "case_ai_generated.docx", "Team Halo", A["ai_generated"], True)
    render_docx(OUT / "urban_agri_source.docx", "Team Ivy", C.URBAN_SOURCE, False)
    render_docx(OUT / "urban_agri_reworded.docx", "Team Jade", C.URBAN_REWORDED, False)
    (OUT / "corrupt_not_a_docx.docx").write_text(
        "This is plain text pretending to be a Word file, so the zip container is invalid.\n")

    # --- Wikipedia-based (external-source) submissions
    vi = wiki_paragraphs("vertical_integration")
    render_pdf(OUT / "wiki_copy_vertical_integration.pdf", "Team Kestrel",
               [[C.WIKI_COPY_INTRO, vi[0], vi[1]], C.WIKI_COPY_COMMENTARY], False)
    render_docx(OUT / "wiki_paraphrase_lean.docx", "Team Lumen",
                [[C.WIKI_PARAPHRASE], C.WIKI_PARAPHRASE_COMMENTARY], False)

    # --- MP4
    voice = ensure_voice()
    render_mp4(OUT / "pitch_wiki_readaloud.mp4", wiki_spoken_bicycle(), voice)
    render_mp4(OUT / "pitch_crossmodal.mp4", C.ALPHA_CORE, voice, lead_silence_ms=1500)
    render_mp4(OUT / "pitch_original.mp4", C.PITCH_ORIGINAL_SPEECH, voice)
    render_silent_mp4(OUT / "pitch_silent.mp4")

    # --- local reference KB (stands in for the web)
    for name, text in C.KB_ARTICLES.items():
        (KB / f"{name}.txt").write_text(text + "\n", encoding="utf-8")

    write_manifest()
    print("Built", len(list(OUT.iterdir())), "submissions in", OUT)


def write_manifest():
    """Ground truth. 'labels' are per-document; 'pairs' are directed-agnostic relationships."""
    docs = {
        "case_alpha.pdf": dict(kind="pdf", role="original; source of the copy and of the video script",
                               labels=["peer_copy_source", "cross_modal_source", "boilerplate_header"]),
        "case_alpha_copy.pdf": dict(kind="pdf", role="verbatim copy of case_alpha.pdf body",
                                    labels=["peer_copy", "boilerplate_header"]),
        "case_beta.pdf": dict(kind="pdf", role="original independent answer", labels=["clean", "boilerplate_header"]),
        "case_gamma.pdf": dict(kind="pdf", role="original independent answer", labels=["clean", "boilerplate_header"]),
        "case_delta.pdf": dict(kind="pdf", role="original answer except one paragraph copied from reference KB",
                               labels=["external_copy", "boilerplate_header"]),
        "empty_zero_byte.pdf": dict(kind="pdf", role="zero-byte file", labels=["degraded"]),
        "case_epsilon.docx": dict(kind="docx", role="original independent answer", labels=["clean", "boilerplate_header"]),
        "case_zeta.docx": dict(kind="docx", role="original independent answer", labels=["clean", "boilerplate_header"]),
        "case_ai_generated.docx": dict(kind="docx", role="written by an LLM (Claude) in chatbot style",
                                       labels=["ai_generated", "boilerplate_header"]),
        "urban_agri_source.docx": dict(kind="docx", role="original essay; source of paraphrase",
                                       labels=["paraphrase_source"]),
        "urban_agri_reworded.docx": dict(kind="docx", role="same arguments, reworded with synonyms",
                                         labels=["paraphrase"]),
        "corrupt_not_a_docx.docx": dict(kind="docx", role="plain text with .docx extension (invalid zip)",
                                        labels=["degraded"]),
        "pitch_crossmodal.mp4": dict(kind="mp4", role="reads case_alpha.pdf page 2 paragraph 1 aloud (1.5 s lead silence)",
                                     labels=["cross_modal_copy"]),
        "pitch_original.mp4": dict(kind="mp4", role="original spoken pitch", labels=["clean"]),
        "pitch_silent.mp4": dict(kind="mp4", role="video with no audio stream", labels=["degraded"]),
        "wiki_copy_vertical_integration.pdf": dict(
            kind="pdf", role="pastes the first two paragraphs of the Wikipedia article 'Vertical integration' "
            "verbatim (page 1) plus original commentary", labels=["external_copy", "wikipedia_verbatim"]),
        "wiki_paraphrase_lean.docx": dict(
            kind="docx", role="reworded version of the opening of the Wikipedia article 'Lean manufacturing' "
            "(page 1) plus original commentary", labels=["external_paraphrase", "wikipedia_paraphrase"]),
        "pitch_wiki_readaloud.mp4": dict(
            kind="mp4", role="reads the opening of the Wikipedia article 'Bicycle' aloud",
            labels=["external_copy", "cross_modal_external"]),
    }
    pairs = [
        dict(a="case_alpha.pdf", b="case_alpha_copy.pdf", type="exact_copy", expected_match=True,
             note="entire answer body identical; only team name in header/footer differs"),
        dict(a="case_alpha.pdf", b="pitch_crossmodal.mp4", type="cross_modal", expected_match=True,
             a_location={"page": 2}, b_location={"timestamp_s": [1.5, 27.2]},
             note="spoken text == alpha page 2 paragraph 1"),
        dict(a="case_alpha_copy.pdf", b="pitch_crossmodal.mp4", type="cross_modal", expected_match=True,
             note="same text also appears in the copy"),
        dict(a="urban_agri_source.docx", b="urban_agri_reworded.docx", type="paraphrase", expected_match=True,
             note="same arguments, low lexical overlap; embeddings should still match"),
    ]
    external = [
        dict(file="case_delta.pdf", kb_article="supply_chain_resilience.txt", kind="verbatim",
             location={"page": 2}, note="one paragraph copied verbatim from the synthetic KB article"),
        dict(file="wiki_copy_vertical_integration.pdf", kb_article="wikipedia/vertical_integration.txt",
             kind="verbatim", location={"page": 1}, note="two Wikipedia paragraphs pasted verbatim"),
        dict(file="wiki_paraphrase_lean.docx", kb_article="wikipedia/lean_manufacturing.txt", kind="paraphrase",
             location={"page": 1}, note="Wikipedia opening reworded; harder case, lower score expected"),
        dict(file="pitch_wiki_readaloud.mp4", kb_article="wikipedia/bicycle.txt", kind="spoken_verbatim",
             location={"timestamp_s": [0, 25]}, note="Wikipedia opening read aloud"),
    ]
    manifest = dict(
        description="Synthetic ground truth for the Submission Integrity engine. All text is original/synthetic.",
        generation="python scripts/build_dataset.py",
        notes=[
            "All case_* documents share the same ~150-word case prompt on page 1 (Scenario 4: benign boilerplate). "
            "Only the pairs listed below are true plagiarism; topical similarity between different answers "
            "to the same case is NOT plagiarism.",
            "case_ai_generated.docx was written by an LLM (Claude) for this test; every other text was written "
            "by hand-crafted synthetic prose, so AI-detector scores on them are expected to be low.",
            "Real-world material: three submissions use Wikipedia text (CC BY-SA 4.0, attribution in "
            "reference_kb/SOURCES.md). The Wikipedia articles are also stored as offline snapshots in "
            "reference_kb/wikipedia/ and act as the fallback reference library.",
            "Dataset size: 18 submissions. The brief suggests 10-15 for the dataset and 10-20 for the Scenario 5 "
            "stress test; the three Wikipedia-based files were added deliberately for realism (see README Assumptions).",
            "Spoken audio was synthesised with Piper (en_US-lessac-medium); real accented speech would be harder.",
        ],
        documents=docs, true_pairs=pairs, external_copies=external,
        expected_flag_documents={
            "peer": ["case_alpha.pdf", "case_alpha_copy.pdf", "pitch_crossmodal.mp4",
                     "urban_agri_source.docx", "urban_agri_reworded.docx"],
            "external": ["case_delta.pdf", "wiki_copy_vertical_integration.pdf", "pitch_wiki_readaloud.mp4"],
            "external_paraphrase": ["wiki_paraphrase_lean.docx"],
            "ai": ["case_ai_generated.docx"],
            "degraded": ["empty_zero_byte.pdf", "corrupt_not_a_docx.docx", "pitch_silent.mp4"],
            "clean": ["case_beta.pdf", "case_gamma.pdf", "case_epsilon.docx", "case_zeta.docx",
                      "pitch_original.mp4"],
        },
    )
    (OUT / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
