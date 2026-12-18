"""Pre-download every model the pipeline needs (so the first real run is not slow or blocked).

python scripts/download_models.py            # MiniLM + distilgpt2 + Whisper small
python scripts/download_models.py --whisper tiny base small
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisper", nargs="+", default=["small"])
    ap.add_argument("--embedding", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    SentenceTransformer(args.embedding)
    print("embedding model ready:", args.embedding)

    from transformers import AutoModelForCausalLM, AutoTokenizer      # AI-generation estimator
    AutoTokenizer.from_pretrained("distilgpt2"); AutoModelForCausalLM.from_pretrained("distilgpt2")
    print("language model ready: distilgpt2")

    from faster_whisper import WhisperModel
    for name in args.whisper:
        WhisperModel(name, device="cpu", compute_type="int8")
        print("whisper model ready:", name)


if __name__ == "__main__":
    main()
