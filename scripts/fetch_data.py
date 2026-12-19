#!/usr/bin/env python3
"""Download the full data and the pretrained models from the Hugging Face Hub
(run this on your own machine - it needs internet).

    python scripts/fetch_data.py                 # Kannada Wikipedia (147 MB parquet)
    python scripts/fetch_data.py --models        # + MuRIL (~950 MB) and NLLB translator (~2.5 GB)

Then:
    python scripts/build_corpus.py --parquet data/raw/wikipedia_kn.parquet --max-sentences 400000
    python scripts/train.py --big
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.pipeline import DATA  # noqa: E402

WIKI = ("wikimedia/wikipedia", "20231101.kn/train-00000-of-00001.parquet")
MODELS = ["google/muril-base-cased", "facebook/nllb-200-distilled-600M"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", action="store_true", help="also cache MuRIL and the NLLB translator")
    ap.add_argument("--no-wiki", action="store_true")
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if not args.no_wiki:
        print("downloading Kannada Wikipedia (wikimedia/wikipedia, 20231101.kn) ...")
        p = hf_hub_download(WIKI[0], WIKI[1], repo_type="dataset")
        shutil.copy(p, raw / "wikipedia_kn.parquet")
        print("  ->", raw / "wikipedia_kn.parquet")
    if args.models:
        for m in MODELS:
            print(f"caching {m} ...")
            snapshot_download(m, allow_patterns=["*.json", "*.txt", "*.model", "*.bin"])
    print("done")


if __name__ == "__main__":
    main()
