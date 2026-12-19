#!/usr/bin/env python3
"""Workstream 1 - build the cleaned corpus and train/dev/test splits.

Examples
  # bundled dev corpus (works offline, ~13k sentences)
  python scripts/build_corpus.py

  # full data (download first, see README "Data")
  # after scripts/fetch_data.py
  python scripts/build_corpus.py --parquet data/raw/wikipedia_kn.parquet --max-sentences 400000 --with-dev-corpus

  python scripts/build_corpus.py --wiki data/raw/knwiki-latest-pages-articles.xml.bz2 \
         --indiccorp data/raw/kn.txt --max-indiccorp 2000000
"""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.corpus import (corpus_stats, dump_json, iter_clean_sentences, read_parquet, read_plain,  # noqa: E402
                         read_wiki_dump, split_train_dev_test, words_of, write_lines)
from knlp.pipeline import DATA, REPORTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", help="Kannada Wikipedia XML dump (.xml or .xml.bz2)")
    ap.add_argument("--max-wiki-pages", type=int, default=None)
    ap.add_argument("--indiccorp", help="IndicCorp kn.txt (one sentence per line)")
    ap.add_argument("--max-indiccorp", type=int, default=None)
    ap.add_argument("--plain", nargs="*", default=[], help="extra plain-text files")
    ap.add_argument("--parquet", nargs="*", default=[], help="HF parquet files (scripts/fetch_data.py)")
    ap.add_argument("--max-sentences", type=int, default=None,
                    help="cap after cleaning (400k sentences ~ 4M tokens fits in ~6 GB RAM)")
    ap.add_argument("--with-dev-corpus", action="store_true", help="also add the bundled dev corpus")
    ap.add_argument("--out", default=str(DATA / "processed"))
    args = ap.parse_args()

    sources = []
    if args.wiki:
        sources.append(read_wiki_dump(args.wiki, args.max_wiki_pages))
    if args.indiccorp:
        sources.append(read_plain(args.indiccorp, args.max_indiccorp))
    for p in args.plain:
        sources.append(read_plain(p))
    for p in args.parquet:
        sources.append(read_parquet(p))
    if sources and args.with_dev_corpus:
        sources.append(read_plain(DATA / "raw" / "dev_corpus_kn.txt"))
    if not sources:
        dev = DATA / "raw" / "dev_corpus_kn.txt"
        print(f"no source given -> using bundled dev corpus {dev}")
        sources.append(read_plain(dev))

    sents = list(itertools.islice(iter_clean_sentences(itertools.chain(*sources)), args.max_sentences))
    train, dev, test = split_train_dev_test(sents)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("dev", dev), ("test", test)):
        write_lines(out / f"{name}.txt", part)
    stats = {name: corpus_stats([words_of(s) for s in part])
             for name, part in (("train", train), ("dev", dev), ("test", test))}
    REPORTS.mkdir(exist_ok=True)
    dump_json(stats, REPORTS / "corpus_stats.json")
    for k, v in stats.items():
        print(k, v)


if __name__ == "__main__":
    main()
