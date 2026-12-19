#!/usr/bin/env python3
"""Create a mock 'hidden test set' (inputs + gold) from the test split, so the
team can rehearse the final-evaluation submission and score themselves.

    python scripts/make_sample_testset.py
    python scripts/predict.py --task correct  --input data/sample_hidden/correct.tsv  --output preds/correct.tsv
    python scripts/score.py   --task correct  --pred preds/correct.tsv --gold data/sample_hidden/correct.gold.tsv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.corpus import Lexicon  # noqa: E402
from knlp.evaldata import build_nextword_set, build_noisy_set  # noqa: E402
from knlp.morphology import MorphAnalyzer  # noqa: E402
from knlp.pipeline import DATA, MODELS, load_split  # noqa: E402


def main(n=150):
    out = DATA / "sample_hidden"
    out.mkdir(parents=True, exist_ok=True)
    test = load_split("test")
    lex = Lexicon.load_tsv(MODELS / "lexicon.tsv")
    morph = MorphAnalyzer.load(MODELS / "roots.tsv")
    noisy = [e for e in build_noisy_set(test, lambda w: w in lex or morph.is_valid(w), seed=99) if e["errors"]][:n]
    with open(out / "correct.tsv", "w", encoding="utf-8") as f, open(out / "correct.gold.tsv", "w", encoding="utf-8") as g:
        f.write("id\tsentence\n"); g.write("id\tgold\n")
        for i, e in enumerate(noisy):
            f.write(f"t{i}\t{' '.join(e['noisy'])}\n")
            g.write(f"t{i}\t{' '.join(e['original'])}\n")
    nw = build_nextword_set(test, seed=5)[:n]
    with open(out / "nextword.jsonl", "w", encoding="utf-8") as f, open(out / "nextword.gold.jsonl", "w", encoding="utf-8") as g:
        for i, x in enumerate(nw):
            f.write(json.dumps({"id": f"n{i}", "context": " ".join(x["context"])}, ensure_ascii=False) + "\n")
            g.write(json.dumps({"id": f"n{i}", "gold": x["gold"]}, ensure_ascii=False) + "\n")
    gold = [l.rstrip("\n").split("\t") for l in open(DATA / "gold" / "morph_gold.tsv", encoding="utf-8")
            if l.strip() and not l.startswith("#")]
    with open(out / "morph.tsv", "w", encoding="utf-8") as f, open(out / "morph.gold.tsv", "w", encoding="utf-8") as g:
        f.write("id\tword\n"); g.write("id\troot\tsuffix\n")
        for i, (w, r, s) in enumerate(gold):
            f.write(f"m{i}\t{w}\n"); g.write(f"m{i}\t{r}\t{s}\n")
    print("wrote", *sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
