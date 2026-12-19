#!/usr/bin/env python3
"""Run the system on the judges' hidden test set and write predictions.

Input formats are auto-detected from the extension:
  .txt    one item per line
  .tsv    id<TAB>item   (extra columns ignored; a header row starting with 'id' is skipped)
  .jsonl  {"id": ..., "text": ...}   (also accepts "sentence", "input", "context", "word")
  .csv    id,item

Tasks
  correct   sentence -> corrected sentence (+ per-word suggestions in jsonl)
  detect    sentence -> per-token 0/1 error labels
  suggest   misspelled word (optionally "left context ||| word ||| right context") -> top-k
  nextword  context  -> top-k next words
  complete  "context ||| partial-word" -> top-k completions
  morph     word -> root, suffix, tags

Engines: classical (KN trigram) | mlm | hybrid   (mlm/hybrid need --mlm)

Example
  python scripts/predict.py --task correct --input hidden_test.tsv --output preds.tsv
  python scripts/predict.py --task nextword --input ctx.jsonl --output nw.jsonl --k 5 \\
         --engine hybrid --mlm google/muril-base-cased
The output keeps the input format and the input ids, in the same order.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.akshara import normalize, tokenize  # noqa: E402
from knlp.pipeline import MODELS, Engine  # noqa: E402

TEXT_KEYS = ("text", "sentence", "input", "context", "word", "query", "source")


def read_items(path: Path):
    ext = path.suffix.lower()
    items = []
    with open(path, encoding="utf-8") as fh:
        if ext == ".jsonl":
            for n, line in enumerate(fh):
                if line.strip():
                    o = json.loads(line)
                    key = next((k for k in TEXT_KEYS if k in o), None)
                    items.append((o.get("id", n), o[key] if key else "", o))
        elif ext in (".tsv", ".csv"):
            rows = csv.reader(fh, delimiter="\t" if ext == ".tsv" else ",")
            for n, row in enumerate(rows):
                if not row or (n == 0 and row[0].strip().lower() in ("id", "sid", "index")):
                    continue
                if len(row) == 1:
                    items.append((n, row[0], None))
                else:
                    items.append((row[0], row[1], None))
        else:
            for n, line in enumerate(fh):
                items.append((n, line.rstrip("\n"), None))
    return items


def write_items(path: Path, ext: str, results):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if ext == ".jsonl":
            for rid, pred, extra in results:
                fh.write(json.dumps({"id": rid, "prediction": pred, **(extra or {})}, ensure_ascii=False) + "\n")
        elif ext in (".tsv", ".csv"):
            w = csv.writer(fh, delimiter="\t" if ext == ".tsv" else ",")
            w.writerow(["id", "prediction"])
            for rid, pred, _ in results:
                w.writerow([rid, pred if isinstance(pred, str) else " ".join(map(str, pred))])
        else:
            for _, pred, _ in results:
                fh.write((pred if isinstance(pred, str) else " ".join(map(str, pred))) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["correct", "detect", "suggest", "nextword", "complete", "morph"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--engine", default="classical", choices=["classical", "mlm", "hybrid"])
    ap.add_argument("--mlm", default=None, help="HF model id or local dir (e.g. models/kanbert-mini)")
    ap.add_argument("--models", default=str(MODELS))
    args = ap.parse_args()

    if args.engine != "classical" and not args.mlm:
        ap.error("--engine mlm/hybrid needs --mlm")
    t0 = time.time()
    eng = Engine(Path(args.models), mlm_name=args.mlm)
    eng.checker.cfg.ranker = {"classical": "ngram", "mlm": "mlm", "hybrid": "hybrid"}[args.engine]
    items = read_items(Path(args.input))
    out_ext = Path(args.output).suffix.lower()
    results = []
    for rid, text, _ in items:
        text = normalize(text)
        if args.task == "correct":
            fixed, res = eng.checker.correct(text)
            extra = {"corrections": [{"index": r.index, "token": r.token, "suggestions": [s for s, _ in r.suggestions]}
                                     for r in res if r.flagged]}
            results.append((rid, fixed, extra))
        elif args.task == "detect":
            res = eng.checker.check_tokens(tokenize(text), k=1)
            results.append((rid, [int(r.flagged) for r in res], {"tokens": [r.token for r in res]}))
        elif args.task == "suggest":
            parts = [p.strip() for p in text.split("|||")]
            left, word, right = (parts + ["", ""])[:3] if len(parts) == 3 else ("", parts[0], "")
            toks = tokenize(left) + [word] + tokenize(right)
            i = len(tokenize(left))
            ranked = eng.checker.rank(toks, i, eng.checker.candidates(word))
            results.append((rid, [c for c, _ in ranked[: args.k]] or [word], None))
        elif args.task in ("nextword", "complete"):
            if "|||" in text:
                ctx, partial = [p.strip() for p in text.split("|||", 1)]
            else:
                ctx, partial = text, ""
            context = [w for w in tokenize(ctx) if w.strip()]
            eng_name = "mlm" if args.engine != "classical" else "ngram"
            preds = eng.suggest(context, partial, args.k, engine=eng_name)
            results.append((rid, [w for w, _ in preds], None))
        elif args.task == "morph":
            a = eng.morph.analyse(text.strip())
            pred = f"{a.root}\t{a.suffix}\t{a.tags}" if a else f"{text.strip()}\t\tUNK"
            results.append((rid, pred, {"root": a.root if a else text, "suffix": a.suffix if a else "",
                                        "tags": a.tags if a else "UNK"}))
    write_items(Path(args.output), out_ext, results)
    print(f"{len(results)} predictions -> {args.output}  ({time.time() - t0:.1f}s, engine={args.engine})")


if __name__ == "__main__":
    main()
