#!/usr/bin/env python3
"""Train every classical component and tune the noisy-channel weights on dev.

    python scripts/train.py            # after scripts/build_corpus.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.corpus import Lexicon  # noqa: E402
from knlp.corrector import CorrectorConfig, SpellChecker  # noqa: E402
from knlp.evaldata import build_noisy_set  # noqa: E402
from knlp.morphology import MorphAnalyzer  # noqa: E402
from knlp.ngram import NGramLM  # noqa: E402
from knlp.pipeline import ALL_LMS, BIG_LMS, MODELS, build_models, load_split  # noqa: E402


def tune(train, dev, log=print):
    lex = Lexicon.load_tsv(MODELS / "lexicon.tsv")
    morph = MorphAnalyzer.load(MODELS / "roots.tsv")
    lm = NGramLM.load(MODELS / "lm_kn3.pkl")
    sc = SpellChecker(lex, morph, lm)
    noisy = build_noisy_set(dev[:1500], sc.is_valid, seed=101)
    items = [(ex["noisy"], e["i"], e["gold"]) for ex in noisy for e in ex["errors"] if not e["realword"]]
    cand_cache = {}
    for toks, i, _ in items:
        if toks[i] not in cand_cache:
            cand_cache[toks[i]] = sc.candidates(toks[i])
    best = None
    for beta in (2.0, 4.0, 6.0, 8.0, 10.0, 14.0):
        for lam in (0.3, 0.6, 1.0):
            sc.cfg.beta, sc.cfg.lam = beta, lam
            hit = sum(1 for toks, i, g in items
                      if (r := sc.rank(toks, i, cand_cache[toks[i]])) and r[0][0] == g)
            acc = hit / max(1, len(items))
            log(f"  beta={beta:<5} lambda={lam:<4} top1={acc:.3f}")
            if best is None or acc > best[0]:
                best = (acc, beta, lam)
    out = {"beta": best[1], "lam": best[2], "dev_top1": round(best[0], 4), "dev_items": len(items)}
    sc.cfg.beta, sc.cfg.lam = best[1], best[2]

    def net_gain(checker):
        fixed = broken = 0
        for ex in noisy:
            for r, o, nz in zip(checker.check_tokens(list(ex["noisy"]), k=1), ex["original"], ex["noisy"]):
                fixed += (nz != o) and (r.best == o)
                broken += (nz == o) and (r.best != o)
        # a wrongly "corrected" good word costs the user more than a missed typo
        return fixed - 2 * broken, fixed, broken

    log("tuning the 'keep what was typed' prior (end-to-end, dev) ...")
    best_k = None
    for share in (0.0001, 0.0005, 0.002, 0.01, 0.05, 0.2):
        sc.cfg.unseen_invalid_share = share
        sc._valid_cache.clear()
        g = net_gain(sc)
        log(f"  unseen_invalid_share={share:<6} net={g[0]} (fixed {g[1]}, broken {g[2]})")
        if best_k is None or g[0] > best_k[0]:
            best_k = (g[0], share)
    sc.cfg.unseen_invalid_share = best_k[1]
    out["unseen_invalid_share"] = best_k[1]
    log("tuning the real-word error margin ...")
    sc.cfg.realword = True
    best_m = (net_gain(SpellChecker(lex, morph, lm, sc.sym, CorrectorConfig(**{**sc.cfg.__dict__, "realword": False})))[0], None)
    for margin in (1.0, 2.0, 4.0, 8.0):
        sc.cfg.realword_margin = margin
        g = net_gain(sc)
        log(f"  realword_margin={margin:<4} net={g[0]}")
        if g[0] > best_m[0]:
            best_m = (g[0], margin)
    out["realword"] = best_m[1] is not None
    if best_m[1] is not None:
        out["realword_margin"] = best_m[1]
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true",
                    help="large corpus: lexicon min count 2, train only the 5 LMs the system/report need")
    args = ap.parse_args()
    t = time.time()
    train, dev = load_split("train"), load_split("dev")
    info = build_models(train, lexicon_min_count=2 if args.big else 1,
                        lms=BIG_LMS if args.big else ALL_LMS, morph_lm=True)
    print("tuning channel weight (beta) and LM weight (lambda) on dev ...")
    tuned = tune(train, dev)
    old = json.loads((MODELS / "tuned.json").read_text()) if (MODELS / "tuned.json").exists() else {}
    if "mlm_weight_by_model" in old:          # keep transformer weights tuned by evaluate.py
        tuned["mlm_weight_by_model"] = old["mlm_weight_by_model"]
    (MODELS / "tuned.json").write_text(json.dumps(tuned, indent=2))
    print("tuned:", tuned, f"total {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
