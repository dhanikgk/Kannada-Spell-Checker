#!/usr/bin/env python3
"""Full evaluation: every core task, classical (Modules 1-4) vs transformer (Module 5).

    python scripts/evaluate.py                                   # classical + KanBERT-mini (if trained)
    python scripts/evaluate.py --mlm google/muril-base-cased     # + MuRIL (needs internet once)
    python scripts/evaluate.py --mlm ai4bharat/IndicBERTv2-MLM-only --mlm-max 300

Writes reports/results.json and reports/RESULTS.md
"""
import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from knlp.akshara import is_kannada_word  # noqa: E402
from knlp.candidates import SymSpellIndex, TfidfRetriever  # noqa: E402
from knlp.corpus import Lexicon  # noqa: E402
from knlp.corrector import CorrectorConfig, SpellChecker  # noqa: E402
from knlp.errormodel import levenshtein  # noqa: E402
from knlp.evaldata import build_nextword_set, build_noisy_set  # noqa: E402
from knlp.morphology import MorphAnalyzer, induce_roots, load_seed_roots  # noqa: E402
from knlp.ngram import NGramLM, PrefixIndex  # noqa: E402
from knlp.pipeline import DATA, MODELS, REPORTS, load_split  # noqa: E402

R = {}          # all results
MD = []         # markdown report lines


def md(s=""):
    MD.append(s)
    print(s)


def table(headers, rows):
    md("| " + " | ".join(headers) + " |")
    md("|" + "|".join("---" for _ in headers) + "|")
    for r in rows:
        md("| " + " | ".join(str(x) for x in r) + " |")
    md()


def pct(x):
    return f"{100 * x:.1f}"


def rank_metrics(ranked_lists, golds):
    top1 = top5 = rr = 0.0
    for ranked, g in zip(ranked_lists, golds):
        words = [c for c, _ in ranked]
        if words[:1] == [g]:
            top1 += 1
        if g in words[:5]:
            top5 += 1
        if g in words:
            rr += 1 / (words.index(g) + 1)
    n = max(1, len(golds))
    return {"top1": top1 / n, "top5": top5 / n, "mrr": rr / n, "n": len(golds)}


# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlm", action="append", default=[], help="HF model name or local dir (repeatable)")
    ap.add_argument("--no-mini", action="store_true", help="skip models/kanbert-mini")
    ap.add_argument("--mlm-max", type=int, default=400, help="max items for transformer evals")
    ap.add_argument("--ksr-sents", type=int, default=120)
    ap.add_argument("--max-test", type=int, default=3000, help="cap test sentences (big corpora)")
    args = ap.parse_args()
    mlm_names = list(args.mlm)
    if not args.no_mini and (MODELS / "kanbert-mini" / "config.json").exists():
        mlm_names.insert(0, str(MODELS / "kanbert-mini"))

    train, dev, test = load_split("train"), load_split("dev"), load_split("test")
    lex = Lexicon.load_tsv(MODELS / "lexicon.tsv")
    morph = MorphAnalyzer.load(MODELS / "roots.tsv")
    tuned = json.loads((MODELS / "tuned.json").read_text())
    lms = {f"{sm}{o}": NGramLM.load(MODELS / f"lm_{sm}{o}.pkl")
           for sm in ("laplace", "addk", "gt", "kn") for o in (1, 2, 3) if (MODELS / f"lm_{sm}{o}.pkl").exists()}
    test = test[: args.max_test]
    TUNED = {k: v for k, v in tuned.items() if k in CorrectorConfig.__dataclass_fields__}

    def base_cfg(**over):
        return CorrectorConfig(**{**TUNED, "realword": False, **over})

    cfg = base_cfg()
    sc = SpellChecker(lex, morph, lms["kn3"], config=cfg)
    mlms = {}
    for name in mlm_names:
        from knlp.transformer_lm import MaskedLMScorer
        try:
            t = time.time()
            mlms[Path(name).name if Path(name).exists() else name] = MaskedLMScorer(name)
            print(f"loaded {name} in {time.time()-t:.1f}s")
        except Exception as e:  # no internet, etc.
            print(f"!! could not load {name}: {e}")
    R["config"] = {"tuned": tuned, "transformers": list(mlms)}

    md("# Evaluation report - Akshara: morphology-aware Kannada spell-checker & smart keyboard")
    md()
    md(f"Generated {time.strftime('%Y-%m-%d %H:%M')}.  Transformer models: {', '.join(mlms) or 'none'}.")
    md()

    # ------------------------------------------------------------ 1 corpus
    md("## 1. Corpus (Workstream 1)")
    stats = json.loads((REPORTS / "corpus_stats.json").read_text())
    R["corpus"] = stats
    keys = ["sentences", "tokens", "types", "type_token_ratio", "hapax_ratio_of_types",
            "avg_aksharas_per_word", "avg_codepoints_per_word"]
    table(["split"] + keys, [[k] + [v[x] for x in keys] for k, v in stats.items()])
    test_tokens = [w for s in test for w in s if is_kannada_word(w)]
    oov = [w for w in test_tokens if w not in lex]
    R["corpus"]["test_oov_rate"] = len(oov) / len(test_tokens)
    md(f"Test-set OOV rate w.r.t. the training lexicon: **{pct(len(oov)/len(test_tokens))}%** of tokens. "
       "These are *correct* words, so a dictionary-only checker would flag every one of them.")
    md()

    if mlms:
        md("### 1.1 Tokenisation: rule-based (regex + akshara FSA) vs transformer subwords")
        from knlp.akshara import aksharas as _ak
        rows = [["Regex word tokenizer (Module 1)", "1.00", "100.0", "0.0"],
                ["Akshara FSA units", f"{sum(len(_ak(w)) for w in test_tokens)/len(test_tokens):.2f}", "-", "0.0"]]
        for name, m in mlms.items():
            pieces = [m.tok.tokenize(w) for w in test_tokens]
            unk = m.tok.unk_token
            fert = sum(len(p) for p in pieces) / len(pieces)
            single = sum(1 for p in pieces if len(p) == 1) / len(pieces)
            unk_rate = sum(1 for p in pieces if unk in p) / len(pieces)
            R.setdefault("tokenization", {})[name] = {"fertility": fert, "single_piece": single, "unk_rate": unk_rate}
            rows.append([f"{name} WordPiece/SentencePiece (Module 5)", f"{fert:.2f}", pct(single), pct(unk_rate)])
        table(["Tokenizer", "Units per word", "Words kept whole %", "Words with [UNK] %"], rows)

    # ------------------------------------------------------------ 2 morphology
    md("## 2. Morphological analyser (Workstream 2)")
    gold = [l.rstrip("\n").split("\t") for l in open(DATA / "gold" / "morph_gold.tsv", encoding="utf-8")
            if l.strip() and not l.startswith("#")]
    noseed = MorphAnalyzer(induce_roots(lex.counts, []))

    def gold_acc(m):
        root_ok = full_ok = 0
        for w, r, s in gold:
            a = m.analyse(w)
            root_ok += bool(a and a.root == r)
            full_ok += bool(a and a.root == r and a.suffix == s)
        return root_ok / len(gold), full_ok / len(gold)

    g1, g2 = gold_acc(morph), gold_acc(noseed)
    cov = sum(1 for w in oov if morph.is_valid(w)) / max(1, len(oov))
    cov_ns = sum(1 for w in oov if noseed.is_valid(w)) / max(1, len(oov))
    R["morph"] = {"gold_n": len(gold), "root_acc_seed": g1[0], "seg_acc_seed": g1[1],
                  "root_acc_induced_only": g2[0], "seg_acc_induced_only": g2[1],
                  "oov_coverage": cov, "oov_coverage_induced_only": cov_ns,
                  "roots": len(morph.roots)}
    table(["Root lexicon", "Root acc. (gold)", "Root+suffix acc. (gold)", "Test OOV words accepted"],
          [["seed dictionary + corpus-induced", pct(g1[0]), pct(g1[1]), pct(cov)],
           ["corpus-induced only (no seed list)", pct(g2[0]), pct(g2[1]), pct(cov_ns)]])
    md(f"Gold set: {len(gold)} hand-segmented words (`data/gold/morph_gold.tsv`). "
       f"Root lexicon size: {len(morph.roots)}.")
    md()
    # morpheme-boundary detection: FST vs transformer subword boundaries
    gold_b = [(w, len(w) - len(s)) for w, r, s in gold if s]
    def bscore(pred_sets):
        tp = fp = fn = 0
        for (w, b), P in zip(gold_b, pred_sets):
            tp += b in P; fn += b not in P; fp += len(P - {b})
        pr, rc = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return pr, rc, 2 * pr * rc / max(1e-9, pr + rc)
    fst_b = []
    for w, _ in gold_b:
        a = morph.analyse(w)
        fst_b.append({len(w) - len(a.suffix)} if a and a.suffix else set())
    rows = [["FST analyser (Module 1)", *(pct(x) for x in bscore(fst_b))]]
    R["morph"]["boundary_fst"] = bscore(fst_b)
    for name, m in mlms.items():
        sets = []
        for w, _ in gold_b:
            pos, cuts = 0, set()
            for piece in m.tok.tokenize(w):
                pos += len(piece.replace("##", "").replace("\u2581", ""))
                cuts.add(pos)
            cuts.discard(len(w))
            sets.append(cuts)
        R["morph"][f"boundary_{name}"] = bscore(sets)
        rows.append([f"{name} subword boundaries (Module 5)", *(pct(x) for x in bscore(sets))])
    md("Root|suffix boundary detection on the gold words (does the segmentation find the morpheme boundary?):")
    md()
    table(["Segmenter", "Boundary precision", "Boundary recall", "F1"], rows)
    ex = [w for w in oov if morph.analyse(w)][:8]
    md("Example analyses of test words never seen in training:")
    md()
    for w in ex:
        md(f"- `{w}` -> {morph.analyse(w)}")
    md()

    # ------------------------------------------------------------ 3 LMs
    md("## 3. Language models (Workstream 4)")
    md("### 3.1 Perplexity on the test split (lower is better)")
    ppl = {k: lm.perplexity(test) for k, lm in lms.items()}
    R["lm_perplexity"] = ppl
    table(["Smoothing", "Unigram", "Bigram", "Trigram"],
          [[n, *(f"{ppl[f'{sm}{o}']:.1f}" if f"{sm}{o}" in ppl else "-" for o in (1, 2, 3))]
           for sm, n in (("laplace", "Laplace (add-1)"), ("addk", "Add-k (k=0.05)"),
                         ("gt", "Good-Turing (SGT) + Katz backoff"), ("kn", "Interpolated Kneser-Ney"))])
    gt = lms["gt3"].gt_info
    md("Simple Good-Turing diagnostics (count-of-counts and smoothed counts r*):")
    md()
    table(["n-gram order", "N1", "N2", "N3", "P(unseen)", "r* for r=1..5"],
          [[m, gt[m]["N1"], gt[m]["N2"], gt[m]["N3"], gt[m]["p_unseen"],
            ", ".join(f"{v}" for v in list(gt[m]["r*"].values())[:5])] for m in sorted(gt)])
    R["gt_info"] = {str(k): v for k, v in gt.items()}
    md("Unigram N1 = 0 because words seen once are folded into <unk> (open-vocabulary training); "
       "for bigrams and trigrams, most of the probability mass Good-Turing reserves for unseen events is visible in P(unseen).")
    md()

    md("### 3.2 Word-level vs morpheme-level LM (innovation)")
    mlm3 = NGramLM.load(MODELS / "lm_morph_kn3.pkl")
    seg_test = [[m for w in s for m in morph.segment(w)] for s in test]
    ppl_morph = mlm3.perplexity(seg_test, per_unit_counts=[len(s) for s in test])
    oov_w = sum(1 for s in test for w in s if w not in lms["kn3"].vocab) / sum(len(s) for s in test)
    oov_m = sum(1 for s in seg_test for w in s if w not in mlm3.vocab) / sum(len(s) for s in seg_test)
    R["morph_lm"] = {"word_ppl": ppl["kn3"], "morph_ppl_per_word": ppl_morph,
                     "word_oov": oov_w, "morph_oov": oov_m}
    table(["Model (KN trigram)", "Tokens are", "OOV (<unk>) rate", "Perplexity per word"],
          [["word LM", "words", pct(oov_w), f"{ppl['kn3']:.1f}"],
           ["morph LM", "root + suffix tags", pct(oov_m), f"{ppl_morph:.1f}"]])
    md("Note: <unk> absorbs probability mass, so lower OOV makes the morph LM's task *harder*; "
       "the comparison that matters for the keyboard is how many words become predictable.")
    md()

    if mlms:
        md("### 3.3 Transformer pseudo-perplexity (Module 5)")
        sub = [s for s in test if 2 <= len(s) <= 25][: max(30, args.mlm_max // 6)]
        rows = []
        for name, m in mlms.items():
            t = time.time()
            pp = m.pseudo_perplexity(sub)
            rows.append([name, f"{pp:.1f}", len(sub), f"{time.time()-t:.1f}s"])
            R.setdefault("mlm_pseudo_ppl", {})[name] = pp
        rows.append(["KN trigram (true perplexity, same sentences)", f"{lms['kn3'].perplexity(sub):.1f}", len(sub), "-"])
        table(["Model", "Pseudo-perplexity per word", "#sentences", "time"], rows)
        md("Pseudo-perplexity uses both left and right context, so it is not directly comparable "
           "with n-gram perplexity; it is reported for completeness.")
        md()

    md("### 3.4 Sentences sampled from the KN trigram model")
    for i in range(3):
        md(f"- {' '.join(lms['kn3'].generate(seed=i))}")
    md()

    # ------------------------------------------------------------ 4 detection
    md("## 4. Error detection (Workstream 3)")
    noisy = build_noisy_set(test, sc.is_valid, seed=2024)
    n_err = sum(len(e["errors"]) for e in noisy)
    n_rw = sum(1 for e in noisy for x in e["errors"] if x["realword"])
    type_counts = Counter(x["type"] for e in noisy for x in e["errors"])
    R["noisy_set"] = {"sentences": len(noisy), "errors": n_err, "realword_errors": n_rw,
                      "types": dict(type_counts)}
    md(f"Synthetic test set: {len(noisy)} test sentences, {n_err} injected errors "
       f"({n_rw} happen to be real words). Error types: "
       + ", ".join(f"{k} {v}" for k, v in type_counts.most_common()) + ".")
    md()

    def detect_eval(flag_fn):
        tp = fp = fn = clean = 0
        for ex in noisy:
            gold_pos = {x["i"] for x in ex["errors"]}
            flags = flag_fn(ex["noisy"])
            for i, t in enumerate(ex["noisy"]):
                if not is_kannada_word(t):
                    continue
                f = i in flags
                if i in gold_pos:
                    tp += f
                    fn += not f
                else:
                    clean += 1
                    fp += f
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        return {"P": p, "R": r, "F1": 2 * p * r / max(1e-9, p + r), "false_alarm_rate": fp / max(1, clean)}

    detectors = {
        "Dictionary lookup only (baseline)": lambda toks: {i for i, t in enumerate(toks) if is_kannada_word(t) and t not in lex},
        "Dictionary + FST morphology": lambda toks: {i for i, t in enumerate(toks) if not sc.is_valid(t)},
    }
    sc_flag = SpellChecker(lex, morph, lms["kn3"], sc.sym, base_cfg())
    detectors["+ 'unknown word' filter (no candidate within distance 1.0)"] = \
        lambda toks: {r.index for r in sc_flag.check_tokens(toks, k=1) if r.flagged}
    sc_rw = SpellChecker(lex, morph, lms["kn3"], sc.sym, base_cfg(realword=tuned.get("realword", True)))
    detectors["+ real-word detection with KN trigram context"] = \
        lambda toks: {r.index for r in sc_rw.check_tokens(toks, k=1) if r.flagged}
    detectors["Auto-correct subset (correction beats 'keep as typed')"] = \
        lambda toks: {r.index for r in sc_rw.check_tokens(toks, k=1) if r.autocorrect}
    rows = []
    for name, fn in detectors.items():
        d = detect_eval(fn)
        R.setdefault("detection", {})[name] = d
        rows.append([name, pct(d["P"]), pct(d["R"]), pct(d["F1"]), pct(d["false_alarm_rate"])])
    table(["Detector", "Precision", "Recall", "F1", "False alarms on correct words"], rows)
    md("The first four rows decide what gets *underlined*; the last row is what the keyboard replaces "
       "automatically - high precision by design, because breaking a correct word costs the user more "
       "than missing a typo.")
    md()

    # ------------------------------------------------------------ 5 candidates
    md("## 5. Candidate retrieval (Modules 1, 3, 4)")
    items = [(ex["noisy"], x["i"], x["gold"], x["type"]) for ex in noisy for x in ex["errors"] if not x["realword"]]
    words = lex.words()
    t = time.time(); sym_char = SymSpellIndex(words, max_edit=2, unit="char"); t_char = time.time() - t
    t = time.time(); tfidf = TfidfRetriever(words); t_tfidf = time.time() - t
    retrievers = {
        "SymSpell, code-point deletes (d<=2)": (lambda w: [c for c, _ in sym_char.lookup(w)], len(sym_char)),
        "SymSpell, AKSHARA deletes (d<=2)": (lambda w: [c for c, _ in sc.sym.lookup(w)], len(sc.sym)),
        "TF-IDF char n-grams + cosine (top 40)": (lambda w: [c for c, _ in tfidf.lookup(w, 40)], tfidf.M.nnz),
    }
    rows = []
    for name, (fn, size) in retrievers.items():
        for with_morph in (False, True):
            t = time.time()
            hit, ncand = 0, 0
            for toks, i, g, _ in items:
                c = set(fn(toks[i]))
                if with_morph:
                    c |= set(sc.morph_candidates(toks[i]))
                hit += g in c
                ncand += len(c)
            ms = 1000 * (time.time() - t) / max(1, len(items))
            label = name + (" + morph-factored" if with_morph else "")
            R.setdefault("retrieval", {})[label] = {"recall": hit / len(items), "avg_candidates": ncand / len(items), "ms": ms}
            rows.append([label, pct(hit / len(items)), f"{ncand/len(items):.1f}", f"{ms:.1f}", size])
    table(["Retriever", "Gold in candidates (%)", "Avg #candidates", "ms / query", "index size"], rows)
    gold_in_lex = sum(1 for _, _, g, _ in items if g in lex) / len(items)
    md(f"{pct(gold_in_lex)}% of the correct words exist in the training lexicon, so this is the ceiling "
       "for any retriever that only looks up whole words. Morphology-factored candidates can go past it "
       "because they generate inflected forms the corpus never contained.")
    md()

    # ------------------------------------------------------------ 6 correction ranking
    md("## 6. Correction ranking - classical vs transformer (Workstream 3 + 4)")
    md(f"Oracle detection, {len(items)} non-word errors. Channel weight beta={cfg.beta}, LM weight lambda={cfg.lam} "
       "(grid-searched on dev).")
    md()
    cand_cache = {toks[i]: sc.candidates(toks[i]) for toks, i, _, _ in items}
    golds = [g for _, _, g, _ in items]
    rows, per_type = [], {}

    # baseline: Norvig-style - unit-cost Levenshtein on code points, then frequency
    ranked = []
    for toks, i, _, _ in items:
        cs = sym_char.lookup(toks[i])
        ranked.append(sorted(((c, 0) for c, _ in cs), key=lambda x: (levenshtein(toks[i], x[0]), -lex.freq(x[0]))))
    m = rank_metrics(ranked, golds)
    rows.append(["Levenshtein (code points) + word frequency  [baseline]", "Module 1", pct(m["top1"]), pct(m["top5"]), f"{m['mrr']:.3f}"])
    R.setdefault("correction", {})["levenshtein_freq"] = m

    def run(label, module, ranker, lm=None, mlm=None, cfgx=None, sub=None):
        s = SpellChecker(lex, morph, lm or lms["kn3"], sc.sym, cfgx or base_cfg(), mlm=mlm)
        its = items if sub is None else items[:sub]
        t = time.time()
        rk = [s.rank(toks, i, cand_cache[toks[i]], ranker) for toks, i, _, _ in its]
        ms = 1000 * (time.time() - t) / max(1, len(its))
        m = rank_metrics(rk, [g for _, _, g, _ in its])
        m["ms_per_word"] = ms
        R["correction"][label] = m
        rows.append([label + (f" (first {len(its)})" if sub else ""), module, pct(m["top1"]), pct(m["top5"]), f"{m['mrr']:.3f}"])
        bt = defaultdict(lambda: [0, 0])
        for (toks, i, g, ty), r in zip(its, rk):
            bt[ty][0] += bool(r and r[0][0] == g)
            bt[ty][1] += 1
        per_type[label] = {k: v[0] / v[1] for k, v in bt.items()}
        return m

    run("Weighted akshara distance only", "Module 1", "distance")
    run("+ unigram LM (noisy channel)", "Module 2", "unigram")
    run("+ Laplace trigram", "Module 2", "ngram", lms["laplace3"])
    run("+ Good-Turing/Katz trigram", "Module 2", "ngram", lms["gt3"])
    best_cls = "+ Kneser-Ney trigram"
    run(best_cls, "Module 2", "ngram", lms["kn3"])
    hybrid_w = {}
    if mlms:
        n = min(len(items), args.mlm_max)
        run("+ Kneser-Ney trigram, same subset", "Module 2", "ngram", lms["kn3"], sub=n)
        dev_noisy = build_noisy_set(dev, sc.is_valid, seed=101)
        dev_items = [(e["noisy"], x["i"], x["gold"]) for e in dev_noisy for x in e["errors"] if not x["realword"]][:200]
    for name, mlm in mlms.items():
        # tune the transformer weight of the hybrid on dev (same protocol as beta / lambda)
        best_w = (-1, 0.5)
        for w in (0.05, 0.1, 0.25, 0.5, 1.0):
            hs = SpellChecker(lex, morph, lms["kn3"], sc.sym, base_cfg(ranker="hybrid", mlm_weight=w), mlm=mlm)
            acc = sum(1 for toks, i, g in dev_items if (r := hs.rank(toks, i, hs.candidates(toks[i]))) and r[0][0] == g) / max(1, len(dev_items))
            if acc > best_w[0]:
                best_w = (acc, w)
        hybrid_w[name] = best_w[1]
        tj = json.loads((MODELS / "tuned.json").read_text())       # the demo / predictor use it
        tj.setdefault("mlm_weight_by_model", {})[name] = best_w[1]
        (MODELS / "tuned.json").write_text(json.dumps(tj, indent=2))
        R.setdefault("hybrid_weight", {})[name] = best_w[1]
        run(f"+ {name} masked LM", "Module 5", "mlm", mlm=mlm, sub=n)
        run(f"+ hybrid KN + {best_w[1]} x {name}", "Modules 2+5", "hybrid", mlm=mlm, sub=n,
            cfgx=base_cfg(mlm_weight=best_w[1]))
    table(["Ranker", "Syllabus", "Top-1 %", "Top-5 %", "MRR"], rows)

    md("Top-1 accuracy by error type:")
    md()
    types = [t for t, _ in type_counts.most_common()]
    show = [k for k in per_type if k in ("Weighted akshara distance only", best_cls) or "masked LM" in k]
    table(["Error type"] + show, [[ty] + [pct(per_type[k].get(ty, 0)) for k in show] for ty in types])

    # ablation: morph candidates
    s_nomorph = SpellChecker(lex, morph, lms["kn3"], sc.sym, base_cfg(use_morph_candidates=False))
    rk = [s_nomorph.rank(toks, i, s_nomorph.candidates(toks[i])) for toks, i, _, _ in items]
    m_nm = rank_metrics(rk, golds)
    R["correction"]["kn3_without_morph_candidates"] = m_nm
    md(f"Ablation: KN ranker **without** morphology-factored candidates -> Top-1 {pct(m_nm['top1'])}% "
       f"(vs {pct(R['correction'][best_cls]['top1'])}% with them).")
    md()

    # end-to-end
    md("### 6.1 End-to-end sentence correction (detection + correction)")
    def e2e(checker, sub=None):
        exs = noisy if sub is None else noisy[:sub]
        before = after = total = fixed = broken = 0
        for ex in exs:
            res = checker.check_tokens(list(ex["noisy"]), k=1)
            for r, o, nz in zip(res, ex["original"], ex["noisy"]):
                if not is_kannada_word(nz):
                    continue
                total += 1
                before += nz == o
                after += r.best == o
                fixed += (nz != o) and (r.best == o)
                broken += (nz == o) and (r.best != o)
        return {"word_acc_before": before / total, "word_acc_after": after / total,
                "errors_fixed": fixed, "new_errors": broken, "sentences": len(exs)}
    rows = []
    sub_n = min(len(noisy), args.mlm_max)
    systems = [("KN trigram (non-word only)", sc_flag, None), ("KN trigram + real-word", sc_rw, None)]
    if mlms:
        systems.append(("KN trigram + real-word", sc_rw, sub_n))
    systems += [(f"hybrid KN + {hybrid_w[n]} x {n}", SpellChecker(lex, morph, lms["kn3"], sc.sym,
                 base_cfg(ranker="hybrid", mlm_weight=hybrid_w[n], realword=tuned.get("realword", True)), mlm=m), sub_n)
                for n, m in mlms.items()]
    for label, chk, sub in systems:
        d = e2e(chk, sub)
        R.setdefault("end_to_end", {})[f"{label} [{d['sentences']}]"] = d
        rows.append([label, d["sentences"], pct(d["word_acc_before"]), pct(d["word_acc_after"]), d["errors_fixed"], d["new_errors"]])
    table(["System", "#sentences", "Word acc. before", "Word acc. after", "Errors fixed", "Correct words broken"], rows)

    # ------------------------------------------------------------ 7 next word
    md("## 7. Next-word prediction & keystroke savings (Workstream 4 + 5)")
    nw = build_nextword_set(test)
    prefix = PrefixIndex(lex.counts)
    md(f"{len(nw)} (context -> next word) pairs from test sentences; "
       f"{pct(sum(1 for x in nw if x['gold'] in lex)/len(nw))}% of the gold next words occur in the training lexicon.")
    md()
    rows = []
    for key, label in (("laplace3", "Laplace trigram"), ("gt3", "Good-Turing/Katz trigram"),
                       ("kn2", "Kneser-Ney bigram"), ("kn3", "Kneser-Ney trigram")):
        t = time.time()
        rk = [lms[key].next_words(x["context"], 10) for x in nw]
        m = rank_metrics(rk, [x["gold"] for x in nw])
        m["ms"] = 1000 * (time.time() - t) / len(nw)
        R.setdefault("nextword", {})[label] = m
        rows.append([label, "Module 2", pct(m["top1"]), pct(m["top5"]), f"{m['mrr']:.3f}", f"{m['ms']:.1f}"])
    if mlms:
        sub = nw[: args.mlm_max]
        rk = [lms["kn3"].next_words(x["context"], 10) for x in sub]
        m = rank_metrics(rk, [x["gold"] for x in sub])
        rows.append([f"Kneser-Ney trigram (same first {len(sub)})", "Module 2", pct(m["top1"]), pct(m["top5"]), f"{m['mrr']:.3f}", "-"])
    for name, mlm in mlms.items():
        sub = nw[: args.mlm_max]
        t = time.time()
        rk = [mlm.next_words(x["context"], 10, candidates=[w for w, _ in lms["kn3"].next_words(x["context"], 30)]) for x in sub]
        m = rank_metrics(rk, [x["gold"] for x in sub]); m["ms"] = 1000 * (time.time() - t) / len(sub)
        R["nextword"][f"{name} rerank"] = m
        rows.append([f"{name}: rerank KN top-30 (first {len(sub)})", "Module 5", pct(m["top1"]), pct(m["top5"]), f"{m['mrr']:.3f}", f"{m['ms']:.1f}"])
        t = time.time()
        rk = [mlm.next_words(x["context"], 10) for x in sub]
        m = rank_metrics(rk, [x["gold"] for x in sub]); m["ms"] = 1000 * (time.time() - t) / len(sub)
        R["nextword"][f"{name} generate"] = m
        rows.append([f"{name}: [MASK] fill, whole-word tokens (first {len(sub)})", "Module 5", pct(m["top1"]), pct(m["top5"]), f"{m['mrr']:.3f}", f"{m['ms']:.1f}"])
    table(["Predictor", "Syllabus", "Top-1 %", "Top-5 %", "MRR", "ms / prediction"], rows)

    md("**Keystroke Savings Rate (KSR)** - simulated typist: types the word code point by code point and taps "
       "a suggestion as soon as the word appears in the 3-slot suggestion bar (next-word + completion).")
    md()

    def ksr(suggest, sents):
        typed = total = 0
        for s in sents:
            for j, w in enumerate(s):
                total += len(w) + 1
                ctx = s[:j]
                cost = len(w) + 1
                for p in range(0, len(w)):
                    if w in [c for c, _ in suggest(ctx, w[:p])]:
                        cost = p + 1
                        break
                typed += cost
        return 1 - typed / max(1, total)

    ksr_sents = [s for s in test if 3 <= len(s) <= 20][: args.ksr_sents]
    rows = []

    def ngram_suggest(lm):
        def f(ctx, partial):
            out = lm.next_words(ctx, 3, partial, prefix)
            if partial and len(out) < 3:
                have = {w for w, _ in out}
                out += [(w, 0) for w in prefix.get(partial) if w not in have][: 3 - len(out)]
            return out
        return f
    def freq_suggest(ctx, partial):
        return [(w, 0) for w in (prefix.get(partial) if partial else lms["kn1"].top_unigrams)[:3]]
    for label, fn in (("Frequency-only completion (no LM)", freq_suggest),
                      ("Laplace trigram", ngram_suggest(lms["laplace3"])),
                      ("Kneser-Ney trigram", ngram_suggest(lms["kn3"]))):
        v = ksr(fn, ksr_sents)
        R.setdefault("ksr", {})[label] = v
        rows.append([label, len(ksr_sents), pct(v)])
    if mlms:
        sub = ksr_sents[: max(10, args.ksr_sents // 4)]
        v = ksr(ngram_suggest(lms["kn3"]), sub)
        rows.append([f"Kneser-Ney trigram (same {len(sub)})", len(sub), pct(v)])
    for name, mlm in mlms.items():
        sub = ksr_sents[: max(10, args.ksr_sents // 4)]
        def mlm_suggest(ctx, partial, mlm=mlm):
            cands = [w for w, _ in lms["kn3"].next_words(ctx, 15, partial, prefix)] + prefix.get(partial)[:10] if partial else \
                    [w for w, _ in lms["kn3"].next_words(ctx, 15)]
            return mlm.next_words(ctx, 3, partial, candidates=cands) if cands else []
        v = ksr(mlm_suggest, sub)
        R["ksr"][f"{name} rerank"] = v
        rows.append([f"{name} rerank", len(sub), pct(v)])
    table(["Suggestion engine", "#sentences", "KSR %"], rows)

    # ------------------------------------------------------------ write
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "results.json").write_text(json.dumps(R, ensure_ascii=False, indent=2, default=float))
    (REPORTS / "RESULTS.md").write_text("\n".join(MD), encoding="utf-8")
    print("\nwrote reports/RESULTS.md and reports/results.json")


if __name__ == "__main__":
    main()
