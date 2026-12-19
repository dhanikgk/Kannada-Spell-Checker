"""Build / save / load every component in one place (used by scripts and the app)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from .candidates import SymSpellIndex
from .corpus import Lexicon, read_lines, words_of
from .corrector import CorrectorConfig, SpellChecker
from .morphology import MorphAnalyzer, induce_roots, load_seed_roots
from .ngram import NGramLM, PrefixIndex

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def load_split(name: str, processed: Path = DATA / "processed") -> List[List[str]]:
    return [words_of(s) for s in read_lines(processed / f"{name}.txt")]


class Engine:
    """Everything the keyboard / predictor needs, loaded from models/."""

    def __init__(self, models_dir: Path = MODELS, mlm_name: Optional[str] = None,
                 lm_name: str = "lm_kn3.pkl"):
        t = time.time()
        models_dir = Path(models_dir)
        self.lexicon = Lexicon.load_tsv(models_dir / "lexicon.tsv")
        self.morph = MorphAnalyzer.load(models_dir / "roots.tsv")
        self.lm = NGramLM.load(models_dir / lm_name)
        tuned = json.loads((models_dir / "tuned.json").read_text()) if (models_dir / "tuned.json").exists() else {}
        cfg = CorrectorConfig(**{k: v for k, v in tuned.items() if k in CorrectorConfig.__dataclass_fields__})
        self.symspell = SymSpellIndex(self.lexicon.words())
        self.prefix = PrefixIndex(self.lexicon.counts)
        self.mlm = None
        if mlm_name:
            from .transformer_lm import MaskedLMScorer
            self.mlm = MaskedLMScorer(mlm_name)
        if mlm_name:
            w = tuned.get("mlm_weight_by_model", {}).get(Path(mlm_name).name if Path(mlm_name).exists() else mlm_name)
            if w is not None:
                cfg.mlm_weight = w
        self.checker = SpellChecker(self.lexicon, self.morph, self.lm, self.symspell, cfg, mlm=self.mlm)
        from .phonetic import PhoneticTyper
        self.phonetic = PhoneticTyper(self.lexicon.counts)
        # personal dictionary ("Add to dictionary") survives restarts
        self.user_dict_path = Path(models_dir) / "user_dict.txt"
        if self.user_dict_path.exists():
            for w in self.user_dict_path.read_text(encoding="utf-8").split():
                self.checker.learn(w)
        self.load_seconds = round(time.time() - t, 2)

    def learn(self, word: str):
        if word in self.checker.user_words:
            return
        self.checker.learn(word)
        self.prefix = PrefixIndex(self.lexicon.counts)
        from .phonetic import loose_key_kn
        k = loose_key_kn(word)
        self.phonetic.by_key.setdefault(k, []).insert(0, word)
        with open(self.user_dict_path, "a", encoding="utf-8") as fh:
            fh.write(word + "\n")

    # keyboard helpers ---------------------------------------------------------
    def suggest(self, context: List[str], partial: str = "", k: int = 3, engine: str = "ngram"):
        if engine == "mlm" and self.mlm is not None:
            cands = [w for w, _ in self.lm.next_words(context, 30, partial, self.prefix)]
            if partial:
                cands += self.prefix.get(partial)[:20]
            return self.mlm.next_words(context, k, partial, candidates=cands or None)
        out = self.lm.next_words(context, k, partial, self.prefix)
        if partial and len(out) < k:   # complete with frequent words for the prefix
            have = {w for w, _ in out}
            out += [(w, -99.0) for w in self.prefix.get(partial) if w not in have][: k - len(out)]
        return out


ALL_LMS = [(sm, o) for sm in ("laplace", "addk", "gt", "kn") for o in (1, 2, 3)]
BIG_LMS = [("laplace", 3), ("gt", 3), ("kn", 1), ("kn", 2), ("kn", 3)]


def build_models(train: List[List[str]], seed_roots_path: Path = DATA / "seed_roots.txt",
                 models_dir: Path = MODELS, lexicon_min_count: int = 1, log=print,
                 lms=ALL_LMS, morph_lm: bool = True) -> Dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    t = time.time()
    lex = Lexicon.from_sentences(train, min_count=lexicon_min_count)
    Lexicon({w: c for w, c in lex.counts.items() if c >= lexicon_min_count}).save_tsv(models_dir / "lexicon.tsv")
    info["lexicon_size"] = len(lex.words())
    seeds = load_seed_roots(seed_roots_path) if Path(seed_roots_path).exists() else []
    roots = induce_roots(lex.counts, seeds)
    morph = MorphAnalyzer(roots)
    morph.save_roots(models_dir / "roots.tsv")
    info["roots"] = len(roots)
    log(f"lexicon {info['lexicon_size']} words, {len(roots)} roots  ({time.time() - t:.1f}s)")
    for old in models_dir.glob("lm_*.pkl"):
        old.unlink()                           # never mix models from different corpora
    for sm, order in lms:
        t = time.time()
        lm = NGramLM(order, sm).fit(train)
        lm.save(models_dir / f"lm_{sm}{order}.pkl")
        log(f"  LM {sm:7s} order {order}  ({time.time() - t:.1f}s)")
        del lm
    if morph_lm:   # morpheme-level LM (root + suffix tokens)
        seg_train = [[m for w in s for m in morph.segment(w)] for s in train]
        NGramLM(3, "kn").fit(seg_train).save(models_dir / "lm_morph_kn3.pkl")
        log("  LM morph-KN order 3")
    return info
