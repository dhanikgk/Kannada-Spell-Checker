"""
Workstream 3 (Correction) - detection + candidate ranking (noisy channel).

    best = argmax_c   log P(w | c)            (error/channel model, errormodel.py)
                    + λ · log P(c | context)    (language model: n-gram OR MuRIL)

Detection levels (compared in the report):
    dict          : flag every word not in the frequency lexicon   (the naive baseline)
    dict+morph    : ... unless the FST analyser accepts it as ROOT + valid suffixes
    +realword     : additionally flag known words when a very close word is far
                    more probable in context (catches ಮನೆಗೆ/ಮನಗೆ style real-word slips)

Candidate sources (union, then re-scored with the weighted akshara distance):
    1. akshara SymSpell over the word lexicon
    2. *morphology-factored* candidates:
         a) suffix chain intact, root misspelled  -> correct the root, re-inflect
         b) root intact, suffix misspelled        -> nearest valid suffix surfaces
       so the correction can be a surface form never seen in the corpus.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .akshara import aksharas, is_kannada_word, tokenize
from .candidates import SymSpellIndex, TfidfRetriever
from .corpus import Lexicon
from .errormodel import channel_logprob, levenshtein, weighted_distance
from .morphology import MorphAnalyzer
from .ngram import UNK, NGramLM


@dataclass
class CorrectorConfig:
    detection: str = "dict+morph"        # dict | dict+morph
    realword: bool = False
    realword_margin: float = 3.0         # log-prob margin to flag a real-word error
    ranker: str = "ngram"                # distance | unigram | ngram | mlm | hybrid
    beta: float = 3.0                    # channel sharpness
    lam: float = 1.0                     # LM weight
    mlm_weight: float = 0.5              # for hybrid
    max_candidates: int = 25
    max_distance: float = 1.6
    use_morph_candidates: bool = True
    retriever: str = "symspell"          # symspell | symspell-char | tfidf
    unseen_valid_share: float = 0.3      # pseudo-count of an unseen but morph-valid word
    unseen_invalid_share: float = 0.05   # pseudo-count of an unseen, unanalysable word
    keep_original: bool = True           # the typed word competes as a candidate
    unknown_threshold: float = 1.0       # no candidate closer than this -> 'unknown' word
                                         # (likely a rare name / new word), not flagged


@dataclass
class TokenResult:
    token: str
    index: int
    is_word: bool
    flagged: bool = False
    reason: str = ""
    suggestions: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def autocorrect(self) -> bool:
        """confident enough to replace the word automatically"""
        return self.flagged and self.reason in ("non-word", "real-word") and bool(self.suggestions)

    @property
    def best(self) -> str:
        return self.suggestions[0][0] if self.autocorrect else self.token


class SpellChecker:
    def __init__(self, lexicon: Lexicon, morph: MorphAnalyzer, lm: NGramLM,
                 symspell: SymSpellIndex | None = None, config: CorrectorConfig | None = None,
                 mlm=None, symspell_char: SymSpellIndex | None = None,
                 tfidf: TfidfRetriever | None = None):
        self.lex, self.morph, self.lm = lexicon, morph, lm
        self.cfg = config or CorrectorConfig()
        self.sym = symspell or SymSpellIndex(lexicon.words())
        self.sym_char, self.tfidf = symspell_char, tfidf
        self.mlm = mlm
        self._unk_tokens = sum(c for w, c in lexicon.counts.items() if w not in lm.vocab) or 1
        self._valid_cache: Dict[str, bool] = {}
        self.user_words: set = set()        # personal dictionary ("add to dictionary")

    def learn(self, word: str):
        """Keyboard 'Add to dictionary': the word is accepted and also becomes a
        candidate for future corrections and completions."""
        self.user_words.add(word)
        self.lex.counts[word] += 1
        self.sym.add(word)
        self._valid_cache.pop(word, None)

    # ------------------------------------------------------------ detection
    def is_valid(self, w: str) -> bool:
        if not is_kannada_word(w):
            return True
        if w in self._valid_cache:
            return self._valid_cache[w]
        ok = w in self.lex
        if not ok and self.cfg.detection == "dict+morph":
            ok = self.morph.is_valid(w)
        self._valid_cache[w] = ok
        return ok

    # ------------------------------------------------------------ candidates
    def candidates(self, w: str) -> List[Tuple[str, float]]:
        pool = set()
        if self.cfg.retriever == "tfidf" and self.tfidf is not None:
            pool.update(c for c, _ in self.tfidf.lookup(w, 40))
        elif self.cfg.retriever == "symspell-char" and self.sym_char is not None:
            pool.update(c for c, _ in self.sym_char.lookup(w))
        else:
            pool.update(c for c, _ in self.sym.lookup(w))
        if self.cfg.use_morph_candidates:
            pool.update(self.morph_candidates(w))
        pool.discard(w)
        scored = []
        for c in pool:
            d = weighted_distance(w, c, max_dist=self.cfg.max_distance)
            if d <= self.cfg.max_distance:
                scored.append((c, d))
        scored.sort(key=lambda x: (x[1], -self.lex.freq(x[0])))
        return scored[: self.cfg.max_candidates]

    def morph_candidates(self, w: str, max_root_edit: int = 1) -> List[str]:
        out = []
        m = self.morph
        L = len(w)
        # (a) known suffix, misspelled root -> fix root with SymSpell over roots
        for k in range(1, min(m.max_suffix_len, L - 2) + 1):
            surf = w[L - k:]
            if surf not in m.index:
                continue
            stem = w[: L - k]
            for p, _ in m.index[surf]:
                guess = stem + p["strip"]
                if m.is_root(guess):
                    continue
                for r, _d in self._root_index().lookup(guess, max_edit=max_root_edit):
                    out.extend(m.generate(r, surf))
        # (b) known root stem, misspelled suffix -> nearest suffix surfaces
        sidx = m.stem_index()
        A = aksharas(w)
        for i in range(2, L):
            stem = w[:i]
            if stem not in sidx:
                continue
            rest = w[i:]
            for root, p in sidx[stem][:3]:
                for surf, _g in p["suffixes"]:
                    if abs(len(surf) - len(rest)) <= 2 and levenshtein(surf, rest) <= 2:
                        out.append(stem + surf)
        return list(dict.fromkeys(out))[:60]

    def _root_index(self) -> SymSpellIndex:
        if not hasattr(self, "_rootsym"):
            self._rootsym = SymSpellIndex([r for r, c in self.morph.roots.items() if c >= 2], max_edit=1)
        return self._rootsym

    # --------------------------------------------------------------- ranking
    def _word_logprob(self, c: str, hist: Sequence[str]) -> float:
        if c in self.lm.vocab or c in self.lm.unk_counts:
            return self.lm.word_logprob(c, hist)
        # never seen in training: a morphologically valid form is far more
        # plausible than a random string
        share = self.cfg.unseen_valid_share if self.morph.is_valid(c) else self.cfg.unseen_invalid_share
        return self.lm.word_logprob(c, hist, unseen_share=share)

    def context_score(self, toks: Sequence[str], i: int, c: str) -> float:
        n = self.lm.order
        left = list(toks[max(0, i - (n - 1)): i])
        s = self._word_logprob(c, left)
        right = toks[i + 1: i + n]
        hist = left + [c]
        for r in right:
            s += self.lm.logprob(r, hist[-(n - 1):])
            hist.append(r)
        return s

    def rank(self, toks: Sequence[str], i: int, cands: List[Tuple[str, float]],
             ranker: str | None = None) -> List[Tuple[str, float]]:
        ranker = ranker or self.cfg.ranker
        w = toks[i]
        if not cands:
            return []
        if ranker == "distance":
            return [(c, -d) for c, d in cands]
        chan = [-0.05 if c == w else -self.cfg.beta * d - 0.5 for c, d in cands]
        if ranker == "unigram":
            lm = [self._word_logprob(c, []) for c, _ in cands]
        elif ranker == "ngram":
            lm = [self.context_score(toks, i, c) for c, _ in cands]
        elif ranker in ("mlm", "hybrid"):
            if self.mlm is None:
                raise RuntimeError("MLM ranker requested but no transformer model loaded")
            left = [t for t in toks[max(0, i - 30): i]]
            right = [t for t in toks[i + 1: i + 30]]
            mlm = self.mlm.score_slot(left, [c for c, _ in cands], right)
            if ranker == "mlm":
                lm = mlm
            else:
                ng = [self.context_score(toks, i, c) for c, _ in cands]
                lm = [a + self.cfg.mlm_weight * b for a, b in zip(ng, mlm)]
        else:
            raise ValueError(ranker)
        scored = [(c, ch + self.cfg.lam * l) for (c, _), ch, l in zip(cands, chan, lm)]
        scored.sort(key=lambda x: -x[1])
        return scored

    # ------------------------------------------------------------ pipeline
    def check_tokens(self, toks: List[str], k: int = 5) -> List[TokenResult]:
        res = []
        for i, t in enumerate(toks):
            isw = is_kannada_word(t)
            r = TokenResult(t, i, isw)
            if isw and t in self.user_words:
                pass
            elif isw and not self.is_valid(t):
                cands = self.candidates(t)
                if not cands or cands[0][1] > self.cfg.unknown_threshold:
                    r.reason = "unknown"            # shown softly in the UI, not counted as error
                    r.suggestions = self.rank(toks, i, cands)[:k]
                else:
                    keep = self.cfg.keep_original and self.cfg.ranker != "distance"
                    ranked = self.rank(toks, i, cands + ([(t, 0.0)] if keep else []))
                    r.flagged = True
                    r.suggestions = [x for x in ranked if x[0] != t][:k]
                    if ranked and ranked[0][0] == t:
                        r.reason = "uncertain"      # underline, but typed word is as likely as any fix
                    else:
                        r.reason = "non-word"
            elif isw and self.cfg.realword and self.lex.freq(t) < 50:
                rw = self._realword(toks, i)
                if rw:
                    r.flagged, r.reason, r.suggestions = True, "real-word", rw[:k]
            res.append(r)
        return res

    def _realword(self, toks, i) -> List[Tuple[str, float]]:
        w = toks[i]
        cands = [(c, d) for c, d in self.candidates(w) if d <= 0.45 and c in self.lex]
        if not cands:
            return []
        ranked = self.rank(toks, i, cands + [(w, 0.0)])
        own = next(s for c, s in ranked if c == w)
        if ranked[0][0] != w and ranked[0][1] - own > self.cfg.realword_margin:
            return [x for x in ranked if x[0] != w]
        return []

    def correct(self, text: str) -> Tuple[str, List[TokenResult]]:
        toks = tokenize(text)
        res = self.check_tokens(toks)
        out, pos = [], 0
        for r in res:   # rebuild text preserving original spacing
            j = text.find(r.token, pos)
            out.append(text[pos:j])
            out.append(r.best)
            pos = j + len(r.token)
        out.append(text[pos:])
        return "".join(out), res
