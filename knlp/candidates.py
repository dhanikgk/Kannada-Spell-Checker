"""
Workstream 3 (Correction) - candidate generation / retrieval.

Syllabus: Module 4 - Information retrieval: indexing (inverted index),
          Module 3 - TF-IDF weighting, cosine similarity,
          Module 1 - edit distance.

Two retrieval engines, compared in the report (candidate recall@k, latency):

  SymSpellIndex  : symmetric-delete inverted index (Garbe 2012). Every lexicon word is
                   indexed under all strings obtainable by deleting <= d units.
                   A query is expanded the same way; hits are verified by edit distance.
                   *Innovation*: unit = AKSHARA instead of code point, so one Kannada
                   typo (vowel-sign, aspiration, gemination, anusvara) = one unit.
  TfidfRetriever : char n-gram TF-IDF vectors + cosine similarity (vector space model).
"""
from __future__ import annotations

import collections
from itertools import combinations
from typing import Dict, Iterable, List, Sequence, Tuple

from .akshara import aksharas
from .errormodel import levenshtein


class SymSpellIndex:
    def __init__(self, words: Iterable[str], max_edit: int = 2, unit: str = "akshara",
                 prefix_len: int = 10):
        assert unit in ("akshara", "char")
        self.max_edit, self.unit, self.prefix_len = max_edit, unit, prefix_len
        self.deletes: Dict[Tuple[str, ...], List[str]] = collections.defaultdict(list)
        self.words = set()
        for w in words:
            self.add(w)

    def _units(self, w: str) -> Tuple[str, ...]:
        u = tuple(aksharas(w)) if self.unit == "akshara" else tuple(w)
        return u[: self.prefix_len]

    def _variants(self, units: Tuple[str, ...]):
        n = len(units)
        yield units
        max_d = min(self.max_edit, max(0, n - 1))
        for d in range(1, max_d + 1):
            for idx in combinations(range(n), d):
                s = set(idx)
                yield tuple(u for i, u in enumerate(units) if i not in s)

    def add(self, w: str):
        if w in self.words:
            return
        self.words.add(w)
        for v in self._variants(self._units(w)):
            self.deletes[v].append(w)

    def lookup(self, term: str, max_edit: int | None = None) -> List[Tuple[str, int]]:
        max_edit = self.max_edit if max_edit is None else max_edit
        q = self._units(term)
        full_q = tuple(aksharas(term)) if self.unit == "akshara" else tuple(term)
        seen, out = set(), []
        for v in self._variants(q):
            for w in self.deletes.get(v, ()):
                if w in seen:
                    continue
                seen.add(w)
                wu = tuple(aksharas(w)) if self.unit == "akshara" else tuple(w)
                if abs(len(wu) - len(full_q)) > max_edit:
                    continue
                d = levenshtein(full_q, wu)
                if d <= max_edit:
                    out.append((w, d))
        out.sort(key=lambda x: x[1])
        return out

    def __len__(self):
        return len(self.deletes)


class TfidfRetriever:
    """Character n-gram TF-IDF + cosine (scikit-learn)."""

    def __init__(self, words: Sequence[str], ngram_range=(1, 3)):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.words = list(words)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, sublinear_tf=True)
        self.M = self.vec.fit_transform(self.words)          # rows are L2-normalised

    def lookup(self, term: str, k: int = 20) -> List[Tuple[str, float]]:
        q = self.vec.transform([term])
        sims = (self.M @ q.T).toarray().ravel()               # cosine similarity
        if k >= len(sims):
            idx = sims.argsort()[::-1]
        else:
            import numpy as np
            idx = np.argpartition(-sims, k)[:k]
            idx = idx[np.argsort(-sims[idx])]
        return [(self.words[i], float(sims[i])) for i in idx[:k]]
