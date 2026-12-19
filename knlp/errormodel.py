"""
Workstream 3 (Correction) - Kannada-aware error (channel) model.

Syllabus: Module 1 - Spelling error detection & correction, minimum edit distance.

Innovation: edit distance over AKSHARAS with linguistically-weighted costs.
A substitution between two aksharas costs less when the change is a typical
Kannada typing / spelling confusion:

    vowel length          ಿ ↔ ೀ , ು ↔ ೂ , ೆ ↔ ೇ , ೊ ↔ ೋ , ಅ ↔ ಆ      0.30
    aspiration            ಕ ↔ ಖ , ದ ↔ ಧ , ಬ ↔ ಭ ...                   0.35
    sibilants             ಶ ↔ ಷ ↔ ಸ                                   0.35
    retroflex / dental    ಟ ↔ ತ , ಣ ↔ ನ , ಳ ↔ ಲ ...                   0.40
    gemination            ಕ ↔ ಕ್ಕ  (doubled consonant dropped/added)    0.35
    anusvara              ಸಂ ↔ ಸ                                       0.40
    voicing               ಕ ↔ ಗ , ತ ↔ ದ ...                            0.60
    anything else                                                      1.00

The probability of a typo is modelled as  P(typo | intended) ∝ exp(-β · d).
The same confusion tables drive the synthetic typo generator used to build
the evaluation set, so the error model and the test set are defined together
and their assumptions are visible in one place.
"""
from __future__ import annotations

import random
from functools import lru_cache
from typing import Dict, List, Sequence, Tuple

from .akshara import (ANUSVARA, CONSONANTS, VIRAMA, AksharaParts, aksharas, compose,
                      decompose)

ASPIRATION = [("ಕ", "ಖ"), ("ಗ", "ಘ"), ("ಚ", "ಛ"), ("ಜ", "ಝ"), ("ಟ", "ಠ"), ("ಡ", "ಢ"),
              ("ತ", "ಥ"), ("ದ", "ಧ"), ("ಪ", "ಫ"), ("ಬ", "ಭ")]
RETROFLEX = [("ಟ", "ತ"), ("ಠ", "ಥ"), ("ಡ", "ದ"), ("ಢ", "ಧ"), ("ಣ", "ನ"), ("ಳ", "ಲ"), ("ಳ", "ೞ"), ("ರ", "ಱ")]
SIBILANT = [("ಶ", "ಷ"), ("ಶ", "ಸ"), ("ಷ", "ಸ")]
VOICING = [("ಕ", "ಗ"), ("ಚ", "ಜ"), ("ಟ", "ಡ"), ("ತ", "ದ"), ("ಪ", "ಬ")]
NASAL = [("ಙ", "ನ"), ("ಞ", "ನ"), ("ಣ", "ಮ"), ("ನ", "ಮ")]
GLYPH = [("ಘ", "ಫ"), ("ಮ", "ಯ"), ("ಪ", "ಷ"), ("ವ", "ಪ")]   # visually similar glyphs

CONS_COST: Dict[Tuple[str, str], float] = {}
for pairs, cost in ((ASPIRATION, 0.35), (SIBILANT, 0.35), (RETROFLEX, 0.40),
                    (VOICING, 0.60), (NASAL, 0.55), (GLYPH, 0.60)):
    for a, b in pairs:
        CONS_COST[(a, b)] = CONS_COST[(b, a)] = min(cost, CONS_COST.get((a, b), 9))

VOWEL_PAIRS_LEN = [("a", "aa"), ("i", "ii"), ("u", "uu"), ("e", "ee"), ("o", "oo"),
                   ("e", "ai"), ("o", "au"), ("R", "RR")]
VOWEL_PAIRS_NEAR = [("i", "e"), ("u", "o"), ("ii", "ee"), ("uu", "oo"), ("a", "e"), ("R", "u")]
VOWEL_COST: Dict[Tuple[str, str], float] = {}
for pairs, cost in ((VOWEL_PAIRS_LEN, 0.30), (VOWEL_PAIRS_NEAR, 0.50)):
    for a, b in pairs:
        VOWEL_COST[(a, b)] = VOWEL_COST[(b, a)] = cost

INS_DEL_COST = 1.0
TRANSPOSE_COST = 0.8


def cons_cost(a: str, b: str) -> float:
    return 0.0 if a == b else CONS_COST.get((a, b), 1.0)


def vowel_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a == "" or b == "":          # vowel vs. dead consonant (virama)
        return 0.5
    return VOWEL_COST.get((a, b), 0.7)


def _cluster_cost(x: Tuple[str, ...], y: Tuple[str, ...]) -> float:
    if x == y:
        return 0.0
    if len(x) == len(y):
        return min(1.0, sum(cons_cost(a, b) for a, b in zip(x, y)))
    if abs(len(x) - len(y)) == 1:
        short, long_ = (x, y) if len(x) < len(y) else (y, x)
        # gemination: ಕ vs ಕ್ಕ  /  ನ್ನ vs ನ
        if len(long_) >= 2 and long_[0] == long_[1] and short == long_[1:]:
            return 0.35
        if len(long_) >= 2 and long_[-1] == long_[-2] and short == long_[:-1]:
            return 0.35
        # one member of a conjunct dropped (ಕ್ರ -> ಕ)
        for i in range(len(long_)):
            if long_[:i] + long_[i + 1:] == short:
                return 0.6
    return 1.0


@lru_cache(maxsize=500_000)
def akshara_sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    pa, pb = decompose(a), decompose(b)
    if pa.independent and pb.independent:
        return min(1.0, vowel_cost(pa.vowel, pb.vowel) + (0.4 if pa.modifier != pb.modifier else 0))
    if pa.independent != pb.independent or not pa.consonants or not pb.consonants:
        return 1.0
    c = _cluster_cost(pa.consonants, pb.consonants)
    c += vowel_cost(pa.vowel, pb.vowel)
    if pa.modifier != pb.modifier:
        c += 0.4
    return min(1.0, c)


def weighted_distance(w: str, c: str, max_dist: float | None = None) -> float:
    """Weighted Damerau-Levenshtein distance between two words over aksharas."""
    A, B = aksharas(w), aksharas(c)
    n, m = len(A), len(B)
    prev2 = None
    prev = [j * INS_DEL_COST for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [i * INS_DEL_COST] + [0.0] * m
        row_min = cur[0]
        for j in range(1, m + 1):
            v = min(prev[j] + INS_DEL_COST, cur[j - 1] + INS_DEL_COST,
                    prev[j - 1] + akshara_sub_cost(A[i - 1], B[j - 1]))
            if prev2 is not None and i > 1 and j > 1 and A[i - 1] == B[j - 2] and A[i - 2] == B[j - 1]:
                v = min(v, prev2[j - 2] + TRANSPOSE_COST)
            cur[j] = v
            row_min = min(row_min, v)
        if max_dist is not None and row_min > max_dist:
            return row_min
        prev2, prev = prev, cur
    return prev[m]


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Plain unit-cost Levenshtein (baseline: what generic spell checkers use)."""
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


def channel_logprob(typo: str, intended: str, beta: float = 3.0) -> float:
    if typo == intended:
        return -0.05   # P(no error) ~ 0.95
    return -beta * weighted_distance(typo, intended) - 0.5


# ---------------------------------------------------------------------------
# Synthetic typo generator (realistic Kannada noise)
# ---------------------------------------------------------------------------
_CONS_ALT: Dict[str, List[str]] = {}
for (a, b), cost in CONS_COST.items():
    if cost <= 0.45:
        _CONS_ALT.setdefault(a, []).append(b)
_VOWEL_LEN_ALT: Dict[str, List[str]] = {}
for a, b in VOWEL_PAIRS_LEN:
    _VOWEL_LEN_ALT.setdefault(a, []).append(b)
    _VOWEL_LEN_ALT.setdefault(b, []).append(a)

ERROR_TYPES = {                      # weight
    "vowel_length": 0.22, "aspiration_or_place": 0.22, "gemination": 0.12,
    "anusvara": 0.05, "vowel_drop": 0.07, "akshara_delete": 0.09,
    "akshara_duplicate": 0.05, "transpose": 0.08, "random_consonant": 0.10,
}


def _replace_parts(p: AksharaParts, consonants=None, vowel=None, modifier=None) -> str:
    return compose(consonants if consonants is not None else p.consonants,
                   vowel if vowel is not None else p.vowel,
                   modifier if modifier is not None else p.modifier)


def corrupt_word(word: str, rnd: random.Random, kind: str | None = None) -> Tuple[str, str]:
    """Return (typo, error_type). May return the word unchanged if no op applies."""
    aks = aksharas(word)
    if len(aks) < 2:
        return word, "none"
    kinds = list(ERROR_TYPES)
    for _ in range(10):
        k = kind or rnd.choices(kinds, weights=[ERROR_TYPES[x] for x in kinds])[0]
        i = rnd.randrange(len(aks))
        p = decompose(aks[i])
        new = list(aks)
        if k == "vowel_length" and p.vowel in _VOWEL_LEN_ALT and (p.consonants or p.independent):
            if p.independent:
                new[i] = compose((), rnd.choice(_VOWEL_LEN_ALT[p.vowel]), p.modifier)
            else:
                new[i] = _replace_parts(p, vowel=rnd.choice(_VOWEL_LEN_ALT[p.vowel]))
        elif k == "aspiration_or_place" and p.consonants:
            j = rnd.randrange(len(p.consonants))
            alts = _CONS_ALT.get(p.consonants[j])
            if not alts:
                continue
            cs = list(p.consonants)
            cs[j] = rnd.choice(alts)
            new[i] = _replace_parts(p, consonants=tuple(cs))
        elif k == "gemination" and p.consonants and i > 0:
            cs = p.consonants
            if len(cs) >= 2 and cs[0] == cs[1]:
                new[i] = _replace_parts(p, consonants=cs[1:])            # drop doubling
            elif len(cs) == 1:
                new[i] = _replace_parts(p, consonants=(cs[0], cs[0]))    # add doubling
            else:
                continue
        elif k == "anusvara" and p.consonants:
            new[i] = _replace_parts(p, modifier="" if p.modifier == ANUSVARA else ANUSVARA)
        elif k == "vowel_drop" and p.consonants and p.vowel not in ("a", ""):
            new[i] = _replace_parts(p, vowel="a")
        elif k == "akshara_delete" and len(aks) >= 3:
            del new[i]
        elif k == "akshara_duplicate":
            new.insert(i, aks[i])
        elif k == "transpose" and i < len(aks) - 1 and aks[i] != aks[i + 1]:
            new[i], new[i + 1] = new[i + 1], new[i]
        elif k == "random_consonant" and p.consonants:
            cs = list(p.consonants)
            cs[-1] = rnd.choice(CONSONANTS[:35])
            new[i] = _replace_parts(p, consonants=tuple(cs))
        else:
            continue
        typo = "".join(new)
        if typo != word:
            return typo, k
    return word, "none"
