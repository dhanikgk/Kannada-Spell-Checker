"""Evaluation data: synthetic-but-realistic misspellings + next-word pairs."""
from __future__ import annotations

import random
from typing import Dict, List

from .akshara import aksharas, is_kannada_word
from .errormodel import corrupt_word


def build_noisy_set(sents: List[List[str]], is_valid, seed: int = 7, rate: float = 0.15,
                    max_errors: int = 2) -> List[Dict]:
    """Corrupt ~`rate` of eligible words (>=2 aksharas) per sentence.
    is_valid(word) decides whether the typo happens to be a real word
    (real-word error) or a non-word error."""
    rnd = random.Random(seed)
    out = []
    for sid, s in enumerate(sents):
        elig = [i for i, w in enumerate(s) if is_kannada_word(w) and len(aksharas(w)) >= 2]
        if not elig:
            continue
        n_err = min(max_errors, max(1, round(rate * len(s)))) if rnd.random() < 0.9 else 0
        pick = rnd.sample(elig, min(n_err, len(elig)))
        noisy, errs = list(s), []
        for i in sorted(pick):
            typo, kind = corrupt_word(s[i], rnd)
            if kind == "none":
                continue
            noisy[i] = typo
            errs.append({"i": i, "typo": typo, "gold": s[i], "type": kind,
                         "realword": bool(is_valid(typo))})
        out.append({"id": f"s{sid}", "original": s, "noisy": noisy, "errors": errs})
    return out


def build_nextword_set(sents: List[List[str]], seed: int = 11, per_sent: int = 2) -> List[Dict]:
    rnd = random.Random(seed)
    out = []
    for s in sents:
        pos = [i for i in range(1, len(s)) if is_kannada_word(s[i])]
        for i in rnd.sample(pos, min(per_sent, len(pos))):
            out.append({"context": s[:i], "gold": s[i]})
    return out
