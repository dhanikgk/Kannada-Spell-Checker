"""
English -> Kannada phonetic typing with dictionary-ranked candidates.

Syllabus: Module 1 (FSA / transducers, edit distance), Module 2 (LM ranking),
          Module 4 (inverted index over "loose" keys).

People type Kannada in English letters casually and inconsistently:
"kannada", "bharatha", "bengaluru", "shaale", "manege". A strict scheme
(translit.py) needs exact capitals (kannaDa, bengaLUru). Here every lexicon
word is mapped to a *loose phonetic key* that forgets exactly the distinctions
casual typists don't make:

    long/short vowels  (ಆ=a, ಈ=i, ಊ=u, ಏ=e, ಓ=o)
    aspiration         (ಖ=k, ಧ=d, ಭ=b ...)
    retroflex/dental   (ಟ=t, ಡ=d, ಣ=n, ಳ=l)
    sibilants          (ಶ=ಷ=ಸ=s)
    doubled letters    (ಕನ್ನಡ -> kanada)

The typed text gets the same key. Words sharing the key are retrieved from an
inverted index and ranked by  LM probability in context + frequency, with the
strict-scheme output always offered too (so brand-new words can be typed).
Typos in the roman input are handled by a 1-edit lookup on the key index,
and prefixes give completions while the word is still being typed.
"""
from __future__ import annotations

import collections
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .akshara import CONSONANTS, VIRAMA, VOWEL_SIGNS
from .translit import to_kannada

# Kannada letter -> loose latin
_LOOSE_CONS = {
    "ಕ": "k", "ಖ": "k", "ಗ": "g", "ಘ": "g", "ಙ": "n", "ಚ": "c", "ಛ": "c", "ಜ": "j", "ಝ": "j",
    "ಞ": "n", "ಟ": "t", "ಠ": "t", "ಡ": "d", "ಢ": "d", "ಣ": "n", "ತ": "t", "ಥ": "t", "ದ": "d",
    "ಧ": "d", "ನ": "n", "ಪ": "p", "ಫ": "p", "ಬ": "b", "ಭ": "b", "ಮ": "m", "ಯ": "y", "ರ": "r",
    "ಱ": "r", "ಲ": "l", "ವ": "v", "ಶ": "s", "ಷ": "s", "ಸ": "s", "ಹ": "h", "ಳ": "l", "ೞ": "l",
}
_LOOSE_VOW = {  # independent vowels and vowel signs
    "ಅ": "a", "ಆ": "a", "ಇ": "i", "ಈ": "i", "ಉ": "u", "ಊ": "u", "ಋ": "ri", "ೠ": "ri", "ಎ": "e",
    "ಏ": "e", "ಐ": "ai", "ಒ": "o", "ಓ": "o", "ಔ": "au",
    "ಾ": "a", "ಿ": "i", "ೀ": "i", "ು": "u", "ೂ": "u", "ೃ": "ri", "ೄ": "ri", "ೆ": "e", "ೇ": "e",
    "ೈ": "ai", "ೊ": "o", "ೋ": "o", "ೌ": "au",
}
_CONS_SET = set(CONSONANTS)


def loose_key_kn(word: str, squash: bool = True) -> str:
    out = []
    for i, ch in enumerate(word):
        if ch in _LOOSE_CONS:
            out.append(_LOOSE_CONS[ch])
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if nxt == "" or (nxt not in VOWEL_SIGNS and nxt not in (VIRAMA, "\u0CBC")):
                out.append("a")                       # inherent vowel
        elif ch in _LOOSE_VOW:
            out.append(_LOOSE_VOW[ch])
        elif ch == "ಂ":
            out.append("n")
        elif ch == "ಃ":
            out.append("h")
    return _squash("".join(out)) if squash else "".join(out)


# typed latin -> loose latin (order matters: longest first)
_LATIN_RULES = [
    ("sh", "s"), ("ch", "c"), ("kh", "k"), ("gh", "g"), ("jh", "j"), ("th", "t"), ("dh", "d"),
    ("ph", "p"), ("bh", "b"), ("aa", "a"), ("ee", "i"), ("ii", "i"), ("oo", "u"), ("uu", "u"),
    ("w", "v"), ("z", "j"), ("f", "p"), ("q", "k"), ("x", "ks"), ("c", "c"), ("ru", "ru"),
]


def loose_key_latin(text: str, squash: bool = True) -> str:
    s = text.lower()
    s = re.sub(r"[^a-z]", "", s)
    for a, b in _LATIN_RULES:
        s = s.replace(a, b)
    return _squash(s) if squash else s


def _doubles(s: str) -> str:
    """which consonants are doubled - used as a tie-breaker (kanada vs kannada)"""
    return "".join(m.group(1) for m in re.finditer(r"([^aeiou])\1", s))


def _squash(s: str) -> str:
    s = re.sub(r"(.)\1+", r"\1", s)                 # doubled letters / long vowels
    s = s.replace("mb", "nb").replace("mp", "np")    # ಂ before labials typed as m
    return s


class PhoneticTyper:
    def __init__(self, counts: Dict[str, int], max_per_key: int = 12, prefix_len: int = 10):
        groups: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
        for w, c in counts.items():
            k = loose_key_kn(w)
            if k:
                groups[k].append((c, w))
        self.by_key = {k: [w for _, w in sorted(v, reverse=True)[:max_per_key]] for k, v in groups.items()}
        self.key_count = {k: sum(c for c, _ in v) for k, v in groups.items()}
        self.counts = counts
        # prefix -> best keys (completion while typing)
        pref: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
        for k, c in self.key_count.items():
            for i in range(2, min(len(k), prefix_len) + 1):
                pref[k[:i]].append((c, k))
        self.prefix = {p: [k for _, k in sorted(v, reverse=True)[:8]] for p, v in pref.items()}
        from .candidates import SymSpellIndex
        self.fuzzy = SymSpellIndex(self.by_key.keys(), max_edit=1, unit="char", prefix_len=14)

    def candidates(self, roman: str, context: Sequence[str] = (), lm=None, k: int = 6,
                   complete: bool = True) -> List[Dict]:
        """Ranked Kannada candidates for one roman word."""
        roman = roman.strip()
        if not roman:
            return []
        strict = to_kannada(roman)
        key = loose_key_latin(roman)
        pool: Dict[str, Tuple[float, str]] = {}

        typed_dbl = _doubles(loose_key_latin(roman, squash=False))

        def score(w: str, penalty: float, kind: str):
            if _doubles(loose_key_kn(w, squash=False)) != typed_dbl:
                penalty += 1.5
            if lm is not None:
                s = lm.word_logprob(w, list(context)[-2:])
            else:
                s = math.log(self.counts.get(w, 0) + 1)
            s -= penalty
            if w not in pool or pool[w][0] < s:
                pool[w] = (s, kind)

        for w in self.by_key.get(key, []):
            score(w, 0.0, "dictionary")
        if strict in self.counts:
            score(strict, -1.0, "dictionary")       # exact strict-scheme hit: bonus
        if len(pool) < k and len(key) >= 3:
            for kk, d in self.fuzzy.lookup(key):
                if kk != key:
                    for w in self.by_key.get(kk, [])[:4]:
                        score(w, 3.0 * d, "fuzzy")
        if complete and len(key) >= 2:
            for kk in self.prefix.get(key[:10], []):
                if kk.startswith(key) and kk != key:
                    for w in self.by_key[kk][:2]:
                        score(w, 4.0 + 0.3 * (len(kk) - len(key)), "completion")
        ranked = sorted(pool.items(), key=lambda x: -x[1][0])[:k]
        out = [{"word": w, "kind": kind} for w, (_, kind) in ranked]
        if strict and strict not in [o["word"] for o in out]:
            out.insert(min(len(out), 1 if out else 0), {"word": strict, "kind": "as typed"})
        return out[:k]
