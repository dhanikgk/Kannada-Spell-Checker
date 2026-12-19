"""
Workstream 5 (Demo) - Romanised Kannada input ("namaskaara" -> ನಮಸ್ಕಾರ).

Syllabus: Module 1 - finite-state automata / transducers.

A deterministic longest-match transducer with two states:
    START/VOWEL  - next consonant starts a new akshara
    CONSONANT    - last output was a consonant: a following consonant inserts
                   a virama (conjunct), a following vowel becomes a vowel sign,
                   and end-of-word leaves the inherent 'a'... unless the user
                   typed an explicit 'a'.
Scheme: Baraha/ITRANS-like (case-sensitive for long vowels and retroflexes).
"""
from __future__ import annotations

VOWELS = {  # roman -> (independent, sign)
    "a": ("ಅ", ""), "aa": ("ಆ", "ಾ"), "A": ("ಆ", "ಾ"), "i": ("ಇ", "ಿ"), "ii": ("ಈ", "ೀ"),
    "I": ("ಈ", "ೀ"), "ee": ("ಈ", "ೀ"), "u": ("ಉ", "ು"), "uu": ("ಊ", "ೂ"), "U": ("ಊ", "ೂ"),
    "oo": ("ಊ", "ೂ"), "Ru": ("ಋ", "ೃ"), "R^i": ("ಋ", "ೃ"), "e": ("ಎ", "ೆ"), "E": ("ಏ", "ೇ"),
    "ai": ("ಐ", "ೈ"), "o": ("ಒ", "ೊ"), "O": ("ಓ", "ೋ"), "au": ("ಔ", "ೌ"),
}
CONSONANTS = {
    "k": "ಕ", "kh": "ಖ", "g": "ಗ", "gh": "ಘ", "~g": "ಙ", "c": "ಚ", "ch": "ಚ", "Ch": "ಛ",
    "chh": "ಛ", "j": "ಜ", "jh": "ಝ", "~j": "ಞ", "T": "ಟ", "Th": "ಠ", "D": "ಡ", "Dh": "ಢ",
    "N": "ಣ", "t": "ತ", "th": "ಥ", "d": "ದ", "dh": "ಧ", "n": "ನ", "p": "ಪ", "ph": "ಫ",
    "f": "ಫ", "b": "ಬ", "bh": "ಭ", "m": "ಮ", "y": "ಯ", "r": "ರ", "l": "ಲ", "v": "ವ",
    "w": "ವ", "sh": "ಶ", "S": "ಶ", "Sh": "ಷ", "shh": "ಷ", "s": "ಸ", "h": "ಹ", "L": "ಳ",
    "x": "ಕ್ಷ", "ksh": "ಕ್ಷ", "j~j": "ಜ್ಞ", "jn": "ಜ್ಞ", "z": "ಜ಼",
}
OTHERS = {"M": "ಂ", "aM": "ಂ", "H": "ಃ", ".": ".", "|": "।"}
VIRAMA = "್"
_MAXLEN = max(len(k) for k in list(VOWELS) + list(CONSONANTS) + list(OTHERS))


def _peek_consonant(roman: str, j: int):
    for L in range(min(_MAXLEN, len(roman) - j), 0, -1):
        if roman[j:j + L] in CONSONANTS:
            return roman[j:j + L]
        if roman[j:j + L] in VOWELS:
            return None
    return None


def to_kannada(roman: str) -> str:
    out, i, after_cons = [], 0, False
    n = len(roman)
    while i < n:
        ch = roman[i]
        if ch.isspace() or not ch.isascii() or not (ch.isalpha() or ch in "~^.|"):
            if after_cons:
                after_cons = False
            out.append(ch)
            i += 1
            continue
        for L in range(min(_MAXLEN, n - i), 0, -1):
            piece = roman[i:i + L]
            if piece in VOWELS:
                ind, sign = VOWELS[piece]
                out.append(sign if after_cons else ind)
                after_cons = False
                break
            if piece in CONSONANTS:
                nxt = _peek_consonant(roman, i + L)
                if piece in ("n", "m") and not after_cons and nxt and nxt not in ("n", "m", "y", "r", "l", "v", "h", "w"):
                    out.append("ಂ")            # 'bengaluru' -> ಬೆಂಗಳೂರು (nasal before stop = anusvara)
                    after_cons = False
                    break
                if after_cons:
                    out.append(VIRAMA)
                out.append(CONSONANTS[piece])
                after_cons = True
                break
            if piece in OTHERS:
                out.append(OTHERS[piece])
                after_cons = False
                break
        else:
            out.append(ch)
            L = 1
        i += L
    return "".join(out)


if __name__ == "__main__":
    for w in ["namaskaara", "kannaDa", "bengaLUru", "karnaaTaka", "bhaaShe", "prashasti", "manege"]:
        print(w, to_kannada(w))
