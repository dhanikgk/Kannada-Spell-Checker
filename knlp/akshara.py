"""
Workstream 1 (Corpus) - Kannada script utilities.

Syllabus: Module 1 - Regular expressions, finite-state automata, tokenisation.

Kannada is written in *aksharas* (orthographic syllables). A single akshara can
be 1-6 Unicode code points, e.g.  ಕ್ಷ್ಮೀ = ಕ + ್ + ಷ + ್ + ಮ + ೀ.
Counting edits in code points (what normal spell checkers do) is therefore
misleading: a user who presses the wrong vowel-sign key makes ONE mistake,
but a dropped conjunct is two code points.  Everything downstream (error model,
edit distance, keystroke metrics) works on aksharas produced here.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Unicode inventory (Kannada block U+0C80-U+0CFF)
# ---------------------------------------------------------------------------
CONSONANTS = "".join(chr(c) for c in range(0x0C95, 0x0CBA)) + "ೝೞ"
IND_VOWELS = "".join(chr(c) for c in range(0x0C85, 0x0C95)) + "ೠೡ"
VOWEL_SIGNS = "ಾಿೀುೂೃೄೆೇೈೊೋೌೢೣ"
LENGTH_MARKS = "ೕೖ"
VIRAMA = "್"
NUKTA = "಼"
ANUSVARA = "ಂ"
VISARGA = "ಃ"
MODIFIERS = "ಀಁ" + ANUSVARA + VISARGA + "ೳ"
DIGITS = "".join(chr(c) for c in range(0x0CE6, 0x0CF0))
ZWJ, ZWNJ = "‍", "‌"

KANNADA_RANGE = re.compile(r"[ಀ-೿]")

_C = f"[{CONSONANTS}]{NUKTA}?"
_V = f"[{IND_VOWELS}]"
_M = f"[{VOWEL_SIGNS}{LENGTH_MARKS}]"
_B = f"[{MODIFIERS}]"
_H = f"{VIRAMA}[{ZWJ}{ZWNJ}]?"

# A finite-state description of one akshara, compiled into a regex (FSA):
#   (C H)* C (H | M+)? B?   |   V B?   |   any other single char
AKSHARA_RE = re.compile(
    rf"(?:{_C}{_H})*{_C}(?:{_H}|{_M}+)?{_B}?"  # consonant clusters
    rf"|{_V}{_B}?"                              # independent vowel
    rf"|."                                       # fallback: anything else
    , re.DOTALL)

# Word tokens: runs of Kannada letters/signs (with optional ZWJ/ZWNJ inside).
WORD_RE = re.compile(r"[ಀ-೥ೱ-೿‌‍]+")
TOKEN_RE = re.compile(
    r"[ಀ-೥ೱ-೿‌‍]+"   # Kannada word
    r"|[0-9೦-೯]+(?:[.,][0-9೦-೯]+)*"  # numbers (ASCII or Kannada digits)
    r"|[A-Za-z]+"                                  # Latin words (code-mixing)
    r"|[^\s]"                                      # punctuation
)

# vowel-sign -> independent vowel name, used by the error model
VOWEL_OF_SIGN = {
    "": "a", "ಾ": "aa", "ಿ": "i", "ೀ": "ii", "ು": "u",
    "ೂ": "uu", "ೃ": "R", "ೄ": "RR", "ೆ": "e", "ೇ": "ee",
    "ೈ": "ai", "ೊ": "o", "ೋ": "oo", "ೌ": "au",
    "ೢ": "L", "ೣ": "LL",
}
VOWEL_OF_INDEPENDENT = {
    "ಅ": "a", "ಆ": "aa", "ಇ": "i", "ಈ": "ii", "ಉ": "u", "ಊ": "uu", "ಋ": "R",
    "ೠ": "RR", "ಎ": "e", "ಏ": "ee", "ಐ": "ai", "ಒ": "o", "ಓ": "oo", "ಔ": "au",
    "ಌ": "L", "ೡ": "LL",
}
SIGN_OF_VOWEL = {v: k for k, v in VOWEL_OF_SIGN.items()}


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def normalize(text: str, keep_zw: bool = False) -> str:
    """Canonical form used everywhere in the project.

    * NFC (composes ೆ+ೕ -> ೇ, ೆ+ೂ -> ೊ, ಿ+ೕ -> ೀ ...)
    * removes ZWJ/ZWNJ (they only change rendering, not spelling) unless keep_zw
    * maps Kannada digits to ASCII digits
    * collapses whitespace, strips zero-width/BOM noise
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("﻿", "").replace(" ", " ")
    if not keep_zw:
        text = text.replace(ZWJ, "").replace(ZWNJ, "")
    text = text.translate({ord(d): str(i) for i, d in enumerate(DIGITS)})
    # NFC does not compose the length mark when typed as separate keystrokes
    # in some legacy inputs - fix the common sequences explicitly.
    text = (text.replace("ೇ", "ೇ").replace("ೈ", "ೈ")
                .replace("ೀ", "ೀ").replace("ೊ", "ೊ")
                .replace("ೋ", "ೋ"))
    return re.sub(r"\s+", " ", text).strip()


def is_kannada_word(tok: str) -> bool:
    return bool(tok) and WORD_RE.fullmatch(tok) is not None


def kannada_ratio(text: str) -> float:
    letters = [ch for ch in text if not ch.isspace()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if KANNADA_RANGE.match(ch)) / len(letters)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def aksharas(word: str) -> List[str]:
    """Split a word into aksharas (orthographic syllables)."""
    return AKSHARA_RE.findall(word)


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


SENT_SPLIT_RE = re.compile(r"(?<=[.!?।॥])\s+|\n+")


def sentences(text: str) -> List[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if s and s.strip()]


# ---------------------------------------------------------------------------
# Akshara decomposition (used by the phonetic error model)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AksharaParts:
    consonants: Tuple[str, ...]   # base consonants in the cluster
    vowel: str                    # 'a', 'aa', 'i', ... or '' for dead consonant (virama)
    modifier: str                 # anusvara / visarga / ''
    independent: bool             # independent vowel akshara
    raw: str


def decompose(ak: str) -> AksharaParts:
    if not ak:
        return AksharaParts((), "", "", False, ak)
    mod = ak[-1] if ak[-1] in MODIFIERS else ""
    core = ak[:-1] if mod else ak
    if core and core[0] in IND_VOWELS:
        return AksharaParts((), VOWEL_OF_INDEPENDENT.get(core[0], core[0]), mod, True, ak)
    cons = tuple(ch for ch in core if ch in CONSONANTS)
    if not cons:  # punctuation, digits, Latin...
        return AksharaParts((), core, mod, False, ak)
    if core.endswith(VIRAMA):
        vowel = ""
    else:
        signs = "".join(ch for ch in core if ch in VOWEL_SIGNS or ch in LENGTH_MARKS)
        vowel = VOWEL_OF_SIGN.get(signs, signs)
    return AksharaParts(cons, vowel, mod, False, ak)


def compose(consonants, vowel: str, modifier: str = "") -> str:
    """Inverse of decompose for consonant aksharas."""
    if not consonants:
        return {v: k for k, v in VOWEL_OF_INDEPENDENT.items()}.get(vowel, vowel) + modifier
    body = VIRAMA.join(consonants)
    if vowel == "":
        return body + VIRAMA + modifier
    return body + SIGN_OF_VOWEL.get(vowel, "") + modifier


if __name__ == "__main__":
    for w in ["ಕನ್ನಡ", "ಲಕ್ಷ್ಮೀ", "ಸಂಸ್ಕೃತ", "ಮನೆಯಲ್ಲಿ", "ಬಸ್"]:
        print(w, aksharas(w), [decompose(a).consonants for a in aksharas(w)])
