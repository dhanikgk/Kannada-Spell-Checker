"""
Workstream 2 (Morphology) - rule-based finite-state morphological analyser.

Syllabus: Module 1 - Morphological parsing, finite-state automata / transducers.

Kannada is agglutinative:  ಮರ + ಗಳು + ಅಲ್ಲಿ + ಊ  ->  ಮರಗಳಲ್ಲಿಯೂ  ("in the trees too").
A plain dictionary has almost no chance of containing every such surface form,
so a dictionary checker raises false alarms on correct words. This module
splits a word into ROOT + SUFFIX CHAIN and checks each piece separately.

Design: a two-level, right-to-left transducer
    surface word --(clitic layer)--> --(inflection layer)--> stem --(restore)--> root
* clitic layer  : -ಊ 'also', -ಏ 'emphatic' (with vowel-replacement sandhi)
* inflection    : paradigms for noun classes A / AM / E / U and verb classes U / E
                  (case, number, tense, person-number-gender, modals, passive...)
* restore       : stem -> root ( e.g. ಮಾಡ + ು -> ಮಾಡು , ಊರ + ು -> ಊರು )
* root check    : root must be in the root lexicon (dictionary + roots induced
                  from the corpus by *paradigm evidence*, see induce_roots()).

The same tables run in the opposite direction (generate()) to re-inflect a
corrected root - this is what makes the spell corrector "morphology-factored".
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .akshara import CONSONANTS, VIRAMA, VOWEL_SIGNS

# ---------------------------------------------------------------------------
# Paradigm tables  (surface suffix, gloss)
# ---------------------------------------------------------------------------
_NOUN_PLURAL = [
    ("ಗಳು", "PL"), ("ಗಳನ್ನು", "PL.ACC"), ("ಗಳಿಂದ", "PL.INS"), ("ಗಳಿಗೆ", "PL.DAT"),
    ("ಗಳ", "PL.GEN"), ("ಗಳಲ್ಲಿ", "PL.LOC"), ("ಗಳೊಂದಿಗೆ", "PL.SOC"), ("ಗಳಂತೆ", "PL.SIM"),
    ("ಗಳಾದ", "PL.COP.REL"), ("ಗಳಾಗಿ", "PL.ADV"),
]

PARADIGMS: List[dict] = [
    # Class A : non-human nouns ending in inherent 'a'   ಮರ, ದೇಶ, ರಾಜ್ಯ
    dict(name="N-A", pos="NOUN", strip="", root_cond="a", suffixes=[
        ("ವು", "NOM"), ("ವನ್ನು", "ACC"), ("ದಿಂದ", "INS"), ("ಕ್ಕೆ", "DAT"), ("ದ", "GEN"),
        ("ದಲ್ಲಿ", "LOC"), ("ದೊಂದಿಗೆ", "SOC"), ("ದಂತೆ", "SIM"), ("ಕ್ಕಾಗಿ", "BEN"),
        ("ವಾದ", "COP.REL"), ("ವಾಗಿ", "ADV"), ("ವಾಗಿದೆ", "COP.PRS"), ("ದವರು", "DEM.PL"),
    ] + _NOUN_PLURAL),
    # Class AM : human masculine -a nouns   ಹುಡುಗ, ರಾಜ, ಮಂತ್ರಿ(-) ...
    dict(name="N-AM", pos="NOUN", strip="", root_cond="a", weak=True, suffixes=[
        ("ನು", "NOM"), ("ನನ್ನು", "ACC"), ("ನಿಂದ", "INS"), ("ನಿಗೆ", "DAT"), ("ನ", "GEN"),
        ("ನಲ್ಲಿ", "LOC"), ("ನೊಂದಿಗೆ", "SOC"), ("ರು", "PL"), ("ರನ್ನು", "PL.ACC"),
        ("ರಿಗೆ", "PL.DAT"), ("ರಿಂದ", "PL.INS"), ("ರಲ್ಲಿ", "PL.LOC"), ("ರೊಂದಿಗೆ", "PL.SOC"),
        ("ರ", "PL.GEN"),
    ]),
    # Class C : consonant-final (mostly English) loanwords   ಬಸ್, ಕ್ರಿಕೆಟ್, ಕಾಲೇಜ್
    dict(name="N-C", pos="NOUN", strip="", root_cond="c", suffixes=[
        ("ನಲ್ಲಿ", "LOC"), ("ನ", "GEN"), ("ಗೆ", "DAT"), ("ನ್ನು", "ACC"), ("ನಿಂದ", "INS"),
        ("ನಿಗೆ", "DAT"), ("ಗಳು", "PL"), ("ಗಳ", "PL.GEN"), ("ಗಳಲ್ಲಿ", "PL.LOC"),
        ("ಗಳನ್ನು", "PL.ACC"), ("ಗಳಿಗೆ", "PL.DAT"), ("ಗಳಿಂದ", "PL.INS"),
    ]),
    # Class E : nouns ending in e / i / ii   ಮನೆ, ನದಿ, ಹುಡುಗಿ
    dict(name="N-E", pos="NOUN", strip="", root_cond="ei", suffixes=[
        ("ಯು", "NOM"), ("ಯನ್ನು", "ACC"), ("ಯಿಂದ", "INS"), ("ಗೆ", "DAT"), ("ಯ", "GEN"),
        ("ಯಲ್ಲಿ", "LOC"), ("ಯೊಂದಿಗೆ", "SOC"), ("ಯಂತೆ", "SIM"), ("ಗಾಗಿ", "BEN"),
        ("ಯಾದ", "COP.REL"), ("ಯಾಗಿ", "ADV"), ("ಯಾಗಿದೆ", "COP.PRS"),
    ] + _NOUN_PLURAL),
    # Class U : nouns ending in -u   ಊರು, ಹಣ್ಣು, ಮಗು   (stem drops the final u)
    dict(name="N-U", pos="NOUN", strip="ು", root_cond="u", suffixes=[
        ("ನ್ನು", "ACC"), ("ಿನಿಂದ", "INS"), ("ಿಂದ", "INS"), ("ಿಗೆ", "DAT"), ("ಿನ", "GEN"),
        ("ಿನಲ್ಲಿ", "LOC"), ("ಲ್ಲಿ", "LOC"), ("ಿನೊಂದಿಗೆ", "SOC"), ("ಿನಂತೆ", "SIM"),
        ("ಾದ", "COP.REL"), ("ಾಗಿ", "ADV"), ("ಾಗಿದೆ", "COP.PRS"), ("ುಗಳು", "PL"),
        ("ುಗಳನ್ನು", "PL.ACC"), ("ುಗಳಿಂದ", "PL.INS"), ("ುಗಳಿಗೆ", "PL.DAT"), ("ುಗಳ", "PL.GEN"),
        ("ುಗಳಲ್ಲಿ", "PL.LOC"),
    ]),
    # Verbs ending in -u   ಮಾಡು, ಓದು, ನೋಡು, ಆಗು     (stem drops the final u)
    dict(name="V-U", pos="VERB", strip="ು", root_cond="u", suffixes=[
        ("ಿದ", "PST.REL"), ("ಿದನು", "PST.3SG.M"), ("ಿದಳು", "PST.3SG.F"), ("ಿದರು", "PST.3PL"),
        ("ಿತು", "PST.3SG.N"), ("ಿದೆ", "PST.1SG|PRF.3N"), ("ಿದೆವು", "PST.1PL"),
        ("ಿದ್ದಾನೆ", "PRF.3SG.M"), ("ಿದ್ದಾಳೆ", "PRF.3SG.F"), ("ಿದ್ದಾರೆ", "PRF.3PL"),
        ("ಿದ್ದರು", "PLPRF.3PL"), ("ಿದ್ದನು", "PLPRF.3SG.M"), ("ಿದ್ದ", "PLPRF.REL"),
        ("ಿದರೆ", "COND"), ("ಿದಾಗ", "WHEN"), ("ಿದ್ದು", "PRF.NMLZ"), ("ಿದುದು", "PST.NMLZ"),
        ("ುತ್ತಾನೆ", "NPST.3SG.M"), ("ುತ್ತಾಳೆ", "NPST.3SG.F"), ("ುತ್ತಾರೆ", "NPST.3PL"),
        ("ುತ್ತದೆ", "NPST.3SG.N"), ("ುತ್ತವೆ", "NPST.3PL.N"), ("ುತ್ತೇನೆ", "NPST.1SG"),
        ("ುತ್ತೇವೆ", "NPST.1PL"), ("ುತ್ತೀಯ", "NPST.2SG"), ("ುತ್ತೀರಿ", "NPST.2PL"),
        ("ುತ್ತಿದ್ದಾನೆ", "PROG.3SG.M"), ("ುತ್ತಿದ್ದಾಳೆ", "PROG.3SG.F"),
        ("ುತ್ತಿದ್ದಾರೆ", "PROG.3PL"), ("ುತ್ತಿದೆ", "PROG.3SG.N"), ("ುತ್ತಿವೆ", "PROG.3PL.N"),
        ("ುತ್ತಿದ್ದರು", "PST.PROG.3PL"), ("ುತ್ತಿತ್ತು", "PST.PROG.3SG.N"),
        ("ುತ್ತಿದ್ದ", "PST.PROG.REL"), ("ುತ್ತ", "CVB.IPFV"), ("ುತ್ತಾ", "CVB.IPFV"),
        ("ುವ", "NPST.REL"), ("ುವುದು", "GER"), ("ುವುದನ್ನು", "GER.ACC"),
        ("ುವುದರಿಂದ", "GER.INS"), ("ುವುದಕ್ಕೆ", "GER.DAT"), ("ುವುದರ", "GER.GEN"),
        ("ುವಲ್ಲಿ", "GER.LOC"), ("ುವುದಿಲ್ಲ", "NEG.FUT"), ("ುವವರು", "AGT.PL"),
        ("ಿ", "CVB.PFV"), ("ಲು", "INF"), ("ಲಿಲ್ಲ", "NEG.PST"), ("ಬೇಕು", "DEB"),
        ("ಬೇಕಾಗಿದೆ", "DEB.PRS"), ("ಬಹುದು", "POT"), ("ಬಾರದು", "PROH"), ("ಲಿ", "OPT"),
        ("ಲಾಗಿದೆ", "PASS.PRF"), ("ಲಾಯಿತು", "PASS.PST"), ("ಲಾಗುತ್ತದೆ", "PASS.NPST"),
        ("ಲಾಗಿತ್ತು", "PASS.PLPRF"), ("ಲಾದ", "PASS.REL"), ("ಲಾಗುವ", "PASS.NPST.REL"),
        ("ಲಾರಂಭಿಸಿದರು", "INCEP.PST.3PL"),
    ]),
    # Verbs ending in -e / -i   ಬರೆ, ಕುಡಿ, ಕರೆ      (stem = root)
    dict(name="V-E", pos="VERB", strip="", root_cond="ei", suffixes=[
        ("ದ", "PST.REL"), ("ದನು", "PST.3SG.M"), ("ದಳು", "PST.3SG.F"), ("ದರು", "PST.3PL"),
        ("ಯಿತು", "PST.3SG.N"), ("ದೆ", "PST.1SG"), ("ದ್ದಾರೆ", "PRF.3PL"), ("ದರೆ", "COND"),
        ("ದಾಗ", "WHEN"), ("ದು", "CVB.PFV"), ("ಯುತ್ತಾನೆ", "NPST.3SG.M"),
        ("ಯುತ್ತಾಳೆ", "NPST.3SG.F"), ("ಯುತ್ತಾರೆ", "NPST.3PL"), ("ಯುತ್ತದೆ", "NPST.3SG.N"),
        ("ಯುತ್ತವೆ", "NPST.3PL.N"), ("ಯುತ್ತಿದ್ದಾರೆ", "PROG.3PL"), ("ಯುತ್ತಿದೆ", "PROG.3SG.N"),
        ("ಯುವ", "NPST.REL"), ("ಯುವುದು", "GER"), ("ಯಲು", "INF"), ("ಯಬೇಕು", "DEB"),
        ("ಯಬಹುದು", "POT"), ("ಯಲಿಲ್ಲ", "NEG.PST"), ("ಯಲಾಗಿದೆ", "PASS.PRF"),
        ("ಯಲಾಯಿತು", "PASS.PST"), ("ಯಲಾಗುತ್ತದೆ", "PASS.NPST"),
    ]),
]

# clitic layer: (surface ending, replacement before it, gloss)
CLITICS = [
    ("ೂ", "ು", "ALSO"), ("ೂ", "ೆ", "ALSO"), ("ೂ", "ಿ", "ALSO"),
    ("ೇ", "ು", "EMPH"), ("ೇ", "ೆ", "EMPH"), ("ೇ", "ಿ", "EMPH"),
    ("ಯೂ", "", "ALSO"), ("ಯೇ", "", "EMPH"), ("ವೂ", "", "ALSO"), ("ವೇ", "", "EMPH"),
    ("ಯಾ", "", "Q"), ("ವಾ", "", "Q"),
]

_CONS = set(CONSONANTS)
_SIGNS = set(VOWEL_SIGNS)


def root_class_ok(root: str, cond: str) -> bool:
    if len(root) < 1:
        return False
    last = root[-1]
    if cond == "a":       # ends in a consonant carrying the inherent vowel
        return last in _CONS
    if cond == "ei":
        return last in ("ೆ", "ಿ", "ೀ")
    if cond == "u":
        return last == "ು"
    if cond == "c":
        return last == VIRAMA and len(root) >= 3
    return False


@dataclass
class Analysis:
    root: str
    suffix: str            # surface suffix chain (inflection + clitic)
    tags: str
    pos: str
    paradigm: str
    clitic: str = ""
    score: float = 0.0

    def __str__(self):
        return f"{self.root}+{self.suffix} [{self.pos}:{self.tags}]" if self.suffix else f"{self.root} [ROOT]"


class MorphAnalyzer:
    def __init__(self, roots: Dict[str, int] | None = None, max_suffix_len: int = 16):
        self.roots: Dict[str, int] = dict(roots or {})
        # index: surface suffix -> [(paradigm, gloss)]
        self.index: Dict[str, List[Tuple[dict, str]]] = collections.defaultdict(list)
        for p in PARADIGMS:
            for surf, gloss in p["suffixes"]:
                self.index[surf].append((p, gloss))
        self.max_suffix_len = max(len(s) for s in self.index)
        self.suffix_inventory = sorted(self.index, key=len)
        self._stem_index: Optional[Dict[str, List[Tuple[str, dict]]]] = None

    # ------------------------------------------------------------------ roots
    def add_roots(self, words: Iterable[str], weight: int = 1):
        for w in words:
            self.roots[w] = self.roots.get(w, 0) + weight
        self._stem_index = None

    def is_root(self, r: str) -> bool:
        return self.roots.get(r, 0) > 0

    # ------------------------------------------------------------- analysis
    def _decliticize(self, word: str) -> List[Tuple[str, str, str]]:
        """returns [(host, clitic_surface, gloss)] incl. the no-clitic reading"""
        out = [(word, "", "")]
        for surf, repl, gloss in CLITICS:
            if word.endswith(surf) and len(word) > len(surf) + 1:
                host = word[: -len(surf)] + repl
                if repl == "" and not (host.endswith("ಿ") or host.endswith("ು") or host[-1] in _CONS):
                    continue
                out.append((host, surf, gloss))
        return out

    def analyses(self, word: str, require_known_root: bool = True) -> List[Analysis]:
        res: List[Analysis] = []
        for host, clit, cgloss in self._decliticize(word):
            if self.is_root(host):
                res.append(Analysis(host, word[len(host):] if clit else "", cgloss or "ROOT",
                                    "ANY", "-", word[len(host):] if clit else ""))
            L = len(host)
            for k in range(1, min(self.max_suffix_len, L - 1) + 1):
                surf = host[L - k:]
                if surf not in self.index:
                    continue
                stem = host[: L - k]
                for p, gloss in self.index[surf]:
                    root = stem + p["strip"]
                    if not root_class_ok(root, p["root_cond"]):
                        continue
                    if require_known_root and not self.is_root(root):
                        continue
                    tags = gloss + (f".{cgloss}" if cgloss else "")
                    res.append(Analysis(root, word[len(stem):], tags, p["pos"], p["name"], clit))
        for a in res:
            a.score = self._score(a)
        res.sort(key=lambda a: -a.score)
        # de-duplicate (root, suffix)
        seen, uniq = set(), []
        for a in res:
            key = (a.root, a.suffix, a.tags)
            if key not in seen:
                seen.add(key)
                uniq.append(a)
        return uniq

    def _score(self, a: Analysis) -> float:
        f = self.roots.get(a.root, 0)
        s = math.log(1 + f)
        s += 0.15 * len(a.root)               # prefer longer roots (fewer, longer suffixes)
        if a.paradigm == "N-AM":
            s -= 0.6                          # weak paradigm (1-akshara suffixes)
        if a.pos == "ANY" and not a.suffix:
            s += 2.0                          # the word itself is a root
        return s

    def analyse(self, word: str) -> Optional[Analysis]:
        a = self.analyses(word)
        return a[0] if a else None

    def is_valid(self, word: str, min_root_freq_weak: int = 3) -> bool:
        """Morphologically well-formed with a known root?"""
        for a in self.analyses(word):
            if a.paradigm == "N-AM" and len(a.suffix) <= 2 and self.roots.get(a.root, 0) < min_root_freq_weak:
                continue
            return True
        return False

    def segment(self, word: str) -> List[str]:
        """Tokens for the morpheme-level language model."""
        a = self.analyse(word)
        if not a or not a.suffix:
            return [word]
        toks = [a.root]
        infl = a.tags.split(".ALSO")[0].split(".EMPH")[0].split(".Q")[0]
        toks.append("+" + infl)
        if a.clitic:
            toks.append("+" + a.tags.rsplit(".", 1)[-1])
        return toks

    # ----------------------------------------------------------- generation
    def generate(self, root: str, suffix: str) -> List[str]:
        """Attach an (inflection) surface suffix to a root, respecting paradigm classes."""
        outs = []
        for p, _ in self.index.get(suffix, []):
            if root_class_ok(root, p["root_cond"]):
                stem = root[: len(root) - len(p["strip"])] if p["strip"] else root
                outs.append(stem + suffix)
        return list(dict.fromkeys(outs))

    def stem_index(self) -> Dict[str, List[Tuple[str, dict]]]:
        """stem -> [(root, paradigm)] for every known root and paradigm it fits."""
        if self._stem_index is None:
            idx: Dict[str, List[Tuple[str, dict]]] = collections.defaultdict(list)
            for r in self.roots:
                for p in PARADIGMS:
                    if root_class_ok(r, p["root_cond"]):
                        stem = r[: len(r) - len(p["strip"])] if p["strip"] else r
                        if len(stem) >= 2:
                            idx[stem].append((r, p))
            self._stem_index = idx
        return self._stem_index

    # ---------------------------------------------------------- persistence
    def save_roots(self, path: str | Path):
        with open(path, "w", encoding="utf-8") as fh:
            for r, c in sorted(self.roots.items(), key=lambda x: -x[1]):
                fh.write(f"{r}\t{c}\n")

    @classmethod
    def load(cls, path: str | Path) -> "MorphAnalyzer":
        roots = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r, c = line.rstrip("\n").split("\t")
                roots[r] = int(c)
        return cls(roots)


# ---------------------------------------------------------------------------
# Unsupervised root induction ("paradigm evidence")
# ---------------------------------------------------------------------------
def induce_roots(word_counts: Dict[str, int], seed_roots: Iterable[str] = (),
                 min_distinct_suffixes: int = 2, min_free_count: int = 2) -> Dict[str, int]:
    """Unsupervised root lexicon ("paradigm evidence").

    A string is accepted as a root if it is
      (a) a seed (dictionary) root, or
      (b) the stem of >= min_distinct_suffixes different suffixes in the corpus
          (ಮರದ, ಮರಕ್ಕೆ, ಮರಗಳು  =>  ಮರ, even if ಮರ never occurs alone), or
      (c) a free word seen >= min_free_count times,
    UNLESS it is just an already-accepted root followed by (the beginning of) one
    of that root's suffixes - e.g. ಮನೆಗೆ = ಮನೆ+ಗೆ or the fragment ಭಾರತದು = ಭಾರತ+ದ(ಲ್ಲಿ).
    Candidates are processed shortest-first so shorter roots block longer fragments.
    Returns root -> total corpus count of all its forms."""
    open_an = MorphAnalyzer({})
    evidence: Dict[str, Set[str]] = collections.defaultdict(set)
    mass: Dict[str, int] = collections.Counter()
    for w, c in word_counts.items():
        for a in open_an.analyses(w, require_known_root=False):
            if a.suffix and len(a.root) >= 2 and a.paradigm != "N-AM":
                evidence[a.root].add(a.suffix)
                mass[a.root] += c

    suffix_prefixes = {p["name"]: {surf[:i] for surf, _ in p["suffixes"] for i in range(1, len(surf) + 1)}
                       for p in PARADIGMS}
    stems: Dict[str, List[dict]] = collections.defaultdict(list)

    def accept(r: str, count: int):
        roots[r] = roots.get(r, 0) + count
        for p in PARADIGMS:
            if root_class_ok(r, p["root_cond"]):
                stems[r[: len(r) - len(p["strip"])] if p["strip"] else r].append(p)

    def is_fragment(r: str) -> bool:
        body = r[:-1] if r.endswith("ು") else r
        for i in range(2, len(body)):
            for p in stems.get(body[:i], ()):
                if body[i:] in suffix_prefixes[p["name"]] or r[i:] in suffix_prefixes[p["name"]]:
                    return True
        return False

    roots: Dict[str, int] = {}
    for r in seed_roots:
        accept(r, 5 + word_counts.get(r, 0) + mass.get(r, 0))
    cands = [(r, mass[r]) for r, sufs in evidence.items() if len(sufs) >= min_distinct_suffixes]
    cands += [(w, c) for w, c in word_counts.items() if c >= min_free_count]
    for r, c in sorted(cands, key=lambda x: (len(x[0]), -x[1])):
        if r in roots:
            roots[r] += c
        elif not is_fragment(r):
            accept(r, c)
    return roots


def load_seed_roots(path: str | Path) -> List[str]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#")[0].strip()
            if line:
                out.append(line.split("\t")[0])
    return out
