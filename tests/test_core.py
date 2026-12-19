"""Unit tests - one block per workstream.   Run:  python -m pytest -q"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from knlp.akshara import aksharas, decompose, normalize, tokenize  # noqa: E402
from knlp.candidates import SymSpellIndex  # noqa: E402
from knlp.corrector import SpellChecker  # noqa: E402
from knlp.corpus import Lexicon, clean_wikitext  # noqa: E402
from knlp.errormodel import levenshtein, weighted_distance  # noqa: E402
from knlp.morphology import MorphAnalyzer, induce_roots  # noqa: E402
from knlp.ngram import NGramLM, simple_good_turing  # noqa: E402
from knlp.translit import to_kannada  # noqa: E402

SENTS = [s.split() for s in [
    "ಮರದ ಕೆಳಗೆ ಮನೆ ಇದೆ", "ಮನೆಯಲ್ಲಿ ಮರಗಳು ಇವೆ", "ಅವರು ಮನೆಗೆ ಹೋದರು", "ಮರಕ್ಕೆ ನೀರು ಹಾಕಿದರು",
    "ಕನ್ನಡ ಭಾಷೆಯ ಸಾಹಿತ್ಯ", "ಕನ್ನಡ ಭಾಷೆಯಲ್ಲಿ ಪುಸ್ತಕ", "ಭಾಷೆಯ ಇತಿಹಾಸ", "ಅವರು ಪುಸ್ತಕವನ್ನು ಓದಿದರು",
] * 3]


# ---------------------------------------------------------------- Workstream 1
def test_aksharas_and_normalisation():
    assert aksharas("ಲಕ್ಷ್ಮೀ") == ["ಲ", "ಕ್ಷ್ಮೀ"]
    assert aksharas("ಕನ್ನಡ") == ["ಕ", "ನ್ನ", "ಡ"]
    assert decompose("ಕ್ಷ್ಮೀ").consonants == ("ಕ", "ಷ", "ಮ")
    assert normalize("ಕೇ") == "ಕೇ"                 # e-sign + length mark -> ee-sign
    assert normalize("ಕ‍ನ್ನಡ ೧೨") == "ಕನ್ನಡ 12"     # ZWJ removed, Kannada digits -> ASCII
    assert tokenize("ಕನ್ನಡ, 2024!") == ["ಕನ್ನಡ", ",", "2024", "!"]


def test_wikitext_cleaning():
    t = clean_wikitext("'''ಬೆಂಗಳೂರು''' [[ಕರ್ನಾಟಕ|ಕರ್ನಾಟಕದ]] ರಾಜಧಾನಿ{{cite|x}}<ref>y</ref>")
    assert "ಕರ್ನಾಟಕದ" in t and "[[" not in t and "cite" not in t and "'''" not in t


# ---------------------------------------------------------------- Workstream 2
def test_morphology_analysis_and_generation():
    m = MorphAnalyzer({"ಮರ": 5, "ಮನೆ": 5, "ಊರು": 5, "ಮಾಡು": 5, "ಬರೆ": 5})
    a = m.analyse("ಮರಗಳಲ್ಲಿಯೂ")
    assert a.root == "ಮರ" and a.tags.startswith("PL.LOC")
    assert m.analyse("ಊರಿನಲ್ಲಿ").root == "ಊರು"
    assert m.analyse("ಮಾಡಲಾಗಿದೆ").tags == "PASS.PRF"
    assert m.analyse("ಬರೆಯುತ್ತಾರೆ").root == "ಬರೆ"
    assert m.generate("ಊರು", "ಿನಲ್ಲಿ") == ["ಊರಿನಲ್ಲಿ"]
    assert not m.is_valid("ಮರಗಳಲಿ")                    # broken suffix is rejected


def test_root_induction_rejects_inflected_forms():
    counts = {"ಮರದ": 3, "ಮರಕ್ಕೆ": 2, "ಮರಗಳು": 2, "ಮರದಲ್ಲಿ": 4, "ಮನೆಗೆ": 5, "ಮನೆಯ": 2}
    roots = induce_roots(counts, seed_roots=["ಮನೆ"])
    assert "ಮರ" in roots                     # induced from paradigm evidence
    assert "ಮನೆಗೆ" not in roots and "ಮರದಲ್ಲಿ" not in roots


# ---------------------------------------------------------------- Workstream 4
def test_lm_distributions_sum_to_one():
    for sm in ("laplace", "addk", "gt", "kn"):
        lm = NGramLM(3, sm, unk_min_count=1).fit(SENTS)
        total = sum(lm.prob(w, ["ಕನ್ನಡ"]) for w in lm.vocab)
        assert abs(total - 1) < 1e-6, (sm, total)
        assert lm.perplexity(SENTS[:3]) > 1


def test_kn_beats_laplace():
    kn = NGramLM(3, "kn", unk_min_count=1).fit(SENTS)
    lap = NGramLM(3, "laplace", unk_min_count=1).fit(SENTS)
    assert kn.perplexity(SENTS[:4]) < lap.perplexity(SENTS[:4])


def test_simple_good_turing():
    rstar, p0 = simple_good_turing({1: 120, 2: 40, 3: 24, 4: 13, 5: 15, 6: 5, 7: 11})
    assert 0 < p0 < 1 and rstar[1] < 1.0        # singletons are discounted


# ---------------------------------------------------------------- Workstream 3
def test_weighted_distance_is_kannada_aware():
    assert weighted_distance("ಬಾಷೆ", "ಭಾಷೆ") < 0.5           # aspiration
    assert weighted_distance("ಮನೆಯಲಿ", "ಮನೆಯಲ್ಲಿ") < 0.5      # gemination: 2 code points, 1 akshara
    assert levenshtein("ಮನೆಯಲಿ", "ಮನೆಯಲ್ಲಿ") == 2
    assert weighted_distance("ಕನ್ನಡ", "ಕಮ್ಮಡ") > weighted_distance("ಕನ್ನಡ", "ಕನ್ನಢ")


def test_symspell_akshara_lookup():
    idx = SymSpellIndex(["ಭಾಷೆ", "ಭಾಷೆಯ", "ಮನೆ"], max_edit=1)
    assert "ಭಾಷೆಯ" in [w for w, _ in idx.lookup("ಬಾಷೆಯ")]


def test_corrector_end_to_end():
    lex = Lexicon.from_sentences(SENTS)
    morph = MorphAnalyzer(induce_roots(lex.counts, ["ಮರ", "ಮನೆ", "ಭಾಷೆ"]))
    lm = NGramLM(3, "kn", unk_min_count=1).fit(SENTS)
    sc = SpellChecker(lex, morph, lm)
    fixed, res = sc.correct("ಕನ್ನಡ ಬಾಷೆಯ ಸಾಹಿತ್ಯ")
    assert fixed == "ಕನ್ನಡ ಭಾಷೆಯ ಸಾಹಿತ್ಯ"
    assert sc.is_valid("ಮರಗಳಿಗೆ")            # unseen but morphologically valid -> not flagged


# ---------------------------------------------------------------- Workstream 5
def test_transliteration():
    assert to_kannada("namaskaara") == "ನಮಸ್ಕಾರ"
    assert to_kannada("kannaDa") == "ಕನ್ನಡ"
    assert to_kannada("bengaLUru") == "ಬೆಂಗಳೂರು"


def test_phonetic_typing_ranks_dictionary_words():
    from knlp.phonetic import PhoneticTyper, loose_key_kn, loose_key_latin
    assert loose_key_kn("ಕನ್ನಡ") == loose_key_latin("kannada") == loose_key_latin("kanada")
    assert loose_key_kn("ಭಾರತ") == loose_key_latin("bharatha")
    pt = PhoneticTyper({"ಕನ್ನಡ": 50, "ಭಾರತ": 30, "ಮಾಡಿದರು": 10, "ಮಾಡಿದ್ದರು": 12})
    assert pt.candidates("kannada")[0]["word"] == "ಕನ್ನಡ"
    assert pt.candidates("bharatha")[0]["word"] == "ಭಾರತ"
    assert pt.candidates("madidaru")[0]["word"] == "ಮಾಡಿದರು"      # doubled letters break ties
    assert pt.candidates("maadiddaru")[0]["word"] == "ಮಾಡಿದ್ದರು"
