"""
Workstream 1 (Corpus) - collection, cleaning, tokenisation and lexicon.

Syllabus: Module 1 - Introduction to the corpus, regular expressions,
tokenisation & stop-word removal, corpus design (Practical 1 & 3).

Sources supported
  * Kannada Wikipedia dump  (knwiki-latest-pages-articles.xml.bz2)   -> read_wiki_dump
  * AI4Bharat IndicCorp v1/v2 Kannada (kn.txt, one sentence per line) -> read_plain
  * any plain-text file / the bundled dev corpus                     -> read_plain
"""
from __future__ import annotations

import bz2
import collections
import gzip
import html
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple

from .akshara import is_kannada_word, kannada_ratio, normalize, sentences, tokenize

# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------

def _open(path: str | Path):
    path = str(path)
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8", errors="ignore")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    return open(path, encoding="utf-8", errors="ignore")


def read_plain(path: str | Path, max_lines: int | None = None) -> Iterator[str]:
    """IndicCorp-style file (one sentence / paragraph per line). Streams, so a
    multi-GB IndicCorp file never has to fit in memory."""
    with _open(path) as fh:
        for i, line in enumerate(fh):
            if max_lines and i >= max_lines:
                break
            line = line.strip()
            if line:
                yield line


def read_parquet(path: str | Path, column: str = "text", max_rows: int | None = None) -> Iterator[str]:
    """Hugging Face dataset parquet (e.g. wikimedia/wikipedia 20231101.kn), streamed in batches."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(path))
    n = 0
    for batch in pf.iter_batches(columns=[column], batch_size=512):
        for doc in batch.column(0).to_pylist():
            for para in (doc or "").split("\n"):
                if para.strip():
                    yield para
            n += 1
            if max_rows and n >= max_rows:
                return


# Wikitext markup removal - a small cascade of regexes (Module 1: RegEx)
_WIKI_RULES = [
    (re.compile(r"<!--.*?-->", re.S), " "),
    (re.compile(r"<ref[^>]*/>"), " "),
    (re.compile(r"<ref.*?</ref>", re.S), " "),
    (re.compile(r"\{\{[^{}]*\}\}"), " "),            # templates (applied repeatedly)
    (re.compile(r"\{\|.*?\|\}", re.S), " "),          # tables
    (re.compile(r"\[\[(?:ಚಿತ್ರ|File|Image|ವರ್ಗ|Category|ಸಂಪಾದಕ)[^\]]*\]\]"), " "),
    (re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]"), r"\1"),   # [[link|text]] -> text
    (re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]"), r"\1"),
    (re.compile(r"<[^>]+>"), " "),
    (re.compile(r"'{2,}"), ""),
    (re.compile(r"^[=*#:;!|].*$", re.M), " "),           # headings, lists, table rows
]


def clean_wikitext(text: str) -> str:
    text = html.unescape(text)
    for _ in range(3):  # nested templates
        text = _WIKI_RULES[3][0].sub(" ", text)
    for rx, rep in _WIKI_RULES:
        text = rx.sub(rep, text)
    return text


def read_wiki_dump(path: str | Path, max_pages: int | None = None) -> Iterator[str]:
    """Stream <text> blocks out of a MediaWiki XML dump (bz2 OK) without
    loading it - no external dependency needed."""
    in_text, buf, pages = False, [], 0
    with _open(path) as fh:
        for line in fh:
            if not in_text:
                m = line.find("<text")
                if m == -1:
                    continue
                in_text = True
                line = line[line.find(">", m) + 1:]
                buf = []
            end = line.find("</text>")
            if end != -1:
                buf.append(line[:end])
                in_text = False
                body = "".join(buf)
                if not body.lstrip().lower().startswith("#redirect") and "#ಪುನರ್ನಿರ್ದೇಶನ" not in body[:40]:
                    for para in clean_wikitext(body).split("\n"):
                        if para.strip():
                            yield para
                pages += 1
                if max_pages and pages >= max_pages:
                    return
            else:
                buf.append(line)


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
_NOISE = [
    re.compile(r"\s+-\s+ವಿಕಿಪೀಡಿಯ\s*$"),   # page-title suffix in scraped text
    re.compile(r"https?://\S+"),
    re.compile(r"\S+@\S+"),
]


def clean_sentence(s: str, min_ratio: float = 0.6) -> str | None:
    s = normalize(s)
    for rx in _NOISE:
        s = rx.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if kannada_ratio(s) < min_ratio:
        return None
    return s


def iter_clean_sentences(lines: Iterable[str], min_words: int = 3) -> Iterator[str]:
    seen = set()
    for line in lines:
        for s in sentences(normalize(line)):
            s = clean_sentence(s)
            if not s:
                continue
            if sum(1 for t in tokenize(s) if is_kannada_word(t)) < min_words:
                continue
            h = hash(s)
            if h in seen:   # exact de-duplication
                continue
            seen.add(h)
            yield s


def words_of(sentence: str) -> List[str]:
    """Lower-level tokens kept for LM training: Kannada words + <num>."""
    out = []
    for t in tokenize(sentence):
        if is_kannada_word(t):
            out.append(t)
        elif t[0].isdigit():
            out.append("<num>")
    return out


# Frequent function words, derived from frequency + linguistic check. Used
# only for analysis/visualisation (Practical: removal of stop words) - the LM
# and spell-checker keep them, because they matter for prediction.
STOPWORDS = set("""ಮತ್ತು ಈ ಆ ಒಂದು ಎಂದು ಅವರು ಇದು ಅದು ಹಾಗೂ ಎಂಬ ಅವರ ಇದೆ ಇವೆ ಇತ್ತು ಮೇಲೆ ಆದರೆ
ಅಥವಾ ಹೀಗೆ ಹಾಗೆ ಬಗ್ಗೆ ಎಂಬುದು ಇದನ್ನು ಅದನ್ನು ಇಲ್ಲಿ ಅಲ್ಲಿ ಎಲ್ಲಾ ಕೂಡ ಸಹ ತನ್ನ ಅವನು ಅವಳು ನಾನು ನೀನು
ನಾವು ನೀವು ಇದರ ಅದರ ಎಂದರೆ ಮಾತ್ರ ಇನ್ನು ಬಹಳ ಹೆಚ್ಚು ಕೆಲವು ಎರಡು ಮೊದಲ""".split())


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS]


# --------------------------------------------------------------------------
# Lexicon
# --------------------------------------------------------------------------
class Lexicon:
    """Word-frequency lexicon (the 'dictionary' of the spell checker)."""

    def __init__(self, counts: Dict[str, int] | None = None, min_count: int = 1):
        self.counts = collections.Counter(counts or {})
        self.min_count = min_count
        self.total = sum(self.counts.values())

    @classmethod
    def from_sentences(cls, sents: Iterable[List[str]], min_count: int = 1) -> "Lexicon":
        c = collections.Counter(w for s in sents for w in s if w != "<num>")
        return cls(c, min_count)

    def __contains__(self, w: str) -> bool:
        return self.counts.get(w, 0) >= self.min_count

    def freq(self, w: str) -> int:
        return self.counts.get(w, 0)

    def prob(self, w: str) -> float:
        return (self.counts.get(w, 0) + 1) / (self.total + len(self.counts) + 1)

    def words(self) -> List[str]:
        return [w for w, c in self.counts.items() if c >= self.min_count]

    def most_common(self, n: int):
        return self.counts.most_common(n)

    def save_tsv(self, path: str | Path):
        with open(path, "w", encoding="utf-8") as fh:
            for w, c in self.counts.most_common():
                fh.write(f"{w}\t{c}\n")

    @classmethod
    def load_tsv(cls, path: str | Path, min_count: int = 1) -> "Lexicon":
        c = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                w, n = line.rstrip("\n").split("\t")
                c[w] = int(n)
        return cls(c, min_count)


def corpus_stats(tok_sents: List[List[str]]) -> Dict[str, float]:
    toks = [w for s in tok_sents for w in s]
    types = collections.Counter(toks)
    hapax = sum(1 for c in types.values() if c == 1)
    from .akshara import aksharas
    return {
        "sentences": len(tok_sents),
        "tokens": len(toks),
        "types": len(types),
        "type_token_ratio": round(len(types) / max(1, len(toks)), 4),
        "hapax_ratio_of_types": round(hapax / max(1, len(types)), 4),
        "avg_aksharas_per_word": round(sum(len(aksharas(w)) for w in toks) / max(1, len(toks)), 2),
        "avg_codepoints_per_word": round(sum(len(w) for w in toks) / max(1, len(toks)), 2),
    }


def split_train_dev_test(items: List, seed: int = 13, dev: float = 0.05, test: float = 0.1):
    rnd = random.Random(seed)
    idx = list(range(len(items)))
    rnd.shuffle(idx)
    n_test, n_dev = int(len(items) * test), int(len(items) * dev)
    test_i, dev_i, train_i = idx[:n_test], idx[n_test:n_test + n_dev], idx[n_test + n_dev:]
    pick = lambda ii: [items[i] for i in sorted(ii)]
    return pick(train_i), pick(dev_i), pick(test_i)


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as fh:
        for l in lines:
            fh.write(l + "\n")


def read_lines(path) -> List[str]:
    with open(path, encoding="utf-8") as fh:
        return [l.rstrip("\n") for l in fh if l.strip()]


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
