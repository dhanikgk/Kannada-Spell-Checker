"""
Workstream 4 (Language model) - statistical n-gram language models.

Syllabus: Module 2 - N-grams, training & evaluating LMs, perplexity, sampling,
add-one / Laplace smoothing, Good-Turing smoothing, and the self-study topic
"advanced issues in Good-Turing discounting" (Simple Good-Turing + Katz backoff).

Smoothing methods implemented (all from scratch, no NLTK dependency):
  laplace  : add-one                        P = (c(h,w)+1) / (c(h)+V)
  addk     : add-k                          P = (c(h,w)+k) / (c(h)+kV)
  gt       : Simple Good-Turing (Gale & Sampson 1995) discounts + Katz backoff
  kn       : interpolated Kneser-Ney (strong classical baseline, beyond syllabus)
"""
from __future__ import annotations

import collections
import math
import pickle
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


# ---------------------------------------------------------------------------
# Simple Good-Turing (Gale & Sampson)
# ---------------------------------------------------------------------------
def simple_good_turing(count_of_counts: Dict[int, int], confidence: float = 1.96):
    """Returns (r_star dict, p0) where r_star[r] is the smoothed count for items
    seen r times and p0 is the total probability of unseen events.

    Steps (Gale & Sampson 1995):
      1. Z_r = N_r / (0.5*(t-q))  averages N_r over gaps in the r sequence
      2. fit  log Z_r = a + b log r  (least squares)  -> S(r) = exp(a + b log r)
      3. use the raw Turing estimate x = (r+1) N_{r+1}/N_r while it is
         significantly different from the LGT estimate y = (r+1) S(r+1)/S(r);
         switch to y afterwards (never switch back)
    """
    rs = sorted(r for r in count_of_counts if r > 0)
    if not rs:
        return {}, 0.0
    N = sum(r * count_of_counts[r] for r in rs)
    p0 = count_of_counts.get(1, 0) / N
    if len(rs) < 3:  # not enough points for a regression -> plain Turing
        return {r: (r + 1) * count_of_counts.get(r + 1, 0) / count_of_counts[r] or r for r in rs}, p0

    Z = {}
    for i, r in enumerate(rs):
        q = rs[i - 1] if i > 0 else 0
        t = rs[i + 1] if i < len(rs) - 1 else 2 * r - q
        Z[r] = count_of_counts[r] / (0.5 * (t - q))
    xs = [math.log(r) for r in rs]
    ys = [math.log(Z[r]) for r in rs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-12, sum((x - mx) ** 2 for x in xs))
    a = my - b * mx
    S = lambda r: math.exp(a + b * math.log(r))

    r_star, use_lgt = {}, False
    for r in rs:
        y = (r + 1) * S(r + 1) / S(r)
        if not use_lgt and (r + 1) in count_of_counts:
            nr, nr1 = count_of_counts[r], count_of_counts[r + 1]
            x = (r + 1) * nr1 / nr
            sd = confidence * math.sqrt((r + 1) ** 2 * (nr1 / nr ** 2) * (1 + nr1 / nr))
            if abs(x - y) > sd:
                r_star[r] = x
                continue
        use_lgt = True
        r_star[r] = y
    # renormalise so seen mass == 1 - p0
    tot = sum(count_of_counts[r] * r_star[r] for r in rs) / N
    for r in rs:
        r_star[r] = (1 - p0) * r_star[r] / tot
    return r_star, p0


# ---------------------------------------------------------------------------
# N-gram LM
# ---------------------------------------------------------------------------
class NGramLM:
    def __init__(self, order: int = 3, smoothing: str = "kn", k: float = 0.05,
                 unk_min_count: int = 2, katz_k: int = 5):
        assert smoothing in ("laplace", "addk", "gt", "kn")
        self.order, self.smoothing, self.k = order, smoothing, k
        self.unk_min_count, self.katz_k = unk_min_count, katz_k
        self._alpha_cache: Dict[Tuple, float] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, sents: Iterable[Sequence[str]]) -> "NGramLM":
        sents = [list(s) for s in sents]
        uni = collections.Counter(w for s in sents for w in s)
        self.vocab = {w for w, c in uni.items() if c >= self.unk_min_count}
        self.vocab |= {EOS, UNK}
        self.V = len(self.vocab)
        # words folded into <unk> keep their counts, so <unk>'s mass can be shared
        self.unk_counts = {w: c for w, c in uni.items() if w not in self.vocab}
        self.unk_total = sum(self.unk_counts.values()) or 1
        n = self.order
        self.counts: List[Dict[Tuple, int]] = [dict() for _ in range(n + 1)]
        for s in sents:
            toks = [BOS] * (n - 1) + [self.map(w) for w in s] + [EOS]
            for i in range(n - 1, len(toks)):
                for m in range(1, n + 1):
                    g = tuple(toks[i - m + 1: i + 1])
                    if m > 1 and g[-1] == BOS:
                        continue
                    self.counts[m][g] = self.counts[m].get(g, 0) + 1
        self.N = sum(self.counts[1].values())
        # history totals and number of distinct followers
        self.hist_total: List[Dict[Tuple, int]] = [dict() for _ in range(n + 1)]
        self.hist_types: List[Dict[Tuple, int]] = [dict() for _ in range(n + 1)]
        self.followers: Dict[Tuple, List[Tuple[str, int]]] = collections.defaultdict(list)
        for m in range(2, n + 1):
            for g, c in self.counts[m].items():
                h = g[:-1]
                self.hist_total[m][h] = self.hist_total[m].get(h, 0) + c
                self.hist_types[m][h] = self.hist_types[m].get(h, 0) + 1
                self.followers[h].append((g[-1], c))
        for h in self.followers:
            self.followers[h].sort(key=lambda x: -x[1])
            self.followers[h] = self.followers[h][:60]
        self.top_unigrams = [g[0] for g, _ in sorted(self.counts[1].items(), key=lambda x: -x[1])
                             if g[0] not in (UNK, EOS, BOS, "<num>")][:300]
        if self.smoothing == "kn":
            self._prepare_kn()
        if self.smoothing == "gt":
            self._prepare_gt()
        return self

    def map(self, w: str) -> str:
        return w if w in self.vocab else UNK

    # ------------------------------------------------------- Kneser-Ney
    def _prepare_kn(self):
        n = self.order
        # continuation counts for orders < n : number of distinct left contexts
        self.cont: List[Dict[Tuple, int]] = [dict() for _ in range(n + 1)]
        for m in range(2, n + 1):
            for g in self.counts[m]:
                tail = g[1:]
                self.cont[m - 1][tail] = self.cont[m - 1].get(tail, 0) + 1
        self.cont_hist_total: List[Dict[Tuple, int]] = [dict() for _ in range(n + 1)]
        self.cont_hist_types: List[Dict[Tuple, int]] = [dict() for _ in range(n + 1)]
        for m in range(1, n):
            for g, c in self.cont[m].items():
                h = g[:-1]
                self.cont_hist_total[m][h] = self.cont_hist_total[m].get(h, 0) + c
                self.cont_hist_types[m][h] = self.cont_hist_types[m].get(h, 0) + 1
        self.D = [0.0] * (n + 1)
        for m in range(1, n + 1):
            table = self.counts[m] if m == n else self.cont[m]
            n1 = sum(1 for c in table.values() if c == 1)
            n2 = sum(1 for c in table.values() if c == 2)
            self.D[m] = n1 / (n1 + 2 * n2) if n1 + n2 > 0 else 0.75

    def _p_kn(self, w: str, h: Tuple, m: int, top: bool) -> float:
        if m == 1:
            tot = self.cont_hist_total[1].get((), 0) if self.order > 1 else self.N
            c = self.cont[1].get((w,), 0) if self.order > 1 else self.counts[1].get((w,), 0)
            types = self.cont_hist_types[1].get((), 0) if self.order > 1 else len(self.counts[1])
            D = self.D[1]
            p_lower = 1.0 / self.V
            if tot == 0:
                return p_lower
            return max(c - D, 0) / tot + D * types / tot * p_lower
        h = h[-(m - 1):]
        if top:
            c = self.counts[m].get(h + (w,), 0)
            tot = self.hist_total[m].get(h, 0)
            types = self.hist_types[m].get(h, 0)
        else:
            c = self.cont[m].get(h + (w,), 0)
            tot = self.cont_hist_total[m].get(h, 0)
            types = self.cont_hist_types[m].get(h, 0)
        lower = self._p_kn(w, h, m - 1, False)
        if tot == 0:
            return lower
        D = self.D[m]
        return max(c - D, 0) / tot + D * types / tot * lower

    # ---------------------------------------------- Good-Turing + Katz
    def _prepare_gt(self):
        self.rstar: List[Dict[int, float]] = [dict() for _ in range(self.order + 1)]
        self.disc: List[Dict[int, float]] = [dict() for _ in range(self.order + 1)]
        self.gt_info = {}
        for m in range(1, self.order + 1):
            coc = collections.Counter(self.counts[m].values())
            rstar, p0 = simple_good_turing(coc)
            self.rstar[m] = rstar
            K = self.katz_k
            n1, nk1 = coc.get(1, 0), coc.get(K + 1, 0)
            common = (K + 1) * nk1 / n1 if n1 else 0.0
            for r in range(1, K + 1):
                if r in rstar and abs(1 - common) > 1e-9:
                    d = (rstar[r] / r - common) / (1 - common)
                    self.disc[m][r] = d if 0 < d < 1 else min(0.95, rstar[r] / r)
            self.gt_info[m] = {"N1": n1, "N2": coc.get(2, 0), "N3": coc.get(3, 0),
                               "p_unseen": round(p0, 4),
                               "r*": {r: round(rstar[r], 3) for r in sorted(rstar)[:6]}}

    def _p_uni(self, w: str) -> float:
        c = self.counts[1].get((w,), 0)
        return (c + 0.5) / (self.N + 0.5 * self.V)

    def _p_katz(self, w: str, h: Tuple, m: int) -> float:
        if m == 1:
            return self._p_uni(w)
        h = h[-(m - 1):]
        tot = self.hist_total[m].get(h, 0)
        if tot == 0:
            return self._p_katz(w, h, m - 1)
        c = self.counts[m].get(h + (w,), 0)
        if c > 0:
            return self.disc[m].get(c, 1.0) * c / tot
        return self._alpha(h, m) * self._p_katz(w, h, m - 1)

    def _alpha(self, h: Tuple, m: int) -> float:
        key = (m,) + h
        if key in self._alpha_cache:
            return self._alpha_cache[key]
        tot = self.hist_total[m][h]
        seen_mass, lower_mass = 0.0, 0.0
        for w, c in self._all_followers(h, m):
            seen_mass += self.disc[m].get(c, 1.0) * c / tot
            lower_mass += self._p_katz(w, h, m - 1)
        a = max(1e-9, 1 - seen_mass) / max(1e-9, 1 - lower_mass)
        self._alpha_cache[key] = a
        return a

    def _all_followers(self, h: Tuple, m: int):
        if not hasattr(self, "_full_followers"):
            ff = collections.defaultdict(list)
            for mm in range(2, self.order + 1):
                for g, c in self.counts[mm].items():
                    ff[(mm,) + g[:-1]].append((g[-1], c))
            self._full_followers = ff
        return self._full_followers.get((m,) + h, [])

    # ------------------------------------------------------------ public
    def prob(self, w: str, history: Sequence[str] = ()) -> float:
        n = self.order
        h = tuple([BOS] * (n - 1) + [self.map(x) for x in history])[-(n - 1):] if n > 1 else ()
        w = self.map(w)
        if self.smoothing in ("laplace", "addk"):
            k = 1.0 if self.smoothing == "laplace" else self.k
            c = self.counts[n].get(h + (w,), 0) if n > 1 else self.counts[1].get((w,), 0)
            tot = self.hist_total[n].get(h, 0) if n > 1 else self.N
            return (c + k) / (tot + k * self.V)
        if self.smoothing == "kn":
            return self._p_kn(w, h, n, True)
        return self._p_katz(w, h, n)

    def logprob(self, w: str, history: Sequence[str] = ()) -> float:
        return math.log(max(self.prob(w, history), 1e-12))

    def word_logprob(self, w: str, history: Sequence[str] = (), unseen_share: float = 0.05) -> float:
        """Open-vocabulary word probability: P(<unk>|h) is split between the
        words that were folded into <unk>, proportionally to their counts; a
        never-seen word gets `unseen_share` of one count."""
        lp = self.logprob(w, history)
        if w not in self.vocab:
            lp += math.log(self.unk_counts.get(w, unseen_share) / self.unk_total)
        return lp

    def sentence_logprob(self, sent: Sequence[str]) -> float:
        lp, hist = 0.0, []
        for w in list(sent) + [EOS]:
            lp += self.logprob(w, hist)
            hist.append(w)
        return lp

    def perplexity(self, sents: Iterable[Sequence[str]], per_unit_counts: Optional[List[int]] = None) -> float:
        """Perplexity. If per_unit_counts is given (e.g. #words for a morpheme LM),
        normalise by those counts instead of #tokens so models are comparable."""
        tot_lp, tot_n = 0.0, 0
        for i, s in enumerate(sents):
            tot_lp += self.sentence_logprob(s)
            tot_n += (per_unit_counts[i] if per_unit_counts else len(s)) + 1
        return math.exp(-tot_lp / max(1, tot_n))

    def next_words(self, history: Sequence[str], k: int = 5, prefix: str = "",
                   prefix_index: "PrefixIndex | None" = None) -> List[Tuple[str, float]]:
        n = self.order
        h = tuple([BOS] * (n - 1) + [self.map(x) for x in history])
        cands = []
        for m in range(n, 1, -1):
            cands.extend(w for w, _ in self.followers.get(h[-(m - 1):], []))
        if prefix and prefix_index is not None:
            cands.extend(prefix_index.get(prefix))
        else:
            cands.extend(self.top_unigrams[:100])
        seen, scored = set(), []
        for w in cands:
            if w in seen or w in (UNK, EOS, BOS, "<num>") or (prefix and not w.startswith(prefix)):
                continue
            seen.add(w)
            scored.append((w, self.word_logprob(w, history)))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]

    def generate(self, max_len: int = 20, seed: int | None = None) -> List[str]:
        """Sampling sentences from the LM (Module 2: 'sampling sentences')."""
        rnd = random.Random(seed)
        out: List[str] = []
        for _ in range(max_len):
            cands = self.next_words(out, k=30)
            if not cands:
                break
            ws = [math.exp(lp) for _, lp in cands]
            w = rnd.choices([c for c, _ in cands], weights=ws)[0]
            out.append(w)
            if self.prob(EOS, out[:-1]) > 0.3 and rnd.random() < 0.3:
                break
        return out

    # ------------------------------------------------------------- io
    def save(self, path):
        self._alpha_cache = {}
        if hasattr(self, "_full_followers"):
            del self._full_followers
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path) -> "NGramLM":
        with open(path, "rb") as fh:
            return pickle.load(fh)


class PrefixIndex:
    """prefix -> most frequent words starting with it (for word completion)."""

    def __init__(self, counts: Dict[str, int], max_prefix: int = 8, per_prefix: int = 40):
        tmp: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
        for w, c in counts.items():
            for i in range(1, min(len(w), max_prefix) + 1):
                tmp[w[:i]].append((c, w))
        self.index = {p: [w for _, w in sorted(v, reverse=True)[:per_prefix]] for p, v in tmp.items()}
        self.max_prefix = max_prefix
        self.counts = counts

    def get(self, prefix: str) -> List[str]:
        if len(prefix) <= self.max_prefix:
            return self.index.get(prefix, [])
        base = self.index.get(prefix[: self.max_prefix], [])
        hits = [w for w in base if w.startswith(prefix)]
        if len(hits) < 5:  # rare long prefix: linear scan (still fast for 100k words)
            hits = sorted((w for w in self.counts if w.startswith(prefix)), key=lambda w: -self.counts[w])[:40]
        return hits
