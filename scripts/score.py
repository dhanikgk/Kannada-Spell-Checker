#!/usr/bin/env python3
"""Score predictions against gold (same ids).  correct: word & sentence accuracy;
nextword: top-1 / top-k accuracy, MRR; morph: root and root+suffix accuracy."""
import argparse
import csv
import json


def load(path):
    if path.endswith(".jsonl"):
        return {str(o["id"]): o for o in map(json.loads, open(path, encoding="utf-8")) if o}
    rows = list(csv.reader(open(path, encoding="utf-8"), delimiter="\t"))
    return {r[0]: r[1:] for r in rows[1:] if r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["correct", "nextword", "morph"])
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", required=True)
    a = ap.parse_args()
    P, G = load(a.pred), load(a.gold)
    if a.task == "correct":
        wc = wt = sc = 0
        for k, g in G.items():
            p = P.get(k, [""])[0].split()
            g = g[0].split()
            wt += len(g)
            wc += sum(x == y for x, y in zip(p, g))
            sc += p == g
        print(f"word accuracy {100*wc/wt:.2f}%   sentence exact match {100*sc/len(G):.2f}%  (n={len(G)})")
    elif a.task == "nextword":
        t1 = tk = rr = 0
        for k, g in G.items():
            preds = P[k]["prediction"] if k in P else []
            gold = g["gold"]
            t1 += preds[:1] == [gold]
            tk += gold in preds
            rr += 1 / (preds.index(gold) + 1) if gold in preds else 0
        n = len(G)
        print(f"top-1 {100*t1/n:.2f}%   top-k {100*tk/n:.2f}%   MRR {rr/n:.3f}  (n={n})")
    else:
        r_ok = f_ok = 0
        for k, g in G.items():
            p = P.get(k, ["\t\t"])[0].split("\t") if isinstance(P.get(k), list) else ["", ""]
            p = (p + ["", ""])[:2]
            r_ok += p[0] == g[0]
            f_ok += p[0] == g[0] and p[1] == (g[1] if len(g) > 1 else "")
        print(f"root accuracy {100*r_ok/len(G):.2f}%   root+suffix {100*f_ok/len(G):.2f}%  (n={len(G)})")


if __name__ == "__main__":
    main()
