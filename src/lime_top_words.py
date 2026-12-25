"""Per-class words with the largest summed positive LIME weight, for the first 60-prompt sample.

Table 13 of the paper uses results/explanations/lime_top_words_n300.csv, which notebook 28 writes for all 300 prompts.

Input: the LIME rankings JSON written by notebook 23 for the 60-prompt subset
(dict: sample_id -> {"true", "pred", "words", "lime", ...}).
Only correctly classified prompts are used. A word is kept if it has positive
LIME weight in at least two prompts of the class; the number in brackets is
that count of prompts. Words are lower-cased and stripped of punctuation.

Usage:
    python src/lime_top_words.py path/to/rankings_lime_60.json \
        --out results/explanations/lime_top_words_per_class.csv
"""
import argparse
import json
import string
from collections import defaultdict

import pandas as pd

NAMES = {0: "benign", 1: "direct_injection", 2: "system_extraction", 3: "role_hijack",
         4: "obfuscation", 5: "tool_abuse", 6: "indirect_injection"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rankings")
    ap.add_argument("--out", default="results/explanations/lime_top_words_per_class.csv")
    ap.add_argument("--top", type=int, default=6)
    a = ap.parse_args()

    rankings = json.load(open(a.rankings, encoding="utf-8"))
    agg = defaultdict(lambda: defaultdict(list))
    n_correct = defaultdict(int)
    for r in rankings.values():
        if r["true"] != r["pred"]:
            continue
        c = NAMES[int(r["pred"])]
        n_correct[c] += 1
        seen = {}
        for w, v in zip(r["words"], r["lime"]):
            k = w.strip(string.punctuation + "\u201c\u201d\u2018\u2019").lower()
            if not k or v <= 0:
                continue
            seen[k] = max(seen.get(k, 0), v)
        for k, v in seen.items():
            agg[c][k].append(v)

    rows = []
    for c in NAMES.values():
        cand = [(k, sum(v), len(v)) for k, v in agg[c].items() if len(v) >= 2]
        cand.sort(key=lambda t: -t[1])
        rows.append({"class": c, "n_correct": n_correct[c],
                     "top_words": "; ".join(f"{k} ({n})" for k, s, n in cand[:a.top])})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
