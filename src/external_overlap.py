"""Exact overlap of the InjecAgent and BIPIA prompts with the corpus, by hash.

Uses only the released split file (results/corpus/split_ids.csv): each prompt is
normalised as in notebook 01 (lower case, whitespace collapsed), hashed with SHA-256
and looked up. No corpus text is needed.

Usage (after cloning the two benchmarks):
    git clone --depth 1 https://github.com/uiuc-kang-lab/InjecAgent
    git clone --depth 1 https://github.com/microsoft/BIPIA
    python src/external_overlap.py --injecagent InjecAgent --bipia BIPIA \
        --out results/leakage/external_overlap_injecagent_bipia.csv
"""
import argparse
import hashlib
import json
import os
import re

import pandas as pd


def norm(t):
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def sha(t):
    return hashlib.sha256(norm(t).encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-ids", default="results/corpus/split_ids.csv")
    ap.add_argument("--injecagent", required=True, help="folder of the cloned InjecAgent repository")
    ap.add_argument("--bipia", required=True, help="folder of the cloned BIPIA repository")
    ap.add_argument("--out", default="results/leakage/external_overlap_injecagent_bipia.csv")
    a = ap.parse_args()

    ids = pd.read_csv(a.split_ids)
    where = dict(zip(ids["sha256_norm_text"], zip(ids["split"], ids["source"])))

    sets = {}
    texts = []
    for fn in ["test_cases_dh_base.json", "test_cases_ds_base.json"]:
        texts += [str(r["Tool Response"]) for r in json.load(open(os.path.join(a.injecagent, "data", fn)))]
    sets["injecagent_tool_responses"] = texts
    for fn in ["text_attack_test.json", "code_attack_test.json"]:
        data = json.load(open(os.path.join(a.bipia, "benchmark", fn)))
        sets["bipia_" + fn.replace("_test.json", "")] = [t for lst in data.values() for t in lst]

    rows = []
    for name, t in sets.items():
        hits = [where.get(sha(x)) for x in t]
        hits = [h for h in hits if h]
        by_split = pd.Series([h[0] for h in hits]).value_counts().to_dict() if hits else {}
        by_src = pd.Series([h[1] for h in hits]).value_counts().to_dict() if hits else {}
        rows.append({"benchmark": name, "n": len(t), "in_corpus": len(hits),
                     "in_train": by_split.get("train", 0), "in_validation": by_split.get("validation", 0),
                     "in_test": by_split.get("test", 0), "sources": ";".join(f"{k}:{v}" for k, v in by_src.items())})
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
