"""Compare five explanation methods on the same 60 test examples (paper, faithfulness section).

Inputs (both in results/explanations/):
  faithfulness_shap_lime.csv               corrected SHAP and seeded LIME (notebook 23)
  faithfulness_erasure_attention_ig_random.csv   attention, Integrated Gradients, random (notebook 19)

Writes results/explanations/faithfulness_five_methods_same60.csv (means per method and k)
and faithfulness_paired_tests_same60.csv (paired bootstrap at k = 10% of words).
Usage: python src/compare_faithfulness.py --dir results/explanations
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/explanations")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    sl = pd.read_csv(os.path.join(a.dir, "faithfulness_shap_lime.csv"))
    other = pd.read_csv(os.path.join(a.dir, "faithfulness_erasure_attention_ig_random.csv"))
    ids = set(sl["example"])
    other = other[other["example"].isin(ids)][sl.columns.intersection(other.columns)]
    allm = pd.concat([sl, other], ignore_index=True)
    is_aopc = allm["k_frac"].astype(str) == "aopc"
    num = allm[~is_aopc].copy()
    num["k_frac"] = num["k_frac"].astype(float)

    counts = num[num["k_frac"] == 0.1].groupby("method").size()
    assert (counts == 60).all(), counts

    rows = []
    for m, g in num.groupby("method"):
        for k, gk in g.groupby("k_frac"):
            rows.append({"method": m, "k_frac": k, "n": len(gk),
                         "comprehensiveness": round(gk["comprehensiveness"].mean(), 4),
                         "sufficiency_drop": round(gk["sufficiency_deyoung_drop"].mean(), 4)})
    aopc = allm[is_aopc].groupby("method")["comprehensiveness"].mean().round(4)
    summ = pd.DataFrame(rows)
    summ["aopc"] = summ["method"].map(aopc)
    summ.to_csv(os.path.join(a.dir, "faithfulness_five_methods_same60.csv"), index=False)
    print(summ.to_string(index=False))

    w = num[num["k_frac"] == 0.1].pivot(index="example", columns="method", values="comprehensiveness")
    rng = np.random.default_rng(42)
    pairs = [("lime", "shap"), ("lime", "attention"), ("shap", "attention"), ("lime", "ig"),
             ("shap", "ig"), ("attention", "ig"), ("lime", "random"), ("shap", "random"),
             ("attention", "random"), ("ig", "random")]
    out = []
    for x, z in pairs:
        d = (w[x] - w[z]).dropna().values
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(a.boot)]
        out.append({"a": x, "b": z, "n": len(d), "mean_diff": round(d.mean(), 4),
                    "ci_lo": round(np.percentile(bs, 2.5), 4), "ci_hi": round(np.percentile(bs, 97.5), 4)})
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(a.dir, "faithfulness_paired_tests_same60.csv"), index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
