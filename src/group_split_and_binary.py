"""Seven-class and attack-vs-benign scores of every model and seed, on the random and the group split.

Inputs (predicted class and attack score 1 - P(benign) per prompt; hashes only, no prompt text):
  results/predictions/random_test_predictions.csv   4,523 prompts of the random-split test set
  results/predictions/group_test_predictions.csv    5,657 prompts of the group-split test part;
                                                    the 272 Saluteface rows are not scored
Outputs:
  results/models/all_models_by_seed.csv             Tables 5 and 6, and the scores without the largest template family
  results/models/mcnemar_random_seed42.csv          exact McNemar tests between the seed-42 models, Holm-corrected
  results/leakage/group_family_bootstrap.csv        difference in macro-F1 between two models on the group split,
                                                    averaged over seeds; whole template families are resampled
Usage: python src/group_split_and_binary.py
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata

NAMES = {"logreg": "Logistic regression", "random_forest": "Random forest", "xgboost": "XGBoost",
         "distilbert": "DistilBERT", "deberta": "DeBERTa"}


def macro_f1(y, p):
    return float(np.mean([2 * ((y == k) & (p == k)).sum() / max((y == k).sum() + (p == k).sum(), 1) for k in range(7)]))


def auroc(b, s):
    r = rankdata(s)
    n1, n0 = b.sum(), (~b).sum()
    return (r[b].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def scores(y, p, s):
    b, q = y > 0, p > 0
    pr, rc = (b & q).sum() / q.sum(), (b & q).sum() / b.sum()
    return {"n": len(y), "macro_f1": macro_f1(y, p), "accuracy": (y == p).mean(), "precision": pr, "recall": rc,
            "f1": 2 * pr * rc / (pr + rc), "fpr": (q & ~b).sum() / (~b).sum(), "auroc": auroc(b, s)}


def runs(d):
    """(model, seed, column stem); logistic regression is deterministic, so one fit serves the three seeds."""
    for m in NAMES:
        for s in (42, 43, 44):
            yield m, s, f"{m}_{42 if m == 'logreg' else s}"


def family_bootstrap(d, pairs, boot, seed):
    y, cl = d["label"].values, pd.factorize(d["family"])[0]
    K = cl.max() + 1

    def counts(p):
        c = np.zeros((K, 7, 3))
        np.add.at(c, (cl, y, 2), 1)
        np.add.at(c, (cl, p, 1), 1)
        ok = y == p
        np.add.at(c, (cl[ok], y[ok], 0), 1)
        return c.reshape(K, -1)

    w = np.vstack([np.ones(K), np.random.default_rng(seed).multinomial(K, np.ones(K) / K, size=boot)])
    f1 = {}
    for m in {x for p in pairs for x in p}:
        per_seed = []
        for s in ((42,) if m == "logreg" else (42, 43, 44)):
            z = (w @ counts(d[f"{m}_{s}_pred"].values)).reshape(-1, 7, 3)
            per_seed.append((2 * z[:, :, 0] / np.maximum(z[:, :, 1] + z[:, :, 2], 1)).mean(1))
        f1[m] = np.mean(per_seed, 0)
    for a, b in pairs:
        diff = f1[a] - f1[b]
        lo, hi = np.percentile(diff[1:], [2.5, 97.5])
        yield {"a": NAMES[a], "b": NAMES[b], "families": K, "prompts": len(d), "difference": round(diff[0], 4),
               "ci_lo": round(lo, 4), "ci_hi": round(hi, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    path = lambda *p: os.path.join(a.results, *p)
    rnd = pd.read_csv(path("predictions", "random_test_predictions.csv"))
    grp = pd.read_csv(path("predictions", "group_test_predictions.csv"))
    grp = grp[~grp["is_saluteface"]].reset_index(drop=True)
    big = grp["family"].value_counts().index[0]
    sets = {"random": rnd, "group": grp, "group_no_template": grp[~grp["template_in_train"]],
            "group_no_big_family": grp[grp["family"] != big]}
    rows = [{"split": n, "model": NAMES[m], "seed": s,
             **scores(d["label"].values, d[f"{c}_pred"].values, d[f"{c}_attack"].values)}
            for n, d in sets.items() for m, s, c in runs(d)]
    out = pd.DataFrame(rows)
    out.round(6).to_csv(path("models", "all_models_by_seed.csv"), index=False)
    print(out.groupby(["split", "model"], sort=False)[["macro_f1", "accuracy", "f1", "fpr"]].agg(["mean", "std"]).round(4).to_string())

    y, tests = rnd["label"].values, []
    for m, n in itertools.combinations(NAMES, 2):
        c1, c2 = rnd[f"{m}_42_pred"].values == y, rnd[f"{n}_42_pred"].values == y
        n1, n2 = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
        tests.append({"a": NAMES[m], "b": NAMES[n], "only_a_right": n1, "only_b_right": n2, "p": binomtest(n1, n1 + n2).pvalue})
    t = pd.DataFrame(tests).sort_values("p").reset_index(drop=True)
    t["p_holm"] = np.minimum(1, np.maximum.accumulate(t["p"] * (len(t) - np.arange(len(t)))))
    t.to_csv(path("models", "mcnemar_random_seed42.csv"), index=False)
    print(t.to_string())

    pairs = [("deberta", "distilbert"), ("deberta", "logreg"), ("distilbert", "logreg")]
    b = pd.DataFrame([{"test_set": n, **r} for n in ("group", "group_no_big_family")
                      for r in family_bootstrap(sets[n].reset_index(drop=True), pairs, a.boot, 42)])
    b.to_csv(path("leakage", "group_family_bootstrap.csv"), index=False)
    print(b.to_string())


if __name__ == "__main__":
    main()
