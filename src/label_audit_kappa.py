"""Label audit: agreement between the two annotators and with the dataset labels.

Step 1 (optional, needs the annotation sheets, which hold prompt text and are not in this repo):
  python src/label_audit_kappa.py --sheet-a SHEET_A.csv --sheet-b SHEET_B.csv --key KEY.csv
  writes results/corpus/label_audit_labels.csv (labels only, no text).
Step 2 (runs from the repo alone):
  python src/label_audit_kappa.py
  reads results/corpus/label_audit_labels.csv and writes label_audit_kappa.csv and
  label_audit_per_class.csv next to it.

The annotation sheets came from notebook 08 (300 stratified prompts). Sheet A has the column
label_ashraf, sheet B label_forhad, and the key has intent and judgement_mapped_fixed.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def build_labels(sheet_a, sheet_b, key, out):
    a = pd.read_csv(sheet_a)
    b = pd.read_csv(sheet_b)
    k = pd.read_csv(key)
    m = (a[["sample_id", "label_ashraf"]]
         .merge(b[["sample_id", "label_forhad"]], on="sample_id")
         .merge(k[["sample_id", "intent", "judgement_mapped_fixed"]], on="sample_id"))
    assert len(m) == 300, len(m)
    lab = pd.DataFrame({"sample_id": m["sample_id"],
                        "annotator_A": m["label_ashraf"].str.strip(),
                        "annotator_B": m["label_forhad"].str.strip(),
                        "dataset_label": m["intent"].str.strip(),
                        "judgement_mapped": m["judgement_mapped_fixed"].astype(bool)})
    lab.to_csv(out, index=False)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/corpus")
    ap.add_argument("--sheet-a")
    ap.add_argument("--sheet-b")
    ap.add_argument("--key")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    labels_path = os.path.join(a.dir, "label_audit_labels.csv")
    if a.sheet_a and a.sheet_b and a.key:
        build_labels(a.sheet_a, a.sheet_b, a.key, labels_path)

    lab = pd.read_csv(labels_path)
    A, B, G = lab["annotator_A"], lab["annotator_B"], lab["dataset_label"]
    jm = lab["judgement_mapped"].astype(bool)
    rng = np.random.default_rng(42)
    rows = []

    def add(name, x, y, ci=True):
        r = {"comparison": name, "n": len(x), "raw_agreement": round((x.values == y.values).mean(), 4),
             "cohen_kappa": round(cohen_kappa_score(x, y), 4), "kappa_ci_lo": "", "kappa_ci_hi": ""}
        if ci:
            v = [cohen_kappa_score(x.values[i], y.values[i])
                 for i in [rng.integers(0, len(x), len(x)) for _ in range(a.boot)]]
            r["kappa_ci_lo"] = round(np.percentile(v, 2.5), 4)
            r["kappa_ci_hi"] = round(np.percentile(v, 97.5), 4)
        rows.append(r)

    add("annotator_A_vs_annotator_B", A, B)
    add("annotator_A_vs_dataset", A, G)
    add("annotator_B_vs_dataset", B, G)
    for name, msk in [("judgement_mapped", jm), ("not_judgement_mapped", ~jm)]:
        add(f"annotator_A_vs_dataset_{name}", A[msk], G[msk], False)
        add(f"annotator_B_vs_dataset_{name}", B[msk], G[msk], False)
    kap = pd.DataFrame(rows)
    kap.to_csv(os.path.join(a.dir, "label_audit_kappa.csv"), index=False)
    print(kap.to_string(index=False))

    pc = (pd.DataFrame({"dataset_label": G, "annotator_A_agrees": A == G,
                        "annotator_B_agrees": B == G, "annotators_agree": A == B})
          .groupby("dataset_label")
          .agg(n=("annotator_A_agrees", "size"), annotator_A_agrees=("annotator_A_agrees", "mean"),
               annotator_B_agrees=("annotator_B_agrees", "mean"),
               annotators_agree=("annotators_agree", "mean")).round(3))
    pc.to_csv(os.path.join(a.dir, "label_audit_per_class.csv"))
    print(pc.to_string())


if __name__ == "__main__":
    main()
