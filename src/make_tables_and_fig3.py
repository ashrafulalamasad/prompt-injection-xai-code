"""Recompute the corrected seed-42 tables and Fig. 3 of the paper from saved predictions.

Produces (in --out):
  table7_template_removed_seed42.csv   Table 8: macro-F1 on the full test set and with template rows removed
  per_source_seed42.csv                Table A.1: per-source accuracy and macro-F1 (DistilBERT, DeBERTa)
  binary_metrics_with_ci_seed42.csv    Table 7: attack-vs-benign AUROC and TPR at 1%/5% FPR, bootstrap 95% CIs
  fig3_confusion_rownorm.png           row-normalised confusion matrices (the paper uses src/make_figures.py)

Inputs (in --data), written by the notebooks in notebooks/:
  test.csv                  test split (columns include label, source); 4,523 rows
  test_template_mask.csv    same row order, column is_template (from notebook 09)
  <key>_pred.csv            columns true,pred for each model key below
  <key>_proba.csv           one probability column per class, benign first

All models are the seed-42 runs; XGBoost is the class-weighted version.
Usage: python src/make_tables_and_fig3.py --data path/to/files --out results/leakage
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

MODELS = {
    "lr": "Logistic Regression",
    "rf": "Random Forest",
    "xgb": "XGBoost (class-weighted)",
    "distilbert": "DistilBERT",
    "deberta": "DeBERTa-v3-base",
}
LABELS = ["Benign", "Direct inj.", "System extr.", "Role hijack", "Obfuscation", "Tool abuse", "Indirect inj."]


def tpr_at(y, s, fpr_max):
    fp, tp, _ = roc_curve(y, s)
    ok = fp <= fpr_max
    return float(tp[ok].max()) if ok.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/leakage")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    test = pd.read_csv(os.path.join(a.data, "test.csv"))
    mask = pd.read_csv(os.path.join(a.data, "test_template_mask.csv"))
    assert len(test) == len(mask) == 4523, (len(test), len(mask))
    y = test["label"].astype(int).values
    tmpl = mask["is_template"].astype(bool).values
    src = test["source"].values

    preds, probas = {}, {}
    for k in MODELS:
        p = pd.read_csv(os.path.join(a.data, f"{k}_pred.csv"))
        assert (p["true"].values == y).all(), f"{k}: labels do not match test.csv order"
        preds[k] = p["pred"].values
        probas[k] = pd.read_csv(os.path.join(a.data, f"{k}_proba.csv"))

    # Table 7
    rows = []
    for k, name in MODELS.items():
        full = f1_score(y, preds[k], average="macro")
        tr = f1_score(y[~tmpl], preds[k][~tmpl], average="macro")
        rows.append({"model": name, "seed": 42, "macro_f1_full": round(full, 4),
                     "macro_f1_template_removed": round(tr, 4), "drop": round(tr - full, 4),
                     "acc_template_removed": round(accuracy_score(y[~tmpl], preds[k][~tmpl]), 4)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "table7_template_removed_seed42.csv"), index=False)
    print("template rows removed:", int(tmpl.sum()), "remaining:", int((~tmpl).sum()))

    # per source
    rows = []
    for s in sorted(set(src)):
        i = src == s
        r = {"source": s, "n": int(i.sum()), "n_template": int(tmpl[i].sum())}
        for k in ("distilbert", "deberta"):
            r[f"{k}_acc"] = round(accuracy_score(y[i], preds[k][i]), 4)
            r[f"{k}_macro_f1"] = round(f1_score(y[i], preds[k][i], average="macro", zero_division=0), 4)
        rows.append(r)
    pd.DataFrame(rows).sort_values("n", ascending=False).to_csv(
        os.path.join(a.out, "per_source_seed42.csv"), index=False)

    # binary attack-vs-benign metrics with bootstrap CIs
    ya = (y != 0).astype(int)
    rng = np.random.default_rng(42)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(a.boot)]
    rows = []
    for k, name in MODELS.items():
        P = probas[k]
        cols = [c for c in P.columns if c not in ("true", "pred", "label")]
        assert cols[0] == "benign", cols
        s = 1 - P[cols[0]].values
        bau = [roc_auc_score(ya[i], s[i]) for i in idx]
        bt1 = [tpr_at(ya[i], s[i], 0.01) for i in idx]
        rows.append({"model": name, "auroc": round(roc_auc_score(ya, s), 4),
                     "auroc_ci": f"[{np.percentile(bau, 2.5):.4f}, {np.percentile(bau, 97.5):.4f}]",
                     "tpr_at_fpr1": round(tpr_at(ya, s, 0.01), 4),
                     "tpr1_ci": f"[{np.percentile(bt1, 2.5):.4f}, {np.percentile(bt1, 97.5):.4f}]",
                     "tpr_at_fpr5": round(tpr_at(ya, s, 0.05), 4)})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "binary_metrics_with_ci_seed42.csv"), index=False)

    # Fig. 3
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), constrained_layout=True)
    for ax, k, letter in zip(axes, ("distilbert", "deberta"), "ab"):
        c = confusion_matrix(y, preds[k], labels=range(7))
        cm = c / c.sum(1, keepdims=True)
        print(MODELS[k], "per-class recall:", np.round(np.diag(cm), 3))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(7):
            for j in range(7):
                v = cm[i, j]
                ax.text(j, i, f"{v:.2f}" if v >= 0.005 else "0", ha="center", va="center",
                        fontsize=7, color="white" if v > 0.55 else "black")
        ax.set_xticks(range(7))
        ax.set_xticklabels(LABELS, rotation=40, ha="right")
        ax.set_yticks(range(7))
        ax.set_yticklabels(LABELS if k == "distilbert" else [])
        ax.set_xlabel("Predicted class")
        if k == "distilbert":
            ax.set_ylabel("True class")
        ax.set_title(f"{MODELS[k]} (seed 42)", loc="left")
        ax.text(-0.42 if k == "distilbert" else -0.06, 1.02, letter, transform=ax.transAxes,
                fontweight="bold", fontsize=10, va="bottom")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Share of true class")
    cb.set_ticks([0, 0.5, 1])
    fig.savefig(os.path.join(a.out, "fig3_confusion_rownorm.png"))
    print("wrote tables and figure to", a.out)


if __name__ == "__main__":
    main()
