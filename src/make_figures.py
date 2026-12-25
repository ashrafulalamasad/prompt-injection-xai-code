"""Draw Figs. 1, 3, 4 and 5 of the paper from the result files in results/.

    python src/make_figures.py --results results --out results/figures

Fig. 2 (the methodology overview) is TikZ code in the paper's LaTeX source.
Every figure is written as a vector PDF.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

CLASSES = ["benign", "direct_injection", "system_extraction", "role_hijack",
           "obfuscation", "tool_abuse", "indirect_injection"]
SHORT = ["Benign", "Direct inj.", "System extr.", "Role hijack", "Obfuscation", "Tool abuse", "Indirect inj."]
SOURCES = {
    "hackaprompt": "Neuralchemy: HackAPrompt", "core": "Neuralchemy: core",
    "synthetic_threat": "Neuralchemy: synthetic threat", "synthetic_benign": "Neuralchemy: synthetic benign",
    "synthetic_short": "Neuralchemy: synthetic short", "agentic-prompt-injection-5k": "Agentic Prompt Injection 5K",
    "english-prompt-injection-3k": "English Prompt Injection 3K", "saluteface-classification": "Saluteface (train only)",
    "llmail-inject-challenge": "LLMail-Inject", "shieldlm-prompt-injection": "ShieldLM",
    "mirror-prompt-injection": "Mirror Prompt Injection", "nemotron-indirect": "NVIDIA Nemotron Indirect",
    "cad-data": "CAD-data"}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, s, dx):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def fig1(R):
    c = pd.read_csv(f"{R}/corpus/class_split_source.csv")
    piv = c.pivot_table(index="source", columns="intent", values="rows", aggfunc="sum", fill_value=0)[CLASSES]
    piv = piv.loc[piv.sum(axis=1).sort_values(ascending=False).index]
    v = piv.values
    fig, ax = plt.subplots(figsize=(6.4, 3.9), constrained_layout=True)
    im = ax.imshow(np.ma.masked_equal(v, 0), cmap="Blues", norm=LogNorm(vmin=1, vmax=v.max()), aspect="auto")
    for i in range(v.shape[0]):
        for j in range(7):
            # the scale is logarithmic, so white text is needed from about 240 prompts upwards
            ax.text(j, i, f"{v[i, j]:,}" if v[i, j] else "\u2013", ha="center", va="center", fontsize=7,
                    color="white" if v[i, j] > 240 else "black")
    ax.set_xticks(range(7), SHORT, rotation=30, ha="right")
    ax.set_yticks(range(len(piv)), [f"{SOURCES[s]} (n={piv.loc[s].sum():,})" for s in piv.index])
    ax.set_title(f"Prompts per source and class (all splits, n = {v.sum():,})")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01).set_label("Prompts (log scale)")
    return fig


def fig3(R):
    p = pd.read_csv(f"{R}/predictions/random_test_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=True)
    for ax, m, name, L in zip(axes, ["distilbert", "deberta"], ["DistilBERT", "DeBERTa-v3-base"], "ab"):
        cm = pd.crosstab(p.label, p[f"{m}_42_pred"]).reindex(index=range(7), columns=range(7), fill_value=0).values
        cm = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cm[i, j]:.2f}" if cm[i, j] >= 0.005 else "0", ha="center", va="center",
                        fontsize=7, color="white" if cm[i, j] > 0.55 else "black")
        ax.set_xticks(range(7), SHORT, rotation=40, ha="right")
        ax.set_yticks(range(7), SHORT if L == "a" else [])
        ax.set_xlabel("Predicted class")
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.set_title(f"{name} (seed 42)")
        letter(ax, L, -0.42 if L == "a" else -0.07)
    axes[0].set_ylabel("True class")
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02, ticks=[0, 0.5, 1]).set_label("Share of true class")
    return fig


def fig4(R):
    rb = pd.read_csv(f"{R}/robustness/robustness_summary.csv")
    ps = pd.read_csv(f"{R}/robustness/payload_summary.csv")
    cols = ["benign_fpr", "macro_f1"]
    for m in ["distilbert", "deberta"]:  # payload splitting comes from notebook 23
        rb.loc[(rb.model == m) & (rb.version == "payload_split"), cols] = ps.loc[ps.model == m, cols].iloc[0].values
    names = {"original": "Original", "typos": "Typos", "paraphrase": "Paraphrase", "payload_split": "Payload split",
             "spanish": "Spanish", "homoglyph": "Homoglyphs", "leet": "Leetspeak", "rot13": "ROT13",
             "bangla": "Bangla", "zero_width": "Zero-width chars", "hex": "Hexadecimal", "base64": "Base64"}
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4), sharey=True, constrained_layout=True)
    look = {"distilbert": dict(marker="o", color="#1f5fa8", label="DistilBERT"),
            "deberta": dict(marker="s", color="#d1702b", label="DeBERTa-v3-base", mfc="none")}
    for ax, col, title, L in [(axes[0], "macro_f1", "Seven-class macro-F1", "a"),
                              (axes[1], "benign_fpr", "Benign false-positive rate", "b")]:
        for m, s in look.items():
            ax.plot(rb[rb.model == m].set_index("version").loc[list(names), col].values, y, ls="none", ms=5.5, **s)
        ax.set_xlim(-0.03, 1.03)
        ax.set_title(title)
        ax.grid(axis="x", lw=0.4, alpha=0.4)
        letter(ax, L, -0.29 if L == "a" else -0.07)
    axes[0].set_yticks(y, list(names.values()))
    axes[0].set_xlabel("Macro-F1 (higher = better)")
    axes[1].set_xlabel("Benign FPR (lower = better)")
    axes[1].legend(loc="center", bbox_to_anchor=(0.5, 0.2))
    return fig


def fig5(R):
    d = pd.read_csv(f"{R}/explanations/faithfulness_n300_per_prompt.csv")
    d = d[d.version == "original"]
    keep = set.intersection(*(set(g.sample_id) for _, g in d.groupby("method")))  # the 299 shared prompts
    d = d[d.sample_id.isin(keep)]
    ks = list(range(5, 55, 5))
    look = [("lime", "LIME", "#1f5fa8", "o", "-"), ("shap", "SHAP", "#d1702b", "s", "-"),
            ("attention", "Attention", "#3a8a4a", "^", "--"), ("ig", "Integrated Gradients", "#7a4fa0", "D", "--"),
            ("random", "Random", "#808080", "x", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    for m, n, c, mk, ls in look:
        ax.plot(ks, d[d.method == m][[f"comp_{k}" for k in ks]].mean().values, marker=mk, ls=ls, color=c, ms=4,
                label=n, mfc="white" if m in ("shap", "ig") else c)
    ax.set_xticks([5, 10, 20, 30, 40, 50])
    ax.set_xlim(2, 53)
    ax.set_xlabel("Words removed (% of prompt)")
    ax.set_ylabel("Comprehensiveness (higher = better)")
    ax.set_title(f"Same {len(keep)} test prompts")
    ax.legend(loc="upper left", fontsize=7)
    letter(ax, "a", -0.25)
    ax = axes[1]
    pc = d.pivot_table(index="true", columns="method", values="comp_10").reindex(CLASSES)
    n_cls = d[d.method == "lime"].groupby("true").size().reindex(CLASSES)
    x, w = np.arange(7), 0.2
    for i, (m, n, c, mk, ls) in enumerate(look[:4]):
        ax.bar(x + (i - 1.5) * w, pc[m].values, width=w, color=c, label=n, hatch=None if i < 2 else ("//" if i == 2 else ".."),
               edgecolor="white" if i < 2 else c, fill=i < 2, lw=0.6)
    names = ["Benign", "Direct", "Extract.", "Hijack", "Obfusc.", "Tool ab.", "Indirect"]
    ax.set_xticks(x, [f"{a}\n{b}" for a, b in zip(names, n_cls)])
    ax.set_ylabel("Comprehensiveness at 10%")
    ax.set_title("By true class (n below each class)")
    ax.legend(ncol=4, loc="upper center", fontsize=7, columnspacing=0.7, handlelength=1.1, handletextpad=0.4, borderaxespad=0.1)
    letter(ax, "b", -0.13)
    for ax in axes:
        ax.set_ylim(0, 0.62)
    return fig


FIGURES = {"fig1_corpus": fig1, "fig3_confusion": fig3, "fig4_robustness": fig4, "fig5_faithfulness": fig5}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    for name, draw in FIGURES.items():
        f = draw(a.results)
        f.savefig(os.path.join(a.out, name + ".pdf"))
        plt.close(f)
        print("wrote", name + ".pdf")
