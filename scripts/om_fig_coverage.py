"""Figure: miss rate against token coverage, the four open models and GPT-6 Luna side by side.

    .venv/Scripts/python.exe scripts/om_fig_coverage.py

Reads outputs/omission/<model>/analysis.json and luna_cover/results.json, writes paper/figures/coverage_law.pdf. Same bins and fits for every model.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OM = ROOT / "outputs/omission"
MODELS = (("llava", "LLaVA-1.5-7B"), ("qwen", "Qwen2.5-VL-3B"), ("qwen7b", "Qwen2.5-VL-7B"), ("internvl", "InternVL3-8B"), ("luna", "GPT-6 Luna"))
LABEL = {"base": "base", "pad": "pad", "half": "×0.5", "high": "×2", "low": "1 tile"}
COLOR, MARK = ("#2468bd", "#f26522", "#119a80"), ("o", "s", "^")
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
                         "axes.edgecolor": MUTED, "xtick.color": TEXT, "ytick.color": TEXT, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.45), sharey=True)
    for ax, (m, name) in zip(axes, MODELS):
        laws = (json.loads((OM / "luna_cover/results.json").read_text(encoding="utf-8")) if m == "luna"
                else json.loads((OM / m / "analysis.json").read_text(encoding="utf-8")))["R2"]
        laws = laws if m == "luna" else laws["per_config"]
        for j, (c, e) in enumerate(laws.items()):
            x = np.logspace(0, np.log10(2001), 200)  # 1 + k
            z = e["tokens_law"]["intercept"] + e["tokens_law"]["slope"] * np.log2(x)
            ax.plot(x, 100 / (1 + np.exp(-z)), color=COLOR[j], linewidth=1.3, label=LABEL[c], marker=MARK[j], markevery=[], markersize=3.2)
            ax.plot([1 + b["median_tokens"] for b in e["bins"]], [b["miss_rate"] for b in e["bins"]], MARK[j], color=COLOR[j],
                    markersize=3.4, markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(-4, 88)
        ax.set_yticks(range(0, 81, 40))
        ax.set_title(name, fontsize=8.5, fontweight="bold", color=TEXT, pad=4)
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=2, labelsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        handles = [plt.Line2D([], [], color=COLOR[j], marker=MARK[j], markersize=3.4, linewidth=1.3, label=LABEL[c]) for j, c in enumerate(laws)]
        ax.legend(handles=handles, frameon=False, fontsize=7.2, loc="upper right", handlelength=1.6, borderaxespad=0.1, labelspacing=0.25)
    axes[0].set_ylabel("Miss rate (%)", color=TEXT)
    fig.supxlabel("1 + visual cells intersecting the object (log scale)", fontsize=8, color=TEXT, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.7, rect=(0, 0.055, 1, 1))
    out = ROOT / "paper/figures/coverage_law.pdf"
    fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(OM / "figures/coverage_law_paper.png", dpi=200)
    print(out)


if __name__ == "__main__":
    main()
