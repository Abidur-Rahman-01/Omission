"""Figure: small-object recall on the fresh set at the answer's FPR, per model and read-out (outputs/omission/baselines.json).

    .venv/Scripts/python.exe scripts/om_fig_readout.py

Writes paper/figures/readout_recall.pdf. Palette: neutral gray for the answer, then the reference categorical slots
(orange, aqua, blue), checked for normal-vision and CVD separation (OKLab dE >= 12 on every pair).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MODELS = (("llava", "LLaVA-1.5\n7B"), ("qwen", "Qwen2.5-VL\n3B"), ("qwen7b", "Qwen2.5-VL\n7B"), ("internvl", "InternVL3\n8B"),
          ("luna", "GPT-6\nLuna"))
SERIES = (("O", "Answer", "#5c5c5c"), ("VCD", "VCD", "#f47230"), ("O+prior", "Answer + category prior", "#00b894"),
          ("Q", "Probe read-out Q", "#257de0"))
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main():
    r = json.loads((ROOT / "outputs/omission/baselines.json").read_text(encoding="utf-8"))
    r["luna"] = {"matched_fresh": {"O": json.loads((ROOT / "outputs/omission/luna_cover/results.json").read_text(encoding="utf-8"))["fresh"]["recall_small"]}}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.9, 2.05))
    width, gap = 0.19, 0.012
    for j, (key, label, color) in enumerate(SERIES):
        xs, ys = [], []
        for i, (m, _) in enumerate(MODELS):
            e = r[m]
            value = e.get("B2", {}).get("matched", {}).get("VCD") if key == "VCD" else e["matched_fresh"].get(key)
            if value is None:
                continue
            xs.append(i + (0 if m == "luna" else j - 1.5) * width)
            ys.append(value)
        bars = ax.bar(xs, ys, width - 2 * gap, color=color, label=label, zorder=3, linewidth=0)
        for i, (b, v) in enumerate(zip(bars, ys)):
            if key == "Q" or (key == "O" and i == len(MODELS) - 1):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks(range(len(MODELS)), [n for _, n in MODELS])
    ax.set_ylabel("Small-object recall (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=6.8, handlelength=1.0,
              columnspacing=1.0, labelcolor=TEXT)
    fig.tight_layout(pad=0.2)
    out = ROOT / "paper/figures/readout_recall.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(out)


if __name__ == "__main__":
    main()
