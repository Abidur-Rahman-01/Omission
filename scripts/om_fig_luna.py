"""Figures: directing five models to their own misses (chart), and what GPT-6 Luna answered on example images.

    .venv/Scripts/python.exe scripts/om_fig_luna.py      -> paper/figures/{five_models,luna_examples}.pdf
"""
from __future__ import annotations

import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

import om_compare as C
import om_luna_find as J
import om_luna_use as U

ROOT, OM = C.ROOT, C.OM
GRAY, ORANGE, BLUE, TEXT, MUTED, GRID = "#8a8a8a", "#f47230", "#257de0", "#1f1f1f", "#6b6b6b", "#e6e6e6"
SAVE = {"metadata": {"Creator": None, "Producer": None, "CreationDate": None}}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7.5, "axes.edgecolor": MUTED,
                     "xtick.color": TEXT, "ytick.color": MUTED, "pdf.fonttype": 42})


def chart():
    a, u = C.read(OM / "restore.json"), C.read(OM / "luna_use/results.json")["COCO"]["arms"]
    groups = [(n, [a[m]["recovery"][k] for k in ("sham", f"boost:shift:x{a[m]['alpha']}", f"boost:own:x{a[m]['alpha']}")])
              for m, n in (("llava", "LLaVA-1.5\n7B"), ("qwen", "Qwen2.5-VL\n3B"), ("qwen7b", "Qwen2.5-VL\n7B"), ("internvl", "InternVL3\n8B"))]
    groups += [("GPT-6 Luna\ncoordinates", [u[k]["recovered"] for k in ("again", "cue_else", "cue_own")]), ("GPT-6 Luna\nred outline", [u[k]["recovered"] for k in ("again", "line_else", "line_own")])]
    fig, ax = plt.subplots(figsize=(5.6, 1.95))
    for j, (label, color) in enumerate((("not directed", GRAY), ("directed elsewhere", ORANGE), ("directed to the object", BLUE))):
        x = [i + (0.35 if i > 3 else 0) + (j - 1) * 0.26 for i in range(len(groups))]
        v = [g[1][j] for g in groups]
        y = [e["estimate"] for e in v]
        ax.bar(x, y, 0.235, color=color, label=label, zorder=3)
        ax.errorbar(x, y, [[max(0, e["estimate"] - e["lo"]) for e in v], [max(0, e["hi"] - e["estimate"]) for e in v]], fmt="none", ecolor=TEXT, elinewidth=0.7, capsize=1.6, zorder=4)
        if j == 2:
            for p, e in zip(x, v):
                ax.text(p, e["hi"] + 1.5, f"{e['estimate']:.0f}", ha="center", fontsize=7, color=TEXT)
    ax.axvline(3.68, color=MUTED, linewidth=0.7, linestyle=(0, (3, 3)))
    ax.text(1.5, 83, "attention weights edited", ha="center", fontsize=7, color=MUTED)
    ax.text(4.85, 83, "question or picture edited (API)", ha="center", fontsize=7, color=MUTED)
    ax.set_xticks([i + (0.35 if i > 3 else 0) for i in range(len(groups))], [g[0] for g in groups])
    ax.set_ylabel("Misses recovered (%)", color=TEXT)
    ax.set_ylim(0, 90)
    ax.set_yticks(range(0, 81, 20))
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), fontsize=7.2, handlelength=1.0, columnspacing=1.4)
    fig.tight_layout(pad=0.2)
    fig.savefig(ROOT / "paper/figures/five_models.pdf", **SAVE)


def examples():
    """Drawn by a fixed rule: seed 17 among COCO misses in images without a person; four that the outline recovers (and not elsewhere), two that it does not."""
    cat, boxes = J.coco()
    pairs, _ = U.plan(U.rows_of(U.SETS["COCO"]), U.scores(U.OUT / "COCO_first.jsonl"), cat, boxes)
    got = {json.dumps(r["id"]): r for r in C.lines(U.OUT / "COCO_arms.jsonl")}
    yes = lambda a, p: U.score(got[json.dumps([a, "miss", p["miss"]["id"]])]["answer"]) > 0
    pairs = [p for p in pairs if (p["miss"]["image_id"], cat["person"]) not in boxes and not yes("again", p) and not yes("line_else", p)]
    random.Random(17).shuffle(pairs)
    chosen = [p for p in pairs if yes("line_own", p)][:4] + [p for p in pairs if not yes("line_own", p)][:2]
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.35))
    for ax, p in zip(axes.flat, chosen):
        with Image.open(C.DATA / p["miss"]["image"]) as f:
            im = f.convert("RGB")
        w, h = im.size
        side = min(w, h * 4 / 3)  # crop to 4:3 around the object, so that all panels are alike
        cw, ch = side, side * 3 / 4
        x0, y0, x1, y1 = p["own"]
        l, t = min(max((x0 + x1 - cw) / 2, 0), w - cw), min(max((y0 + y1 - ch) / 2, 0), h - ch)
        im = im.crop((round(l), round(t), round(l + cw), round(t + ch)))
        ax.imshow(im.resize((480, 360), Image.Resampling.LANCZOS), extent=(l, l + cw, t + ch, t))
        ax.add_patch(Rectangle((x0 - 3, y0 - 3), x1 - x0 + 6, y1 - y0 + 6, fill=False, edgecolor="#ff0000", linewidth=1.3))
        ax.set_xlim(l, l + cw)
        ax.set_ylim(t + ch, t)
        ax.axis("off")
        ax.set_title(f"Is there a {p['miss']['object']}?", fontsize=8, color=TEXT, pad=3, fontweight="bold")
        ax.text(0.5, -0.03, f"asked twice: No, No    with outline: {'Yes' if yes('line_own', p) else 'No'}", transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=TEXT)
    fig.tight_layout(pad=0.3, h_pad=1.0, w_pad=0.8)
    fig.savefig(ROOT / "paper/figures/luna_examples.pdf", dpi=200, **SAVE)
    print([(p["miss"]["id"], p["miss"]["object"]) for p in chosen])


if __name__ == "__main__":
    chart()
    examples()
