"""Table and verdict of the VPFC comparison (rules V0-V4); written before any test score.  .venv/Scripts/python.exe scripts/om_tables_vpfc.py [vpfc.json out_dir]"""
import json
import sys
from pathlib import Path

import om_luna_rows as luna

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"llava": "LLaVA-1.5-7B", "qwen": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl": "InternVL3-8B"}
source, out = (Path(p) for p in sys.argv[1:3]) if len(sys.argv) > 2 else (ROOT / "outputs/omission/vpfc.json", ROOT / "paper/tables")
sign = lambda v: f"{v:+.1f}".replace("-", "$-$")
cell = lambda c: f"{sign(c['estimate'])} \\scriptsize[{sign(c['lo'])}, {sign(c['hi'])}]"
d = json.loads(source.read_text(encoding="utf-8"))
if set(d) != set(NAMES):
    sys.exit(f"incomplete: {sorted(d)}")

rows = [r"\begin{tabular}{lcccccccccc}", r"\toprule",
        r" & \multicolumn{4}{c}{Recall at matched FPR (\%)} & \multicolumn{2}{c}{Difference (points)} & \multicolumn{2}{c}{Published VPFC, to ``yes'' (\%)} & Region on object \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Model & unedited & self & VPFC tuned & VPFC published & V1: self $-$ tuned & V2: tuned $-$ unedited & misses & correct ``no'' & VPFC / chance (\%) \\", r"\midrule"]
for m, name in NAMES.items():
    e = d[m]
    rows.append(" & ".join([name, *(f"{e['recall'][k]:.1f}" for k in ("unedited", "self", "tuned", "published")), cell(e["V1"]), cell(e["V2"]),
                            f"{e['V3']['misses_to_yes']:.1f}", f"{e['V3']['correct_no_to_yes']:.1f}", f"{e['V4']['region']:.0f} / {e['V4']['chance']:.0f}"]) + r" \\")
rows[0] = r"\begin{tabular}{lccccccccc}"
rows += luna.end([luna.row(f"{luna.recall('fresh4'):.1f}", *luna.dashes(8))])
(out / "vpfc.tex").write_text("\n".join([*rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")

calls = [e["holds"]["V1"] for e in d.values()]
print("V0", {m: e["holds"]["V0"] for m, e in d.items()}, "| V2", {m: e["holds"]["V2"] for m, e in d.items()}, "| Holm", {m: e["p_holm"] for m, e in d.items()})
print("V1", dict(zip(d, calls)), "->", "our boost recovers more than our reimplementation of VPFC at equal false-positive rate" if calls.count("better") >= 3
      else "VPFC is better" if calls.count("worse") >= 3 else "no clear difference in general; report per model")
