"""Table of the object-removal and context controls (O1, O2, X1, X2) from outputs/omission/controls_test.json.  .venv/Scripts/python.exe scripts/om_tables_controls.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"llava": "LLaVA-1.5-7B", "qwen": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl": "InternVL3-8B"}
sign = lambda v: f"{v:+.1f}".replace("-", "$-$")
cell = lambda c: f"{sign(c['estimate'])} \\scriptsize[{sign(c['lo'])}, {sign(c['hi'])}]"
d = json.loads((ROOT / "outputs/omission/controls_test.json").read_text(encoding="utf-8"))
STEPS = ("read_only:own", "read_only:rnd25", "read_only:rnd50", "read_only:rnd75", "sham")

rows = [r"\begin{tabular}{lccccccccccc}", r"\toprule",
        r" & \multicolumn{4}{c}{Object erased (\% recovered)} & \multicolumn{7}{c}{Context added back (\% recovered)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-12}",
        r"Model & boost: control & boost: erased & O1 & O2 & 0 & 25 & 50 & 75 & 100\% & X1 & X2 \\", r"\midrule"]
for m, name in NAMES.items():
    e = d[m]
    rows.append(" & ".join([name, *(f"{e['pictures'][v + '|boost:own']['estimate']:.1f}" for v in ("moved", "removed")), cell(e["O1"]), cell(e["O2"]),
                            *(f"{e['context'][c]['estimate']:.1f}" for c in STEPS), cell(e["X1"]), cell(e["X2"])]) + r" \\")
(ROOT / "paper/tables/controls.tex").write_text("\n".join([*rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")
print("TABLES_CONTROLS_COMPLETE")
