"""Table of the pasted-object test (rules S0-S4) from outputs/omission/synth_test.json.  .venv/Scripts/python.exe scripts/om_tables_synth.py"""
import json
from pathlib import Path

import om_luna_rows as luna

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"qwen": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl": "InternVL3-8B"}
sign = lambda v: f"{v:+.1f}".replace("-", "$-$")
cell = lambda c: f"{sign(c['estimate'])} \\scriptsize[{sign(c['lo'])}, {sign(c['hi'])}]"
d = json.loads((ROOT / "outputs/omission/synth_test.json").read_text(encoding="utf-8"))


def by_size(e, s):
    return sum(e["S1"]["pairs"][f"z1_s{s}_d{k}-z2_s{s}_d{k}"]["estimate"] for k in (28, 56)) / 2


rows = [r"\begin{tabular}{lccccccc}", r"\toprule",
        r" & S1: $4\times$ tokens & S2: $4\times$ relative area & S3: $4\times$ detail & \multicolumn{3}{c}{S1 by object size (px)} & S1 at margin 0 \\",
        r"\cmidrule(lr){5-7}", r"Model & & & & 56 & 112 & 224 & \\", r"\midrule"]
for m, name in NAMES.items():
    e = d[m]
    rows.append(" & ".join([name, *(cell(e[k]) for k in ("S1", "S2", "S3")), *(sign(by_size(e, s)) for s in (56, 112, 224)), cell(e["S1"]["at_zero"])]) + r" \\")
rows += luna.end([luna.row(*luna.dashes(6), cell(luna.R["synth"]["S1"]))])
(ROOT / "paper/tables/synth.tex").write_text("\n".join([*rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")
span = lambda k: (min(e[k]["estimate"] for e in d.values()), max(e[k]["estimate"] for e in d.values()))
print("TABLES_SYNTH_COMPLETE", {k: [round(v, 1) for v in span(k)] for k in ("S1", "S2", "S3")}, {m: {k: e[k]["p_holm"] for k in ("S1", "S2", "S3")} for m, e in d.items()})
