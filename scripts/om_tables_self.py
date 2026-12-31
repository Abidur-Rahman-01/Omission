"""Table of the self-located boost (rules L0-L5) from outputs/omission/self.json.  .venv/Scripts/python.exe scripts/om_tables_self.py"""
import json
from pathlib import Path

import om_luna_rows as luna

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"llava": "LLaVA-1.5-7B", "qwen": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl": "InternVL3-8B"}
sign = lambda v: f"{v:+.1f}".replace("-", "$-$")
cell = lambda c: f"{sign(c['estimate'])} \\scriptsize[{sign(c['lo'])}, {sign(c['hi'])}]"

d = json.loads((ROOT / "outputs/omission/self.json").read_text(encoding="utf-8"))
rows = [r"\begin{tabular}{lcccccccc}", r"\toprule",
        r" & \multicolumn{2}{c}{Recall (\%)} & \multicolumn{5}{c}{Self-located boost minus} & Tokens on object, misses \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-8}",
        r"Model & unedited & self & unedited & uniform & swapped & random & unedited (AMBER) & chosen / chance (\%) \\", r"\midrule"]
for m, name in NAMES.items():
    e = d[m]
    on = e["misses_on_object"]
    rows.append(" & ".join([name, f"{e['recall']['unedited']:.1f}", f"{e['recall']['self']:.1f}",
                            *(cell(e[k]) for k in ("self_minus_unedited", "self_minus_uniform", "self_minus_swap", "self_minus_rand", "L4")),
                            f"{on['chosen']:.0f} / {on['chance']:.0f}"]) + r" \\")
rows += luna.end([luna.row(f"{luna.recall('fresh4'):.1f}", *luna.dashes(7))])
(ROOT / "paper/tables/self_boost.tex").write_text("\n".join([*rows, r"\bottomrule", r"\end{tabular}", ""]), encoding="utf-8")
print("TABLES_SELF_COMPLETE", {m: e["holds"] for m, e in d.items()})
