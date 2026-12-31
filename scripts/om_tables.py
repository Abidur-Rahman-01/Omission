"""LaTeX tables for the paper, generated from saved results only (no number is typed by hand).

    .venv/Scripts/python.exe -u scripts/om_tables.py

Reads outputs/omission/geometry/*.json, <model>/analysis.json, captions.json, int8_control.json,
universality.json, cor2_*.json; writes paper/tables/*.tex (booktabs). A table whose inputs are missing is skipped.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import om_luna_rows as luna

OUT = ROOT / "outputs/omission"
TABLES = ROOT / "paper/tables"
MODELS = ["llava", "qwen", "qwen7b", "internvl"]
NAMES = {"llava": "LLaVA-1.5-7B", "qwen": "Qwen2.5-VL-3B", "qwen7b": "Qwen2.5-VL-7B", "internvl": "InternVL3-8B"}
CFG = {"base": r"\texttt{base}", "pad": r"\texttt{pad}", "tiles": r"\texttt{tiles}", "half": r"$\times0.5$",
       "high": r"$\times2$", "low": r"\texttt{1 tile}"}
DESCRIPTION = {
    ("llava", "base"): "HF default: short side 336, centre crop",
    ("llava", "pad"): "pad to square (CLIP mean), as original LLaVA-1.5",
    ("llava", "tiles"): r"\texttt{pad} view + $2{\times}2$ tiles (5 passes)",
    ("qwen", "half"): r"native resolution $\times0.5$", ("qwen", "base"): "native resolution (HF default)",
    ("qwen", "high"): r"native resolution $\times2$ (cap 4096 tokens)",
    ("internvl", "low"): r"one $448{\times}448$ view", ("internvl", "base"): "HF default: up to 12 tiles + thumbnail",
}
DESCRIPTION |= {("luna", "half"): r"native resolution $\times0.5$", ("luna", "base"): r"native resolution, $32{\times}32$-pixel patches",
                ("luna", "high"): r"native resolution $\times2$"}
for c in ("half", "base", "high"):
    DESCRIPTION[("qwen7b", c)] = DESCRIPTION[("qwen", c)]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ci(s, d=1) -> str:
    return f"{s['estimate']:+.{d}f} \\scriptsize[{s['lo']:+.{d}f}, {s['hi']:+.{d}f}]"


def bold_if(text: str, cond: bool) -> str:
    return f"\\textbf{{{text}}}" if cond else text


def write(name: str, lines: list[str]):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {TABLES / name}.tex", flush=True)


def table_configs():
    from fcct.om_views import CONFIGS
    rows = []
    for m in MODELS:
        for c in CONFIGS[m]:
            g = load(OUT / "geometry" / f"{m}_{c}.json")
            if g is None:
                continue
            per_image = np.array(list(g["image_tokens"].values()), float)
            objs = list(g["objects"].values())
            tokens = np.array([o["tokens"] for o in objs], float)
            visible = np.array([o["visible"] for o in objs], float)
            rows.append(f"{NAMES[m]} & {CFG[c]} & {DESCRIPTION[(m, c)]} & {np.median(per_image):.0f} & "
                        f"{np.median(tokens):.0f} & {100 * (visible < 0.1).mean():.1f} \\\\")
        rows.append(r"\midrule")
    if not rows:
        return
    cover = luna.R
    for c in luna.CONFIGS:
        rows.append(f"{luna.NAME} & {CFG[c]} & {DESCRIPTION[('luna', c)]} & {cover['patches_per_image'][c]:.0f} & {cover['R2'][c]['median_tokens']:.0f} & -- \\\\")
    rows.append(r"\midrule")
    write("configs", [r"\begin{tabular}{llp{5.2cm}rrr}", r"\toprule",
                      r"Model & Config & Image $\to$ tokens & Tokens / image & Tokens / object & Out of view (\%) \\",
                      r"\midrule", *rows[:-1], r"\bottomrule", r"\end{tabular}"])


def table_r1(A):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Stage & AUROC & $\Delta$ vs.\ output & $\Delta$ adv. & $\Delta$ Q1 recall \\", r"\midrule"]
    for m, a in A.items():
        r1 = a["R1"]
        lines.append(f"{NAMES[m]} & O (output) & {r1['output']['all']:.2f} & -- & -- & -- \\\\")
        for s in r1["stage_order"] + [k for k in r1["stages"] if k not in r1["stage_order"]]:
            e = r1["stages"][s]
            stage, _, sup = s.partition("_")
            label = {"E": "E encoder", "P": "P projector", "Q": "Q last token"}.get(stage, f"I$_{{{stage[1:]}}}$ LLM image tok.")
            if sup == "full":
                label += " (80-label)"
            hit = e.get("retains_evidence_output_loses", False)
            lines.append(f" & {label} & {e['all']['auroc']:.2f} & {bold_if(ci(e['all']['delta_vs_output'], 2), hit)} & "
                         f"{ci(e['adversarial']['delta_vs_output'], 2)} & {ci(e['q1_recall_delta'])} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r1_stages", lines + [r"\end{tabular}"])


def table_r2(A, uni):
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & Config & $n$ & Miss (\%) & Slope $b$ [95\% CI] & $\Delta$LL tokens$-$area & Predicted / observed miss (\%) \\",
             r"\midrule"]
    for m, a in A.items():
        r2 = a["R2"]
        for c, e in r2["per_config"].items():
            t, ar = e["tokens_law"], e["area_law"]
            oos = r2["out_of_sample"].get(c)
            pred = (f"{oos['predicted_miss_rate']:.1f} / {oos['observed']['estimate']:.1f} "
                    f"\\scriptsize[{oos['observed']['lo']:.1f}, {oos['observed']['hi']:.1f}]") if oos else "--"
            lines.append(f"{NAMES[m] if c == list(r2['per_config'])[0] else ''} & {CFG[c]} & {t['n']} & {t['miss_rate']:.1f} & "
                         f"{t['slope']:+.2f} \\scriptsize[{t['slope_lo']:+.2f}, {t['slope_hi']:+.2f}] & "
                         f"{t['loglik'] - ar['loglik']:+.1f} & {pred} \\\\")
        lines.append(r"\midrule")
    for c in luna.CONFIGS:
        e, oos = luna.R["R2"][c], luna.R["out_of_sample"].get(c)
        t, ar = e["tokens_law"], e["area_law"]
        pred = (f"{oos['predicted_miss_rate']:.1f} / {oos['observed']['estimate']:.1f} "
                f"\\scriptsize[{oos['observed']['lo']:.1f}, {oos['observed']['hi']:.1f}]") if oos else "--"
        lines.append(f"{luna.NAME if c == 'half' else ''} & {CFG[c]} & {t['n']} & {t['miss_rate']:.1f} & {t['slope']:+.2f} "
                     f"\\scriptsize[{t['slope_lo']:+.2f}, {t['slope_hi']:+.2f}] & {t['loglik'] - ar['loglik']:+.1f} & {pred} \\\\")
    lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r2_law", lines + [r"\end{tabular}"])
    if uni:
        write("r2_universality", [
            f"% generated by scripts/om_tables.py from outputs/omission/universality.json",
            f"\\newcommand{{\\uniSlope}}{{{uni['shared']['slope']:+.2f}}}",
            f"\\newcommand{{\\uniCommonSlope}}{{{uni['common_slope']:+.2f}}}",
            f"\\newcommand{{\\uniChi}}{{{uni['lrt_vs_shared']['chi2']:.1f}}}",
            f"\\newcommand{{\\uniDf}}{{{uni['lrt_vs_shared']['df']}}}",
            f"\\newcommand{{\\uniP}}{{{uni['lrt_vs_shared']['p']:.2g}}}",
            f"\\newcommand{{\\uniSlopeChi}}{{{uni['lrt_slope_only']['chi2']:.1f}}}",
            f"\\newcommand{{\\uniSlopeP}}{{{uni['lrt_slope_only']['p']:.2g}}}",
            f"\\newcommand{{\\uniAreaChi}}{{{uni['area_lrt_vs_shared']['chi2']:.1f}}}",
            f"\\newcommand{{\\uniSlopeDf}}{{{uni['lrt_slope_only']['df']}}}",
            f"\\newcommand{{\\uniNModels}}{{{len(uni['models'])}}}",
        ])


def table_r3(A):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Config & $\Delta$ recall Q1+Q2 & $\Delta$ FPR & $\Delta$AUROC RePOPE & $\Delta$AUROC DASH-B \\", r"\midrule"]
    for m, a in A.items():
        for k, (c, e) in enumerate(a["R3"].items()):
            lines.append(f"{NAMES[m] if k == 0 else ''} & {CFG[c]} & {bold_if(ci(e['recall_q1q2']['delta']), e['repairs_omissions'])} & "
                         f"{ci(e['fpr']['delta'])} & {ci(e['auroc_repope_all']['delta'], 2)} & {ci(e['auroc_dashb']['delta'], 2)} \\\\")
        lines.append(r"\midrule")
    for c, e in luna.R["R3"].items():
        lines.append(f"{luna.NAME if c == 'half' else ''} & {CFG[c]} & {bold_if(ci(e['recall_q1q2']), e['repairs_omissions'])} & {ci(e['fpr'])} & -- & -- \\\\")
    lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r3_resolution", lines + [r"\end{tabular}"])


def table_r4(A):
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Model & True misses & Out of view & Visible, E at or below threshold & Visible, E above threshold \\", r"\midrule"]
    for m, a in A.items():
        cl = a["R4"].get("classes")
        if not cl:
            continue
        cell = lambda k: f"{cl[k]['share']['estimate']:.0f}\\% \\scriptsize[{cl[k]['share']['lo']:.0f}, {cl[k]['share']['hi']:.0f}]"
        lines.append(f"{NAMES[m]} & {a['R4']['n_true_misses']} & {cell('out_of_view')} & {cell('not_encoded')} & {cell('lost_downstream')} \\\\")
    lines += luna.end([luna.row(str(round(luna.R["R2"]["base"]["tokens_law"]["miss_rate"] * luna.R["R2"]["base"]["n"] / 100)), *luna.dashes(3))])
    write("r4_taxonomy", lines + [r"\bottomrule", r"\end{tabular}"])


def table_r5(A):
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Model & Bench & Escalated & Cost & AUROC cheap & EBR & Always rich (cost) & EBR $-$ random \\", r"\midrule"]
    for m, a in A.items():
        r5 = a["R5"]
        for bench in ("repope", "dashb"):
            e = r5[bench]
            lines.append(f"{NAMES[m] if bench == 'repope' else ''} & {'RePOPE' if bench == 'repope' else 'DASH-B'} & "
                         f"{e['escalation_rate']:.1f}\\% & {e['relative_cost']:.2f}$\\times$ & {e['auroc_cheap']:.2f} & "
                         f"{e['auroc_ebr']:.2f} & {e['auroc_always_rich']:.2f} ({e['rich_relative_cost']:.1f}$\\times$) & "
                         f"{ci(e['delta_vs_random_escalation'], 2)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    write("r5_ebr", lines + [r"\end{tabular}"])
    # Post-hoc diagnostic: where the items the rich configuration flips sit relative to the escalation band.
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Model & Bench & In band (all) & Repaired misses & \ldots\ in band & New false yes & \ldots\ in band \\", r"\midrule"]
    for m, a in A.items():
        for bench in ("repope", "dashb"):
            f = a["R5"][bench].get("flip_diagnostic")
            if not f:
                continue
            share = lambda k: "--" if f[k]["share_in_band"] is None else f"{f[k]['share_in_band']:.0f}\\%"
            lines.append(f"{NAMES[m] if bench == 'repope' else ''} & {'RePOPE' if bench == 'repope' else 'DASH-B'} & "
                         f"{f['share_of_all_items_in_band']:.0f}\\% & {f['repaired_misses']['n']} & {share('repaired_misses')} & "
                         f"{f['new_false_positives']['n']} & {share('new_false_positives')} \\\\")
    write("r5_flips", lines + [r"\bottomrule", r"\end{tabular}"])


def table_captions(C):
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Config & CHAIR$_s$ & CHAIR$_i$ & Object recall & Omission-law slope \\", r"\midrule"]
    for m in MODELS:
        if m not in C:
            continue
        d = C[m]["delta"]
        for c in d["configs"]:
            e, law = C[m][c], C[m][c]["omission_law"]
            lines.append(f"{NAMES[m] if c == d['configs'][0] else ''} & {CFG[c]} & {e['CHAIR_s']:.1f} & {e['CHAIR_i']:.2f} & "
                         f"{e['object_recall']:.1f} & {law['slope']:+.2f} \\scriptsize[{law['slope_lo']:+.2f}, {law['slope_hi']:+.2f}] \\\\")
        lines.append(f" & $\\Delta$ & & {ci(d['CHAIR_i'], 2)} & {ci(d['object_recall'])} & \\\\")
        lines.append(r"\midrule")
    K = luna.R["captions"]
    for c in ("base", "high"):
        e, law = K[c], K[c]["omission_law"]
        lines.append(f"{luna.NAME if c == 'base' else ''} & {CFG[c]} & {e['CHAIR_s']:.1f} & {e['CHAIR_i']:.2f} & {e['object_recall']:.1f} & "
                     f"{law['slope']:+.2f} \\scriptsize[{law['slope_lo']:+.2f}, {law['slope_hi']:+.2f}] \\\\")
    lines += [f" & $\\Delta$ & & {ci(K['delta']['CHAIR_i'], 2)} & {ci(K['delta']['object_recall'])} & \\\\", r"\midrule"]
    lines[-1] = r"\bottomrule"
    write("captions", lines + [r"\end{tabular}"])


def table_int8(I):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Bench & AUROC bf16 & AUROC int8 & $\Delta$ [95\% CI] & Decision agreement & Mean $|\Delta$margin$|$ \\", r"\midrule"]
    for bench, e in I.items():
        lines.append(f"{'RePOPE' if bench == 'repope' else 'DASH-B'} & {e['auroc_bf16']:.2f} & {e['auroc_int8']:.2f} & "
                     f"{ci(e['delta_int8_minus_bf16'], 2)} & {e['decision_agreement']:.1f}\\% & {e['mean_abs_margin_diff']:.3f} \\\\")
    write("int8_control", lines + [r"\bottomrule", r"\end{tabular}"])


STATUS = {"pass": "pass", "pass_within_noise": r"pass$^\dagger$"}  # dagger: see app:amendments (int8 within noise)


def table_checks():
    """Implementation checks from every run.json: cached vs full forwards, and the read-back cross-check."""
    from fcct.om_views import CONFIGS
    verify, cross = [], []
    for m in MODELS:
        for c in CONFIGS[m]:
            run = load(OUT / m / c / "run.json")
            if run is None:
                continue
            splits = run["splits"]
            n = sum(s.get("verified_full_forwards", 0) for s in splits.values())
            worst = max(s.get("cached_vs_full_max_abs_diff", 0.0) for s in splits.values())
            verify.append(f"{NAMES[m]} & {CFG[c]} & {run['n_pass']} & {n} & {worst:.3f} \\\\")
            for split, s in splits.items():
                x = s.get("readback_cross_check")
                if not x or "skipped" in x:
                    continue
                cross.append(f"{NAMES[m]} & {split} & {x['rows']} & {100 * x['share_within_tolerance']:.2f} ({x['tolerance']:g}) & "
                             f"{100 * x['decision_agreement']:.2f} & {x['mean_abs_diff']:.3f} & "
                             f"{x['auroc_reference']:.2f} / {x['auroc_cached']:.2f} & {STATUS[x.get('status', 'pass')]}"
                             f"{' (uncached)' if s.get('path') == 'uncached' else ''} \\\\")
    if verify:
        write("checks_cached", [r"\begin{tabular}{llrrr}", r"\toprule",
                                r"Model & Config & Passes & Full forwards checked & Max $|\Delta$margin$|$ \\", r"\midrule",
                                *verify, r"\bottomrule", r"\end{tabular}"])
    if cross:
        write("checks_readback", [r"\begin{tabular}{llrrrrrl}", r"\toprule",
                                  r"Model & Split & Items & Within tol.\ (\%) (tol.) & Decision agr.\ (\%) & Mean $|\Delta|$ & AUROC uncached / cached & Status \\",
                                  r"\midrule", *cross, r"\bottomrule", r"\end{tabular}"])


def table_sensitivity(A):
    """R1 under the extended L2 grid (analysis_l2ext.json) against the pre-registered grid."""
    lines = [r"\begin{tabular}{lllrl}", r"\toprule",
             r"Model & Selection changed & New $\lambda$ & Max $|\Delta$AUROC$|$ change & R1 verdict (primary / extended) \\",
             r"\midrule"]
    any_row = False
    for m, a in A.items():
        s = load(OUT / m / "analysis_l2ext.json")
        if s is None:
            continue
        primary, ext = a["R1"], s["R1"]
        missing = set(primary["probe_selection"]) - set(ext["probe_selection"])
        if missing:  # an older, partial sensitivity run: never report it as complete
            print(f"sensitivity: {m} skipped, analysis_l2ext.json lacks {sorted(missing)}", flush=True)
            continue
        any_row = True
        changed = [k for k in primary["probe_selection"] if ext["probe_selection"].get(k) != primary["probe_selection"][k]]
        new_l2 = ", ".join(f"{k.replace('_', ' ')}: {ext['probe_selection'][k]['l2']:g}" for k in changed) or "--"
        diff = max((abs(ext["stages"][k]["all"]["auroc"] - primary["stages"][k]["all"]["auroc"])
                    for k in primary["stages"] if k in ext["stages"]), default=0.0)
        verdict = lambda v: r"\textsc{no loss}" if v.startswith("NO") else v.replace("DOWNSTREAM LOSS after", "loss after").replace("_", " ")
        lines.append(f"{NAMES[m]} & {len(changed)} & {new_l2} & {diff:.2f} & {verdict(primary['verdict'])} / {verdict(ext['verdict'])} \\\\")
    if any_row:
        write("sensitivity", lines + [r"\bottomrule", r"\end{tabular}"])


LC = (("analysis_lc0.25.json", 375), ("analysis_lc0.5.json", 750), ("analysis.json", 1500), ("analysis_x.json", 6000))


def table_review(A):
    """Review follow-ups (post hoc, descriptive): probe data scaling, object-prior control, R4 with the
    80-label encoder probe, and the pre-registered fresh-data read-out test."""
    rows = []
    for m in A:
        runs = {n: load(OUT / m / f) for f, n in LC}
        if runs[375] is None:
            continue
        for stage, label in (("E_matched", "matched"), ("E_full", "80-label"), ("P_full", "80-label (P)")):
            cells = []
            for _, n in LC:
                r = runs[n]
                st = r["R1"]["stages"].get(stage) if r else None
                cells.append(ci(st["all"]["delta_vs_output"], 2) if st else "--")
            rows.append(f"{NAMES[m]} & {label} & " + " & ".join(cells) + r" \\")
        mlp = load(OUT / m / "analysis_mlp.json")
        if mlp and "E_mlp" in mlp["R1"]["stages"]:
            rows.append(f"{NAMES[m]} & 80-label, MLP & -- & -- & -- & "
                        f"{ci(mlp['R1']['stages']['E_mlp']['all']['delta_vs_output'], 2)} \\\\")
    if rows:
        write("learning_curve", [r"\begin{tabular}{llllll}", r"\toprule",
                                 r"Model & Supervision & 375 images & 750 & 1{,}500 (primary) & 6{,}000 \\",
                                 r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])
    P = load(OUT / "prior_check.json")
    if P:
        lines = [r"\begin{tabular}{lllll}", r"\toprule",
                 r" & \multicolumn{2}{c}{All questions} & \multicolumn{2}{c}{Smallest fifth vs.\ all negatives} \\",
                 r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                 r"Model, score & Pooled & Within category & Pooled & Within category \\", r"\midrule"]
        for m in MODELS:
            if m not in P:
                continue
            for s, label in (("Q", "Q"), ("E_full", "E (80-label)"), ("E_full_x", r"E (80-label, 6{,}000 img.)"),
                             ("E_mlp", r"E (MLP, 6{,}000 img.)")):
                if s not in P[m]["all"]:
                    continue
                e = [P[m][sub][s][k] for sub in ("all", "q1") for k in ("pooled_delta", "within_delta")]
                lines.append(f"{NAMES[m]}, {label} & " + " & ".join(ci(x, 2) for x in e) + r" \\")
        write("prior_check", lines + [r"\bottomrule", r"\end{tabular}"])
    lines = [r"\begin{tabular}{lll}", r"\toprule",
             r"Model & Visible, E at or below threshold (matched / 80-label) & Visible, E above threshold (matched / 80-label) \\", r"\midrule"]
    any_row = False
    for m, a in A.items():
        f = load(OUT / m / "analysis_r4full.json")
        if f is None or not a["R4"].get("classes"):
            continue
        any_row = True
        pct = lambda r, k: f"{r['R4']['classes'][k]['share']['estimate']:.0f}\\%"
        lines.append(f"{NAMES[m]} & {pct(a, 'not_encoded')} / {pct(f, 'not_encoded')} & "
                     f"{pct(a, 'lost_downstream')} / {pct(f, 'lost_downstream')} \\\\")
    if any_row:
        write("r4_full", lines + [r"\bottomrule", r"\end{tabular}"])
    F = load(OUT / "fresh_readout.json")
    if F:
        yes = lambda b: r"\checkmark" if b else "--"
        lines = [r"\begin{tabular}{lllllll}", r"\toprule",
                 r"Model & F1: small, within cat. & small, pooled & F2: small recall & FPR & F3: all, within cat. & Holds \\",
                 r"\midrule"]
        for m in MODELS:
            if m not in F:
                continue
            e = F[m]
            held = ", ".join(r for r in ("F1", "F2", "F3") if e[r]) or "none"
            lines.append(f"{NAMES[m]} & {ci(e['small']['within_category']['delta'], 2)} & "
                         f"{ci(e['small']['pooled']['delta'], 2)} & {ci(e['recall_small']['delta'], 1)} & "
                         f"{e['fpr']['delta']['estimate']:+.1f} & {ci(e['all']['within_category']['delta'], 2)} & {held} \\\\")
        write("fresh_readout", lines + [r"\bottomrule", r"\end{tabular}"])
        ph = [m for m in MODELS if m in F and "post_hoc" in F[m]]
        if ph:
            lines = [r"\begin{tabular}{lllll}", r"\toprule",
                     r"Model & FPR random & FPR popular & FPR adversarial & Recall (all positives) \\", r"\midrule"]
            for m in ph:
                p = F[m]["post_hoc"]
                cell = lambda d: f"{d['O']:.1f} $\\to$ {d['Q']:.1f}"
                lines.append(f"{NAMES[m]} & " + " & ".join(cell(p["fpr_by_negative_type"][k]) for k in
                                                         ("random", "popular", "adversarial")) + f" & {cell(p['recall_all'])} \\\\")
            only = lambda v: f"{v:.1f} $\\to$ --"
            q = luna.R["fresh"]
            lines += luna.end([luna.row(*(only(q["fpr"][k]) for k in ("random", "popular", "adversarial")), only(q["recall_all"]))])
            write("fresh_posthoc", lines + [r"\bottomrule", r"\end{tabular}"])
        enc = [m for m in MODELS if m in F and "encoder" in F[m]]
        if enc:
            lines = [r"\begin{tabular}{llllll}", r"\toprule",
                     r"Model & F4: small, within cat. & small, pooled & F5: all, within cat. & all, pooled & Holds \\",
                     r"\midrule"]
            for m in enc:
                e = F[m]["encoder"]
                held = ", ".join(r for r in ("F4", "F5") if F[m][r]) or "none"
                lines.append(f"{NAMES[m]} & {ci(e['small']['within_delta'], 2)} & {ci(e['small']['pooled_delta'], 2)} & "
                             f"{ci(e['all']['within_delta'], 2)} & {ci(e['all']['pooled_delta'], 2)} & {held} \\\\")
            write("fresh_encoder", lines + [r"\bottomrule", r"\end{tabular}"])


def review_macros(A, put, put_ci):
    for m in A:
        small = A[m]["R1"].get("output_small_auroc")
        if small:
            put(m, "outSmallQone", f"{small['q1']:.1f}")
            st = A[m]["R1"]["stages"]
            put_ci(m, "QSmallAuroc", st["Q"]["small_auroc"]["q1"]["delta_vs_output"], 2)
        x = load(OUT / m / "analysis_x.json")
        if x:
            for s, name in (("E_full", "EFull"), ("E_matched", "Ematched"), ("P_full", "PFull")):
                if s in x["R1"]["stages"]:
                    put_ci(m, f"x{name}", x["R1"]["stages"][s]["all"]["delta_vs_output"], 2)
                    put_ci(m, f"x{name}Small", x["R1"]["stages"][s]["small_auroc"]["q1"]["delta_vs_output"], 2)
            put(m, "xVerdict", r"\textsc{no detectable loss}" if x["R1"]["verdict"].startswith("NO") else "loss")
        mlp = load(OUT / m / "analysis_mlp.json")
        if mlp and "E_mlp" in mlp["R1"]["stages"]:
            st = mlp["R1"]["stages"]["E_mlp"]
            put_ci(m, "xEmlp", st["all"]["delta_vs_output"], 2)
            put_ci(m, "xEmlpSmall", st["small_auroc"]["q1"]["delta_vs_output"], 2)
        for f, n in LC[:2]:
            r = load(OUT / m / f)
            if r:
                put_ci(m, f"lc{n}EFull", r["R1"]["stages"]["E_full"]["all"]["delta_vs_output"], 2)
                put_ci(m, f"lc{n}EMatched", r["R1"]["stages"]["E_matched"]["all"]["delta_vs_output"], 2)
        f = load(OUT / m / "analysis_r4full.json")
        if f and f["R4"].get("classes"):
            put(m, "rFourFullNotEnc", f"{f['R4']['classes']['not_encoded']['share']['estimate']:.0f}")
            put(m, "rFourFullLost", f"{f['R4']['classes']['lost_downstream']['share']['estimate']:.0f}")
    P = load(OUT / "prior_check.json")
    if P:
        for m in MODELS:
            if m in P:
                put_ci(m, "priorQSmallPooled", P[m]["q1"]["Q"]["pooled_delta"], 2)
                put_ci(m, "priorQSmallWithin", P[m]["q1"]["Q"]["within_delta"], 2)
    F = load(OUT / "fresh_readout.json")
    if F:
        put("all", "freshImages", f"{F['counts']['images']:,}".replace(",", "{,}"))
        put("all", "freshQuestions", f"{F['counts']['questions']:,}".replace(",", "{,}"))
        put("all", "freshSmall", F["counts"]["small_positives"])
        put("all", "nFOne", F["summary"]["F1_models"])
        put("all", "nMethod", len(F["summary"]["method_models"]))
        for m in MODELS:
            if m in F:
                e = F[m]
                put_ci(m, "fSmallWithin", e["small"]["within_category"]["delta"], 2)
                put_ci(m, "fSmallPooled", e["small"]["pooled"]["delta"], 2)
                put_ci(m, "fRecall", e["recall_small"]["delta"], 1)
                put(m, "fFpr", f"{e['fpr']['delta']['estimate']:+.1f}")
                put(m, "fRecallSmallO", f"{e['recall_small']['O']:.1f}")
                put(m, "fRecallSmallQ", f"{e['recall_small']['Q']:.1f}")
                if "post_hoc" in e:
                    adv = e["post_hoc"]["fpr_by_negative_type"]["adversarial"]
                    put(m, "fAdvFprO", f"{adv['O']:.1f}")
                    put(m, "fAdvFprQ", f"{adv['Q']:.1f}")
                put_ci(m, "fAllWithin", e["all"]["within_category"]["delta"], 2)
                if "encoder" in e:
                    put_ci(m, "fEncSmall", e["encoder"]["small"]["within_delta"], 2)
                    put_ci(m, "fEncAll", e["encoder"]["all"]["within_delta"], 2)
                    put_ci(m, "fEncAllPooled", e["encoder"]["all"]["pooled_delta"], 2)
        put("all", "nEncLoss", len(F["summary"].get("encoder_loss_models", [])))
        put("all", "nEncTested", len(F["summary"].get("encoder_tested", [])))


def load_cor():
    """COR-2 test results per domain: COCO (Qwen-3B on fresh3 under Amendment 2, the others on fresh2) and AMBER."""
    coco, fresh3, amber = (load(OUT / f) for f in ("cor2_coco.json", "cor2_coco_fresh3.json", "cor2_amber.json"))
    K = {"coco": {}, "amber": {}}
    for m in MODELS:
        src = fresh3 if m == "qwen" else coco
        if src and m in src.get("models", {}) and "tests" in src["models"][m]:
            K["coco"][m] = src["models"][m]
        if amber and m in amber.get("models", {}) and "tests" in amber["models"][m]:
            K["amber"][m] = amber["models"][m]
    return K


def table_cor(K):
    """COR tables. cor.tex (main text): one row per domain and model, recall and CHAIR_i of the original caption,
    COR at the CHAIR_i and half points, and Woodpecker. cor_detail_<domain>.tex (appendix): every operating point."""
    def cell(s, d=None):
        r = f"{s['recall']:.1f}" + (f"\\,{{\\scriptsize({d['recall']['estimate']:+.1f})}}" if d else "")
        return f"{r} & {s['CHAIR_i']:.2f}"
    lines = [r"\begin{tabular}{l rr rr rr rr}", r"\toprule",
             r" & \multicolumn{2}{c}{Original} & \multicolumn{2}{c}{COR, CHAIR$_i$ point} & \multicolumn{2}{c}{COR, half point}"
             r" & \multicolumn{2}{c}{Woodpecker} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Model & Rec. & CH$_i$ & Rec. & CH$_i$ & Rec. & CH$_i$ & Rec. & CH$_i$ \\", r"\midrule"]
    for dom, title in (("coco", "COCO"), ("amber", "AMBER")):
        if not K[dom]:
            continue
        lines.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{title}}}}} \\")
        for m, e in K[dom].items():
            mm = e["methods"][e["tests"]["main_method"]]
            w = e.get("woodpecker", {}).get("woodpecker")
            lines.append(f"{NAMES[m]} & {cell(e['caption'])} & {cell(mm['chair'], mm['chair']['delta'])} & "
                         f"{cell(mm['half'], mm['half']['delta'])} & "
                         + (cell(w, w["delta_vs_caption"]) if w else "-- & --") + r" \\")
        lines.append(r"\midrule")
    if lines[-1] != r"\midrule":
        return
    lines[-1] = r"\bottomrule"
    write("cor", lines + [r"\end{tabular}"])
    small = lambda e: f"{e['small_recall']:.1f}" if "small_recall" in e else "--"
    for dom in K:
        if not K[dom]:
            continue
        lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
                 r"Model & Captions & Recall & CHAIR$_i$ & H/caption & Small recall \\", r"\midrule"]
        for m, e in K[dom].items():
            main = e["tests"]["main_method"]
            rows = [("original", e["caption"], None)]
            for op, label in (("chair", r"COR, CHAIR$_i$ point"), ("half", r"COR, half point"), ("equal", r"COR, equal point")):
                rows.append((label, e["methods"][main][op], e["methods"][main][op]["delta"]))
            for v, label in (("woodpecker", "Woodpecker"), ("woodpecker_rule", "Woodpecker (rule)")):
                if v in e.get("woodpecker", {}):
                    rows.append((label, e["woodpecker"][v], e["woodpecker"][v]["delta_vs_caption"]))
            for meth, name in (("det", "detector"), ("cor2det_b0.5", "COR + detector")):
                if meth in e["methods"]:
                    for op, label in (("chair", "CHAIR$_i$ point"), ("half", "half point")):
                        rows.append((f"{name}, {label}", e["methods"][meth][op], e["methods"][meth][op]["delta"]))
            for k, (label, s, d) in enumerate(rows):
                rec = f"{s['recall']:.1f}" + (f" \\scriptsize({d['recall']['estimate']:+.1f})" if d else "")
                lines.append(f"{NAMES[m] if k == 0 else ''} & {label} & {rec} & {s['CHAIR_i']:.2f} & "
                             f"{s['H_per_caption']:.2f} & {small(s)} \\\\")
            lines.append(r"\midrule")
        lines[-1] = r"\bottomrule"
        write(f"cor_detail_{dom}", lines + [r"\end{tabular}"])


def cor_macros(K, put, put_ci):
    counts = {}
    for dom, models in K.items():
        for m, e in models.items():
            main, t = e["tests"]["main_method"], e["tests"]
            d = dom if dom == "amber" else ""
            put(m, f"cor{d}CapRecall", f"{e['caption']['recall']:.1f}")
            put(m, f"cor{d}CapChair", f"{e['caption']['CHAIR_i']:.2f}")
            for op in ("equal", "half", "chair"):
                s = e["methods"][main][op]
                put(m, f"cor{d}Recall@{op}", f"{s['recall']:.1f}")
                put(m, f"cor{d}Chair@{op}", f"{s['CHAIR_i']:.2f}")
                put(m, f"cor{d}H@{op}", f"{s['H_per_caption']:.2f}")
                put(m, f"cor{d}Loss@{op}", f"{s['realised_loss_test']:+.2f}")
                if "validity" in s:
                    put(m, f"cor{d}Valid@{op}", f"{s['validity']['mean_realised_loss']:+.3f}")
                for key in ("recall", "CHAIR_i", "small_recall", "H_per_caption"):
                    if key in s["delta"]:
                        put_ci(m, f"cor{d}D{key.replace('_', '')}@{op}", s["delta"][key], 2 if key in ("CHAIR_i", "H_per_caption") else 1)
            put_ci(m, f"cor{d}VsVone@half", t["V1_half_recall_vs_v1"], 1)
            put_ci(m, f"cor{d}VsVone@equal", t["V1_equal_recall_vs_v1"], 1)
            if "V4_lookagain_small_equal" in t:
                put_ci(m, f"cor{d}LookSmall", t["V4_lookagain_small_equal"], 1)
                put_ci(m, f"cor{d}Look", t["V4_lookagain_equal"], 1)
            for v, w in e.get("woodpecker", {}).items():
                tag = "Wp" if v == "woodpecker" else "WpRule"
                put(m, f"cor{d}{tag}Recall", f"{w['recall']:.1f}")
                put(m, f"cor{d}{tag}Chair", f"{w['CHAIR_i']:.2f}")
                put_ci(m, f"cor{d}{tag}DRecall", w["delta_vs_caption"]["recall"], 1)
                for op in ("half", "chair"):
                    put_ci(m, f"cor{d}Minus{tag}@{op}", w["cor2_minus"][op]["recall"], 1)
                    put_ci(m, f"cor{d}Minus{tag}Chair@{op}", w["cor2_minus"][op]["CHAIR_i"], 2)
            if "rewrite" in e:
                r = e["rewrite"]
                put(m, f"cor{d}RwShareLe", f"{100 * r['share_H_verified_le_certified']:.0f}")
                if "share_hits_verified_ge_certified" in r:
                    put(m, f"cor{d}RwRecallFell", f"{100 * (1 - r['share_hits_verified_ge_certified']):.1f}")
                put(m, f"cor{d}RwUnchanged", f"{100 * r['share_unchanged_by_verifier']:.0f}")
                put(m, f"cor{d}RwTemplates", f"{r['templates_per_caption']:.2f}")
            for meth, tag in (("det", "Det"), ("cor2det_b0.5", "CorDet")):
                if meth in e["methods"]:
                    for op in ("chair", "half"):
                        s_ = e["methods"][meth][op]
                        put(m, f"cor{d}{tag}Recall@{op}", f"{s_['recall']:.1f}")
                        put(m, f"cor{d}{tag}Chair@{op}", f"{s_['CHAIR_i']:.2f}")
                        put_ci(m, f"cor{d}{tag}Drecall@{op}", s_["delta"]["recall"], 1)
                        if "validity" in s_:
                            put(m, f"cor{d}{tag}Valid@{op}", f"{s_['validity']['mean_realised_loss']:+.3f}")
            for key, tag in (("D1_recall_cor2_minus_det", "MinusDet"), ("D2_recall_cor2det_minus_cor2", "DetGain")):
                if key in t:
                    for op in ("chair", "half"):
                        put_ci(m, f"cor{d}{tag}@{op}", t[key][op], 1)
            ab = dict(t.get("ablation_chair", {}))  # descriptive component ablation at the CHAIR_i point
            if "ask2" in e["methods"]:
                ab.setdefault("A_over_caption", e["methods"]["ask2"]["chair"]["delta"]["recall"])
            for k, tag in (("A_over_caption", "AblA"), ("Q_over_A", "AblQ"), ("look_over_AQ", "AblLook"),
                           ("look_over_AQ_small", "AblLookSmall")):
                if k in ab:
                    put_ci(m, f"cor{d}{tag}", ab[k], 1)
            for k in ("V1", "V2_equal", "V2_half", "V3_validity", "V4", "V5_chair", "W1", "W2", "D2"):
                counts[(dom, k)] = counts.get((dom, k), 0) + bool(t.get(k))
        put("all", f"nCor{'Amber' if dom == 'amber' else ''}Models", len(models))
    for (dom, k), n in counts.items():
        put("all", f"nCor{'Amber' if dom == 'amber' else ''}{k.replace('_', '')}", n)
    for dom in ("coco", "amber"):  # evidence diagnostic (om_cor_diag.py; descriptive, post hoc)
        path = ROOT / "outputs/omission" / f"cor_diag_{dom}.json"
        if not path.exists():
            continue
        d = dom if dom == "amber" else ""
        for m, e in json.loads(path.read_text(encoding="utf-8"))["models"].items():
            for src, tag in (("A", "A"), ("Q", "Q"), ("D", "D"), ("p_cor2_b0.5", "Cor"), ("p_det", "Det"),
                             ("p_cor2det_b0.5", "CorDet")):
                for metric, mt in (("auroc", "Auc"), ("ap", "Ap")):
                    v = e[metric]["unmentioned"].get(src)
                    if v:
                        put(m, f"cor{d}Diag{mt}{tag}", f"{v['value']:.2f}")
                        put(m, f"cor{d}Diag{mt}{tag}CI", f"[{v['lo']:.2f}, {v['hi']:.2f}]")
            put(m, f"cor{d}DiagPrev", f"{100 * e['prevalence_unmentioned']:.1f}")
            put(m, f"cor{d}DiagMissed", f"{e['missed_present_per_image']:.1f}")
            put(m, f"cor{d}DiagPresent", f"{e['present_per_image']:.1f}")
            put(m, f"cor{d}DiagUncredited", f"{100 * e['present_uncredited_share_mentioned']:.0f}")


def table_macros(A, C, I):
    """Numbers quoted in the prose, as \\res{model}{key} (a missing key prints ?? in the PDF, never a stale value)."""
    defs = []

    def put(m, key, value):
        value = str(value)
        if re.fullmatch(r"[\[\]\d\s,.+-]+", value):  # numbers: typeset minus, not a hyphen
            value = value.replace("-", "$-$")
        defs.append(f"\\expandafter\\def\\csname res@{m}@{key}\\endcsname{{{value}}}")

    def put_ci(m, key, s, d=1, scale=1.0):
        put(m, key, f"{scale * s['estimate']:+.{d}f}")
        put(m, key + "CI", f"[{scale * s['lo']:+.{d}f}, {scale * s['hi']:+.{d}f}]")

    no_loss, ebr_works, law_holds, law_total, oos_holds, oos_total = 0, 0, 0, 0, 0, 0
    front_shares = []
    for m, a in A.items():
        r1 = a["R1"]
        put(m, "name", NAMES[m])
        put(m, "outAll", f"{r1['output']['all']:.1f}")
        no_loss += r1["verdict"].startswith("NO")
        token_stages = {k: v for k, v in r1["stages"].items() if k != "Q"}
        best = max(token_stages, key=lambda k: token_stages[k]["all"]["delta_vs_output"]["estimate"])
        put(m, "bestStage", best.split("_")[0] + (" (80-label)" if best.endswith("full") else ""))
        put_ci(m, "bestStageDelta", token_stages[best]["all"]["delta_vs_output"], 2)
        put_ci(m, "EDelta", r1["stages"]["E_matched"]["all"]["delta_vs_output"], 2)
        put_ci(m, "QDelta", r1["stages"]["Q"]["all"]["delta_vs_output"], 2)
        put_ci(m, "QSmall", r1["stages"]["Q"]["q1_recall_delta"], 1)
        put_ci(m, "ESmall", r1["stages"]["E_matched"]["q1_recall_delta"], 1)
        for c, e in a["R2"]["per_config"].items():
            law_total += 1
            law_holds += bool(e["tokens_law"]["holds"])
            put(m, f"miss@{c}", f"{e['tokens_law']['miss_rate']:.1f}")
            put(m, f"slope@{c}", f"{e['tokens_law']['slope']:+.2f}")
            put(m, f"medTok@{c}", f"{e['median_tokens']:.0f}")
        for c, o in a["R2"].get("out_of_sample", {}).items():
            oos_total += 1
            oos_holds += bool(o["holds"])
            put(m, f"pred@{c}", f"{o['predicted_miss_rate']:.1f}")
            put(m, f"obs@{c}", f"{o['observed']['estimate']:.1f}")
        for c, e in a["R3"].items():
            put_ci(m, f"recall@{c}", e["recall_q1q2"]["delta"], 1)
            put_ci(m, f"fpr@{c}", e["fpr"]["delta"], 1)
            put_ci(m, f"aurocDashb@{c}", e["auroc_dashb"]["delta"], 2)
        cl = a["R4"].get("classes", {})
        put(m, "misses", a["R4"].get("n_true_misses", "??"))
        for k in ("out_of_view", "not_encoded", "lost_downstream"):
            if k in cl:
                put(m, k.replace("_", ""), f"{cl[k]['share']['estimate']:.0f}")
        if cl:  # union of out-of-view and visible below-threshold misses
            front_shares.append(sum(cl[k]["share"]["estimate"] for k in ("out_of_view", "not_encoded") if k in cl))
        r5 = a["R5"]
        ebr_works += r5["verdict"] == "WORKS"
        for bench in ("repope", "dashb"):
            put_ci(m, f"ebr@{bench}", r5[bench]["delta_vs_cheap"], 2)
            put_ci(m, f"rich@{bench}", r5[bench]["delta_always_rich_vs_cheap"], 2)
            put(m, f"cost@{bench}", f"{r5[bench]['relative_cost']:.2f}")
        sens = load(OUT / m / "analysis_l2ext.json")
        if sens is not None:
            put(m, "sensVerdictSame", "yes" if sens["R1"]["verdict"] == r1["verdict"] else "no")
    put("all", "nModels", len(A))
    put("all", "nNoLoss", no_loss)
    put("all", "nEbrWorks", ebr_works)
    put("all", "nLawHolds", law_holds)
    put("all", "nLaw", law_total)
    put("all", "nOosHolds", oos_holds)
    if front_shares:
        put("all", "frontMin", f"{min(front_shares):.0f}")
        put("all", "frontMax", f"{max(front_shares):.0f}")
    put("all", "nOos", oos_total)
    if C:
        cap_holds = cap_total = chair_null = recall_up = cap_models = 0
        for m in MODELS:
            if m in C:
                cap_models += 1
                chair_null += C[m]["delta"]["CHAIR_i"]["lo"] <= 0 <= C[m]["delta"]["CHAIR_i"]["hi"]
                recall_up += C[m]["delta"]["object_recall"]["lo"] > 0
                for c in C[m]["delta"]["configs"]:  # every captioned configuration: slope CI entirely below 0
                    cap_total += 1
                    cap_holds += C[m][c]["omission_law"]["slope_hi"] < 0
                law = C[m]["base"]["omission_law"]  # the default configuration (InternVL's pair is low, base)
                put(m, "capSlope", f"{law['slope']:+.2f}")
                put(m, "capSlopeCI", f"[{law['slope_lo']:+.2f}, {law['slope_hi']:+.2f}]")
                put_ci(m, "capRecall", C[m]["delta"]["object_recall"], 1)
                put_ci(m, "capChairI", C[m]["delta"]["CHAIR_i"], 2)
        put("all", "nCapLawHolds", cap_holds)
        put("all", "nCapLaw", cap_total)
        put("all", "nCapModels", cap_models)
        put("all", "nCapChairNull", chair_null)  # CHAIR_i change: 95% CI includes 0
        put("all", "nCapRecallUp", recall_up)    # object recall change: 95% CI above 0
    if I:
        put("all", "int8Repope", f"{I['repope']['delta_int8_minus_bf16']['estimate']:+.2f}")
        put("all", "int8Dashb", f"{I['dashb']['delta_int8_minus_bf16']['estimate']:+.2f}")
    review_macros(A, put, put_ci)
    cor_macros(load_cor(), put, put_ci)
    write("macros", ["% generated by scripts/om_tables.py; use \\res{model}{key}", r"\makeatletter",
                     r"\newcommand{\res}[2]{\@ifundefined{res@#1@#2}{\textbf{??}}{\csname res@#1@#2\endcsname}}",
                     *defs, r"\makeatother"])


def main():
    table_configs()
    table_checks()
    A = {m: load(OUT / m / "analysis.json") for m in MODELS}
    A = {m: v for m, v in A.items() if v is not None}
    if A:
        table_r1(A)
        table_r2(A, load(OUT / "universality.json"))
        table_r3(A)
        table_r4(A)
        table_r5(A)
        table_sensitivity(A)
        table_review(A)
    if (C := load(OUT / "captions.json")) is not None:
        table_captions(C)
    if (I := load(OUT / "int8_control.json")) is not None:
        table_int8(I)
    table_cor(load_cor())
    if A:
        table_macros(A, C, I)


if __name__ == "__main__":
    main()
