"""Package the ICML 2027 submission: paper sources and an anonymized code + results supplement.

    .venv/Scripts/python.exe scripts/om_package_icml.py

Build the PDF first (paper/: pdflatex icml, bibtex icml, pdflatex icml x2). Writes
  release/icml2027_paper.zip       icml.tex (anonymous review mode), icml.bbl, refs.bib, ICML style files, sections, tables, figures
  release/icml2027_supplement.zip  code (src/, scripts/, configs/, tests/), pre-registration specs, question files and
                                   the derived results every table is generated from
The supplement is scanned for identifying strings (names, institution, e-mail, user paths); any hit aborts packaging.
Entries are sorted with a fixed timestamp, so the same inputs give byte-identical zips.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAMP = (2027, 1, 1, 0, 0, 0)
IDENTIFYING = re.compile(rb"khaled|zinnurine|abidur|sadik|ruet|nahiduzzaman|rajshahi|rmit|USERAS|@gmail|\.ac\.bd", re.IGNORECASE)
# The submission sources keep the anonymous author block that the template prints in review mode.
ANON_AUTHORS = (b"    \\icmlauthor{Anonymous Authors}{anon}\n  \\end{icmlauthorlist}\n"
                b"  \\icmlaffiliation{anon}{Anonymous Institution}\n"
                b"  \\icmlcorrespondingauthor{Anonymous Authors}{anon@anon.org}\n")

# paper/icml.pdf shows the real authors, so it is left out: compile the zipped source for the anonymous PDF.
PAPER = ["paper/icml.tex", "paper/icml.bbl", "paper/refs.bib", "paper/icml2027.sty",
         "paper/icml2027.bst", "paper/fancyhdr.sty", "paper/algorithm.sty", "paper/algorithmic.sty"]
PAPER_GLOBS = ["paper/icml_sections/*.tex", "paper/tables/*.tex", "paper/figures/*.png", "paper/figures/*.pdf"]

SUPPLEMENT_GLOBS = [
    "src/fcct/*.py", "scripts/om_*.py", "scripts/om_*.sh", "scripts/readback_*.py", "scripts/rethink*.py",
    "configs/*.json", "tests/*.py", "requirements*.txt", "docs/superpowers/specs/*.md",
    "data/fcct/*.jsonl", "data/fcct/*_areas.json", "data/fcct/repope_labels.json",
    "outputs/omission/baselines.json", "outputs/omission/captions.json", "outputs/omission/followups.json",
    "outputs/omission/fresh_readout.json", "outputs/omission/int8_control.json", "outputs/omission/prior_check.json",
    "outputs/omission/universality.json", "outputs/omission/*/analysis*.json",
    "outputs/omission/review/*.json", "outputs/omission/smolvlm/*.json", "outputs/omission/smolvlm/margins_test.jsonl",
    "outputs/omission/review/w1/*/plan.json", "outputs/omission/review/w1/*/results.jsonl",
    "outputs/omission/review/w1/*/plan_other.json", "outputs/omission/review/w1/*/results_b.jsonl",
    "outputs/readback/*/results.json", "outputs/readback/*/test_scores.npz", "outputs/rethink/*/scores/*.jsonl",
]
EXCLUDE = re.compile(r"__pycache__|om_cor|om_woodpecker|om_complete|om_package|om_detect_vocab|amber_metric")

README = """Missed but Still Readable -- anonymized supplement (ICML 2027 submission)

code/        src/fcct (models, capture, probes, metrics), scripts/ (every experiment and every table generator),
             configs/, tests/
specs/       pre-registration documents (decision rules written before the corresponding scores existed)
data/        question files (COCO/POPE-style, fresh set, AMBER existence), object areas, RePOPE labels
results/     derived results that every table and \\res{} number in the paper is generated from

Regenerate the paper's numbers:  python scripts/om_tables.py && python scripts/om_tables_baselines.py
                                 && python scripts/om_tables_review.py
Locus, transfer, label cost (B6-B8, R4s): python scripts/om_review_cc_gpu.py --model qwen (GPU), then
                                 python scripts/om_review_eval.py
Fifth model (R2b):               python scripts/om_smolvlm.py --stage geometry|margins|law
Refit as a weight edit (M1, B9, B10): python scripts/om_data_amber_disc.py (needs AMBER's
                                 data/query/query_discriminative.json), python scripts/om_review_gpu2.py --model qwen
                                 (GPU), then python scripts/om_review_eval2.py
Label-free read-outs (L, LA):    python scripts/om_review_labelfree.py; python scripts/om_review_gpu2.py --model qwen
                                 --sets fresh2 (GPU), then python scripts/om_review_lookagain.py
Token sufficiency (T0-T4, S):   python scripts/om_w1_plan.py (plan; SHA-256 in the spec), python scripts/om_w1_gpu.py
                                 --model qwen (GPU), then python scripts/om_w1_eval.py
Leakage, second null, link (C, N, K): python scripts/om_w1b_plan.py, python scripts/om_w1b_gpu.py --model qwen
                                 (GPU), then python scripts/om_w1b_eval.py
Re-run the read-out controls:    python scripts/om_baselines_gpu.py --model qwen  (GPU)  then
                                 python scripts/om_baselines_eval.py
Raw features (~650 GB of hidden states) are not included; scripts/readback_extract.py and scripts/om_run.py
recompute them from the public model checkpoints pinned in src/fcct/vlm.py and configs/.
"""


def files(patterns, exclude=None):
    out = set()
    for pattern in patterns:
        for path in ROOT.glob(pattern):
            rel = path.relative_to(ROOT).as_posix()
            if path.is_file() and not (exclude and exclude.search(rel)):
                out.add(rel)
    return sorted(out)


def write(zip_path: Path, entries: dict[str, bytes]):
    zip_path.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, entries[name])
    print(f"{zip_path.relative_to(ROOT)}: {len(entries)} files, {zip_path.stat().st_size / 1e6:.1f} MB")


def main():
    paper = {}
    for rel in PAPER + files(PAPER_GLOBS):
        path = ROOT / rel
        if not path.exists():
            raise FileNotFoundError(f"{rel} is missing: build the PDF first")
        data = path.read_bytes()
        if rel == "paper/icml.tex":  # strip the real author block from the zipped source
            data = data.replace(b"\r\n", b"\n")
            a = data.index(b"    \\icmlauthor{")
            b = data.index(b"\n", data.rindex(b"\\icmlcorrespondingauthor")) + 1
            data = data[:a] + ANON_AUTHORS + data[b:]
            if data.count(b"\\usepackage[preprint]{icml2027}") != 1:
                raise SystemExit("icml.tex: expected one [preprint] option to switch to review mode")
            data = data.replace(b"\\usepackage[preprint]{icml2027}", b"\\usepackage{icml2027}")
        if IDENTIFYING.search(data) and not rel.endswith(".pdf"):
            raise SystemExit(f"identifying strings in paper source {rel}")
        paper["where_omission_is_born/" + rel.removeprefix("paper/")] = data
    write(ROOT / "release/icml2027_paper.zip", paper)

    supplement = {"supplement/README.txt": README.encode("utf-8")}
    hits = []
    for rel in files(SUPPLEMENT_GLOBS, EXCLUDE):
        data = (ROOT / rel).read_bytes()
        if IDENTIFYING.search(data):
            hits.append(rel)
        if rel.startswith(("src/", "scripts/", "configs/", "tests/", "requirements")):
            target = "code/" + rel
        elif rel.startswith("docs/"):
            target = "specs/" + Path(rel).name
        elif rel.startswith("data/"):
            target = rel
        else:
            target = "results/" + rel.removeprefix("outputs/")
        supplement["supplement/" + target] = data
    if hits:
        raise SystemExit("identifying strings found, not packaged:\n  " + "\n  ".join(hits))
    write(ROOT / "release/icml2027_supplement.zip", supplement)


if __name__ == "__main__":
    main()
