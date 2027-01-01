"""GPT-6 Luna's rows for the paper's tables. The API gives answers only, so every entry that needs scores, hidden states or attention is '--'."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OM = ROOT / "outputs/omission"
NAME = "GPT-6 Luna"
CONFIGS = ("half", "base", "high")
read = lambda p: json.loads((OM / p).read_text(encoding="utf-8"))
R, COMPARE = read("luna_cover/results.json"), read("compare/results.json")["sets"]


def row(*cells):
    return " & ".join([NAME, *cells]) + r" \\"


def dashes(n):
    return ["--"] * n


def end(rows):
    """Table rows with Luna's block separated by a rule."""
    return [r"\midrule", *rows]


def recall(name):
    """Recall (%) of the saved answers on one COCO file, all present objects."""
    rows = [json.loads(x) for x in (ROOT / f"data/fcct/{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    said = {r["id"]: r["answer"] for r in map(json.loads, (OM / f"compare/luna_{name}.jsonl").read_text(encoding="utf-8").splitlines())}
    present = [said[r["sample_id"]] == "yes" for r in rows if r["label"] == "yes"]
    return 100 * sum(present) / len(present)
