"""Gated chain for the synthetic coverage test; starts when om_self_master.py has ended.

    .venv/Scripts/python.exe -u scripts/om_synth_master.py
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs/omission/logs"
MODELS = ("qwen", "qwen7b", "internvl")


def run(log, *args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)
    with (LOGS / log).open("w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/om_synth.py"), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    print("   ", " | ".join(x[:500] for x in (LOGS / log).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:]), flush=True)
    if code:
        sys.exit(f"SYNTH_FAIL {args}")


def main():
    while not re.search(r"SELF_DONE|SELF_STOP|SELF_FAIL|Traceback", (LOGS / "self_master.log").read_text(encoding="utf-8", errors="replace")):
        time.sleep(30)
    for split in ("dev", "test"):
        for m in MODELS:
            run(f"synth_{split}_{m}.log", "gpu", "--model", m, "--split", split)
        run(f"synth_eval_{split}.log", "eval", "--split", split)
        easiest = {m: e["S0"]["easiest"] for m, e in json.loads((ROOT / f"outputs/omission/synth_{split}.json").read_text(encoding="utf-8")).items()}
        print(split, "easiest cell, % missed", easiest, flush=True)
        if split == "dev" and (len(easiest) != len(MODELS) or max(easiest.values()) > 20):
            sys.exit("SYNTH_STOP S0 on dev after Amendment 1: the test is not run")
    print("SYNTH_DONE", flush=True)


if __name__ == "__main__":
    main()
