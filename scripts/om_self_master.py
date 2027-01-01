"""Gated chain for the self-located boost; starts when om_synth_master.py has ended.

    .venv/Scripts/python.exe -u scripts/om_self_master.py
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs/omission/logs"
MODELS = ("qwen", "llava", "qwen7b", "internvl")


def run(log, *args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)
    with (LOGS / log).open("w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/om_self.py"), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    print("   ", " | ".join(x[:300] for x in (LOGS / log).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:]), flush=True)
    if code:
        sys.exit(f"SELF_FAIL {args}")


def main():
    while not re.search(r"SYNTH_DONE|SYNTH_STOP|SYNTH_FAIL|Traceback", (LOGS / "synth_master.log").read_text(encoding="utf-8", errors="replace")):
        time.sleep(30)
    for m in MODELS:
        run(f"self_limit_{m}.log", "gpu", "--model", m, "--split", "dev", "--limit", "3")
    for m in MODELS:
        run(f"self_dev_{m}.log", "gpu", "--model", m, "--split", "dev")
    run("self_choose.log", "choose")
    if not json.loads((ROOT / "outputs/omission/self/settings.json").read_text(encoding="utf-8"))["run_test"]:
        print("SELF_STOP no dev gain in two models: the test is not run (stop rule)", flush=True)
        return
    for split in ("test", "amber"):
        for m in MODELS:
            run(f"self_{split}_{m}.log", "gpu", "--model", m, "--split", split)
    run("self_eval.log", "eval")
    print("SELF_DONE", flush=True)


if __name__ == "__main__":
    main()
