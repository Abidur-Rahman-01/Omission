"""Chain for the VPFC baseline; starts when om_controls_master.py has ended.  .venv/Scripts/python.exe -u scripts/om_vpfc_master.py"""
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
        code = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/om_vpfc.py"), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    print("   ", " | ".join(x[:300] for x in (LOGS / log).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]), flush=True)
    if code:
        sys.exit(f"VPFC_FAIL {args}")


while not re.search(r"CONTROLS_DONE|CONTROLS_FAIL|Traceback", (LOGS / "controls_master.log").read_text(encoding="utf-8", errors="replace")):
    time.sleep(30)
for m in MODELS:
    run(f"vpfc_limit_{m}.log", "gpu", "--model", m, "--split", "dev", "--limit", "3")
for m in MODELS:
    run(f"vpfc_dev_{m}.log", "gpu", "--model", m, "--split", "dev")
run("vpfc_choose.log", "choose")
for m in MODELS:
    run(f"vpfc_test_{m}.log", "gpu", "--model", m, "--split", "test")
run("vpfc_eval.log", "eval")
print("VPFC_DONE", flush=True)
