"""Chain for the O1/X1 controls; starts when om_synth_master.py has ended.  .venv/Scripts/python.exe -u scripts/om_controls_master.py"""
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
        code = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/om_controls.py"), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    print("   ", " | ".join(x[:300] for x in (LOGS / log).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]), flush=True)
    if code:
        sys.exit(f"CONTROLS_FAIL {args}")


while not re.search(r"SYNTH_DONE|SYNTH_STOP|SYNTH_FAIL|Traceback", (LOGS / "synth_master.log").read_text(encoding="utf-8", errors="replace")):
    time.sleep(30)
for m in MODELS:
    run(f"controls_limit_{m}.log", "gpu", "--model", m, "--split", "dev", "--limit", "8")
for m in MODELS:
    run(f"controls_test_{m}.log", "gpu", "--model", m, "--split", "test")
run("controls_eval.log", "eval", "--split", "test")
print("CONTROLS_DONE", flush=True)
