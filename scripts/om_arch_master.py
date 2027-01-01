"""Gated chain for the two further models; starts when om_restore_master.py has ended.

    .venv/Scripts/python.exe -u scripts/om_arch_master.py
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS, BASE = ROOT / "outputs/omission/logs", ROOT / "outputs/omission/restore"
MODELS, TOL = ("smolvlm", "idefics3"), {"smolvlm": 0.30, "idefics3": 1.0}


def run(script, log, *args):
    print(time.strftime("%H:%M:%S"), script, *args, flush=True)
    with (LOGS / log).open("w", encoding="utf-8") as f:
        code = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), *args], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    tail = (LOGS / log).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:]
    print("   ", " | ".join(x[:400] for x in tail), flush=True)
    if code:
        sys.exit(f"ARCH_FAIL {script} {args}")


def gate(m, split, share):
    plan = json.loads((BASE / m / f"{split}_plan.json").read_text(encoding="utf-8"))["questions"]
    got = {(r["sample_id"], r["role"], r["paired_with"]): r["margins"]["sham"] for r in
           map(json.loads, (BASE / m / f"{split}_results.jsonl").read_text(encoding="utf-8").splitlines())}
    d = [(got[(q["sample_id"], q["role"], q.get("paired_with"))], q["saved_margin"]) for q in plan]
    within = sum(abs(a - b) <= TOL[m] for a, b in d) / len(d)
    agree = sum((a > 0) == (b > 0) for a, b in d) / len(d)
    print(f"V0 {split} {m}: within {within:.4f}, agreement {agree:.4f}", flush=True)
    if share and min(within, agree) < share:
        sys.exit(f"ARCH_FAIL V0 gate {m}")


def main():
    log = LOGS / "restore_master.log"
    while not re.search(r"MASTER_DONE|FAIL|fails|Traceback", log.read_text(encoding="utf-8", errors="replace")):
        time.sleep(30)
    snap = ROOT / ".venv/hf_home/hub/models--HuggingFaceM4--Idefics3-8B-Llama3/snapshots/fddb4ff79181e55a994674777e06cd5456ce3dc3"
    if len(list(snap.glob("*.safetensors"))) != 4:
        sys.exit("ARCH_FAIL Idefics3 weights incomplete")
    for m in MODELS:
        run("om_arch.py", f"arch_margins_dev_{m}.log", "margins", "--model", m, "--split", "dev")
        run("om_arch.py", f"arch_plan_dev_{m}.log", "plan", "--model", m, "--split", "dev")
        run("om_restore_gpu.py", f"restore_dev_{m}.log", "--model", m, "--split", "dev")
        gate(m, "dev", 0.98)
    run("om_restore_eval.py", "restore_arch_eval_dev.log", "--split", "dev", "--arch")
    alpha = json.loads((BASE / "alpha_arch.json").read_text(encoding="utf-8"))["alpha"]
    print("alpha", alpha, flush=True)
    for m in MODELS:
        run("om_arch.py", f"arch_margins_test_{m}.log", "margins", "--model", m, "--split", "test")
        run("om_arch.py", f"arch_plan_test_{m}.log", "plan", "--model", m, "--split", "test")
        run("om_restore_gpu.py", f"restore_test_{m}.log", "--model", m, "--split", "test", "--alpha", str(alpha[m]))
        gate(m, "test", 0)
    run("om_restore_eval.py", "restore_arch_eval_test.log", "--split", "test", "--arch")
    print("ARCH_DONE", flush=True)


if __name__ == "__main__":
    main()
