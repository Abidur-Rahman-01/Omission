"""Runs the restoration experiments in order, with the specs' fidelity checks as gates. Resumable.

    .venv/Scripts/python.exe -u scripts/om_restore_master.py

Waits for the dev queue (om_restore_queue.sh dev), fixes alpha by the committed rule, runs the presence test (V0 gate on
dev), then VQA dev, its alpha and gate G0, and the VQA test. One model on the GPU at a time.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, LOGS = ROOT / "outputs/omission", ROOT / "outputs/omission/logs"
MODELS = ["qwen", "llava", "qwen7b", "internvl"]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def run(script, log, *args):
    print(f"{time.strftime('%H:%M:%S')} {script} {' '.join(args)}", flush=True)
    with (LOGS / log).open("w", encoding="utf-8") as sink:
        code = subprocess.call([sys.executable, "-u", str(ROOT / "scripts" / script), *args], stdout=sink, stderr=subprocess.STDOUT, cwd=ROOT)
    if code:
        raise SystemExit(f"FAILED {script} {args}: exit {code}, see {LOGS / log}")
    print((LOGS / log).read_text(encoding="utf-8").strip().splitlines()[-1][:300], flush=True)


def gate_v0(split):
    from om_restore_eval import TOLERANCE, load
    for m in MODELS:
        d = load(m, split)
        if d is None:
            raise SystemExit(f"{m} {split} incomplete")
        sham = d["m"]["sham"]
        within = float((abs(sham - d["saved"]) <= TOLERANCE[m]).mean())
        agree = float(((sham > 0) == (d["saved"] > 0)).mean())
        print(f"V0 {split} {m}: within tolerance {within:.4f}, decision agreement {agree:.4f}", flush=True)
        if split == "dev" and (within < 0.99 or agree < 0.98):  # the spec's 99% rule is judged on the test split
            raise SystemExit(f"V0 fails on dev for {m}")


def main():
    last = LOGS / "restore_dev_internvl.log"
    while not (last.exists() and "OM_RESTORE_GPU_COMPLETE" in last.read_text(encoding="utf-8", errors="ignore")):
        if last.exists() and "Traceback" in last.read_text(encoding="utf-8", errors="ignore"):
            raise SystemExit("dev queue failed on InternVL3-8B")
        time.sleep(20)
    time.sleep(10)
    gate_v0("dev")
    run("om_restore_eval.py", "restore_eval_dev.log", "--split", "dev")
    alpha = json.loads((OUT / "restore/alpha.json").read_text(encoding="utf-8"))["alpha"]
    print("alpha", alpha, flush=True)
    for m in MODELS:
        run("om_restore_gpu.py", f"restore_test_{m}.log", "--model", m, "--split", "test", "--alpha", str(alpha[m]))
    gate_v0("test")
    run("om_restore_eval.py", "restore_eval_test.log", "--split", "test")
    print("PRESENCE_TEST_SCORED", flush=True)
    for m in MODELS:
        run("om_vqa_gpu.py", f"vqa_dev_{m}.log", "--model", m, "--split", "dev")
        rows = [json.loads(l) for l in (OUT / f"vqa/{m}/dev_results.jsonl").read_text(encoding="utf-8").splitlines()]
        same = [r["own_generation"] == r["answers"]["sham"] for r in rows if "own_generation" in r]
        print(f"G0 {m}: {sum(same)}/{len(same)}", flush=True)
        if sum(same) < 19:
            raise SystemExit(f"G0 fails for {m}")
    run("om_vqa_eval.py", "vqa_eval_dev.log", "--split", "dev")
    alpha = json.loads((OUT / "vqa/alpha.json").read_text(encoding="utf-8"))
    for m in MODELS:
        run("om_vqa_gpu.py", f"vqa_test_{m}.log", "--model", m, "--split", "test", "--alpha", str(alpha[m]))
    run("om_vqa_eval.py", "vqa_eval_test.log", "--split", "test")
    print("MASTER_DONE", flush=True)


if __name__ == "__main__":
    main()
