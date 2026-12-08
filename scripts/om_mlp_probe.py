"""Non-linear multi-instance encoder probe (descriptive, post hoc; review follow-up).

    .venv/Scripts/python.exe -u scripts/om_mlp_probe.py --model llava

Does a non-linear reader find presence evidence in the encoder output E that the linear MIL probe misses?
Token scores come from a shared MLP, s_p = W2 GELU(W1 z_p + b1) (z_p = standardised token, hidden width 512,
one output per COCO category); they are pooled per image with the temperature log-mean-exp of the linear probe
(src/fcct/om_probe.py) and a per-category bias is added. Supervision: all 80 COCO labels of the probe-train
images (the linear probe's "full" setting), on the 1,500 probe_train images plus the 4,500 probe_train_x images.
Training: AdamW, blocks of 32 consecutive images in a seeded random order, up to 30 epochs, the per-category bias starting at the log-odds of its training base rate; the epoch, the
temperature and the weight decay are selected by development AUROC on the dev questions; only the selected
network's test scores are kept, and test AUROC is never computed here. Writes outputs/omission/<model>/base/probes_mlp/E_mlp.{npz,json}, read by
om_analyze.py --probe-dir probes_mlp.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

HIDDEN = 512
TAUS = (0.25, 1.0, 4.0, 16.0)
WEIGHT_DECAYS = (1e-2, 1.0, 10.0)  # widened after the first LLaVA fit selected 1.0, then the edge
EPOCHS = 30
BLOCK_IMAGES = 32
LR = 1e-3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["llava", "qwen", "qwen7b"])
    parser.add_argument("--extra-train", default="probe_train_x", help="'' to train on probe_train only (smoke)")
    parser.add_argument("--out-name", default="probes_mlp")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--score-split", help="apply the saved network to this captured split (e.g. fresh): the "
                        "saved test scores are reproduced first; writes E_mlp_<split>.npz")
    args = parser.parse_args()

    import torch
    from fcct.experiment import deterministic
    from fcct.io import read_jsonl, write_json
    from fcct.om_capture import RaggedStore
    from fcct.om_probe import pool, saturate_inf
    from fcct.rb_data import question_object
    from fcct.rb_metrics import auroc

    deterministic(17)
    device = torch.device("cuda")
    base = ROOT / "outputs/omission" / args.model / "base"
    run = json.loads((base / "run.json").read_text(encoding="utf-8"))
    captured = ["E", "P"] + [f"I{l}" for l in run["layers"]]
    instances = json.loads((ROOT / "data/fcct/sources/instances_val2014.json").read_text(encoding="utf-8"))
    names = sorted(instances["categories"], key=lambda c: c["id"])
    cat_index = {c["name"]: i for i, c in enumerate(names)}
    coco_to_index = {c["id"]: i for i, c in enumerate(names)}
    present = defaultdict(set)
    for a in instances["annotations"]:
        if not a.get("iscrowd", 0) and a["bbox"][2] > 0 and a["bbox"][3] > 0:
            present[a["image_id"]].add(coco_to_index[a["category_id"]])
    C = len(names)

    def open_store(split, file, stages):
        rows = read_jsonl(ROOT / "data/fcct" / file)
        return rows, RaggedStore(base / split, rows, model=args.model, config="base", stages=stages,
                                 n_pass=run["n_pass"], chunk=50, readonly=True)

    out = base / args.out_name
    if args.score_split:
        score_saved(args, base, out, captured, cat_index, C, open_store)
        return
    parts = [open_store("probe_train", "probe_train.jsonl", captured)]
    if args.extra_train:
        meta = json.loads((base / args.extra_train / "meta.json").read_text(encoding="utf-8"))
        parts.append(open_store(args.extra_train, f"{args.extra_train}.jsonl", meta["stages"]))
    t0 = time.time()
    tokens, offsets, plan = [], [0], []
    for _, store in parts:
        t, o = store.load_stage("E")
        tokens.append(t)
        offsets.extend((o[1:] + offsets[-1]).tolist())
        plan += store.plan
    tokens = np.concatenate(tokens)
    saturate_inf(tokens)
    offsets = np.asarray(offsets, dtype=np.int64)
    labels = np.zeros((len(plan), C), dtype=np.float32)
    for i, p in enumerate(plan):
        labels[i, list(present[p["image_id"]])] = 1.0
    print(f"[{args.model}] E train tokens {tokens.shape}, {len(plan)} images, load {time.time() - t0:.0f}s", flush=True)

    # Standardisation moments from the training tokens (float64 accumulation).
    mean = np.zeros(tokens.shape[1]); square = np.zeros(tokens.shape[1])
    for lo in range(0, len(tokens), 200_000):
        block = tokens[lo:lo + 200_000].astype(np.float64)
        mean += block.sum(0); square += (block ** 2).sum(0)
    mean /= len(tokens)
    std = np.sqrt(np.maximum(square / len(tokens) - mean ** 2, 0)).clip(1e-6)
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=device)
    train_tokens = torch.from_numpy(tokens).pin_memory()
    del tokens
    labels_t = torch.as_tensor(labels, device=device)

    def eval_set(split, file):
        rows, store = open_store(split, file, captured)
        t, o = store.load_stage("E")
        saturate_inf(t)
        index = {p["image"]: i for i, p in enumerate(store.plan)}
        image = np.array([index[r["image"]] for r in rows])
        category = np.array([cat_index[question_object(r)] for r in rows])
        y = np.array([r["label"] == "yes" for r in rows])
        return {"tokens": torch.from_numpy(t).pin_memory(), "offsets": o, "image": image, "category": category,
                "y": y, "ids": np.array([r["sample_id"] for r in rows])}

    dev, test = eval_set("dev", "val.jsonl"), eval_set("test", "pope.jsonl")

    class Net(torch.nn.Module):
        def __init__(self, D, tau):
            super().__init__()
            self.tau = tau
            self.mlp = torch.nn.Sequential(torch.nn.Linear(D, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, C))
            self.bias = torch.nn.Parameter(torch.zeros(C))

        def forward(self, x, segment, n):
            z = (x.float() - mean_t) / std_t
            return pool(self.mlp(z), segment, n, self.tau) + self.bias

    def blocks(off, size):
        n = len(off) - 1
        return [(a, min(a + size, n)) for a in range(0, n, size)]

    def run_blocks(net, store_tokens, off, a, b):
        lo, hi = int(off[a]), int(off[b])
        x = store_tokens[lo:hi].to(device, non_blocking=True)
        segment = torch.from_numpy(np.repeat(np.arange(b - a), np.diff(off[a:b + 1]))).to(device)
        return net(x, segment, b - a)

    @torch.no_grad()
    def scores(net, data):
        net.eval()
        out = np.zeros((len(data["offsets"]) - 1, C), dtype=np.float32)
        for a, b in blocks(data["offsets"], 64):
            out[a:b] = run_blocks(net, data["tokens"], data["offsets"], a, b).cpu().numpy()
        net.train()
        return out[data["image"], data["category"]]

    train_blocks = blocks(offsets, BLOCK_IMAGES)
    best, grid = None, []
    for tau in TAUS:
        for wd in WEIGHT_DECAYS:
            torch.manual_seed(17)
            net = Net(train_tokens.shape[1], tau).to(device)
            with torch.no_grad():  # start from the base rates, not from 0.5
                rate = labels_t.mean(0).clamp(1e-4, 1 - 1e-4)
                net.bias.copy_(torch.log(rate / (1 - rate)))
            opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=wd)
            rng = np.random.default_rng(17)
            for epoch in range(1, args.epochs + 1):
                t1 = time.time()
                total = 0.0
                for k in rng.permutation(len(train_blocks)):
                    a, b = train_blocks[k]
                    logits = run_blocks(net, train_tokens, offsets, a, b)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels_t[a:b])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += float(loss) * (b - a)
                dev_scores = scores(net, dev)
                score = 100 * auroc(dev_scores, dev["y"])
                grid.append({"tau": tau, "weight_decay": wd, "epoch": epoch, "dev_auroc": score,
                             "train_loss": total / (len(offsets) - 1)})
                print(f"  tau={tau} wd={wd} epoch {epoch}: train loss {total / (len(offsets) - 1):.4f}, "
                      f"dev AUROC {score:.2f} ({time.time() - t1:.0f}s)", flush=True)
                if best is None or score > best["dev_auroc"]:
                    best = {"tau": tau, "weight_decay": wd, "epoch": epoch, "dev_auroc": score,
                            "dev": dev_scores, "test": scores(net, test),
                            "state": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}}
    edge = {"tau": best["tau"] in (TAUS[0], TAUS[-1]), "weight_decay": best["weight_decay"] in (WEIGHT_DECAYS[0], WEIGHT_DECAYS[-1]),
            "epoch": best["epoch"] == args.epochs}
    out.mkdir(exist_ok=True)
    torch.save({"state": best["state"], "mean": mean, "std": std, "tau": best["tau"], "hidden": HIDDEN, "C": C},
               out / "E_mlp.pt")
    np.savez(out / "E_mlp.npz", dev=best["dev"], test=best["test"], dev_ids=dev["ids"], test_ids=test["ids"])
    write_json(out / "E_mlp.json", {"stage": "E", "supervision": "mlp", "tau": best["tau"], "l2": best["weight_decay"],
                                    "epoch": best["epoch"], "dev_auroc": best["dev_auroc"], "grid_edge": edge,
                                    "train_pairs": int(labels.size), "train_images": len(plan), "hidden": HIDDEN,
                                    "lr": LR, "block_images": BLOCK_IMAGES, "grid": grid})
    print(f"[{args.model}] grid edge: {edge}", flush=True)
    print(f"[{args.model}] selected tau={best['tau']} wd={best['weight_decay']} epoch {best['epoch']}: "
          f"dev AUROC {best['dev_auroc']:.2f}", flush=True)
    print("OM_MLP_COMPLETE", flush=True)


def build_net(D, C, tau, hidden, mean, std, device):
    import torch
    from fcct.om_probe import pool
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=device)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tau = tau
            self.mlp = torch.nn.Sequential(torch.nn.Linear(D, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, C))
            self.bias = torch.nn.Parameter(torch.zeros(C))

        def forward(self, x, segment, n):
            z = (x.float() - mean_t) / std_t
            return pool(self.mlp(z), segment, n, self.tau) + self.bias

    return Net().to(device)


def question_scores(net, tokens, offsets, image, category, C, device):
    """Pooled per-question scores of ``net`` over a ragged token store (blocks of 64 images)."""
    import torch
    out = np.zeros((len(offsets) - 1, C), dtype=np.float32)
    net.eval()
    with torch.no_grad():
        for a in range(0, len(offsets) - 1, 64):
            b = min(a + 64, len(offsets) - 1)
            x = tokens[int(offsets[a]):int(offsets[b])].to(device, non_blocking=True)
            segment = torch.from_numpy(np.repeat(np.arange(b - a), np.diff(offsets[a:b + 1]))).to(device)
            out[a:b] = net(x, segment, b - a).cpu().numpy()
    return out[image, category]


def score_saved(args, base, out, captured, cat_index, C, open_store):
    import torch
    from fcct.io import read_jsonl
    from fcct.om_capture import RaggedStore
    from fcct.om_probe import saturate_inf
    from fcct.rb_data import question_object
    device = torch.device("cuda")
    saved = torch.load(out / "E_mlp.pt", weights_only=False)
    reference = np.load(out / "E_mlp.npz")

    def data(split, file, stages):
        rows = read_jsonl(ROOT / "data/fcct" / file)
        meta = json.loads((base / split / "meta.json").read_text(encoding="utf-8"))
        store = RaggedStore(base / split, rows, model=args.model, config="base", stages=meta["stages"] if stages is None
                            else stages, n_pass=meta["n_pass"], chunk=meta["chunk"], readonly=True)
        t, o = store.load_stage("E")
        saturate_inf(t)
        index = {p["image"]: i for i, p in enumerate(store.plan)}
        image = np.array([index[r["image"]] for r in rows])
        category = np.array([cat_index[question_object(r)] for r in rows])
        return torch.from_numpy(t), o, image, category, np.array([r["sample_id"] for r in rows])

    t, o, image, category, ids = data("test", "pope.jsonl", captured)
    net = build_net(t.shape[1], C, saved["tau"], saved["hidden"], saved["mean"], saved["std"], device)
    net.load_state_dict(saved["state"])
    test = question_scores(net, t, o, image, category, C, device)
    diff = float(np.abs(test - reference["test"]).max())
    if list(ids) != list(reference["test_ids"]) or diff > 1e-3:
        raise ValueError(f"saved network does not reproduce its test scores (max |diff| {diff})")
    file = {"dev": "val.jsonl", "test": "pope.jsonl"}.get(args.score_split, f"{args.score_split}.jsonl")
    t, o, image, category, ids = data(args.score_split, file, None)
    scores = question_scores(net, t, o, image, category, C, device)
    np.savez(out / f"E_mlp_{args.score_split}.npz", scores=scores, ids=ids, reproduce_max_abs_diff=diff)
    print(f"[{args.model}] reproduced test scores (max |diff| {diff:.1e}); scored {len(ids)} {args.score_split} "
          f"questions", flush=True)
    print("OM_MLP_SCORE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
