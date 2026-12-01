"""
Evaluate a checkpoint on the INCLUDE-Lux test set (clean + 9 degraded conditions).

Appends one row per checkpoint to --results (CSV) and saves per-video predictions next to the
checkpoint (preds.npz) for McNemar tests with compare.py.

  python evaluate.py --ckpt runs/A6_s0/best.pt --name "A6 full" --results results/results.csv
"""
import argparse
import csv
import os

import numpy as np
from torch.utils.data import DataLoader

from luxhand.data import read_index, EvalDataset
from luxhand.degrade import ALL_CONDITIONS, CONDITION_TYPES
from luxhand.utils import get_device, load_checkpoint, run_inference, topk_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--kp", default="data/kp")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()

    device = get_device()
    model, classes, targs = load_checkpoint(a.ckpt, device)
    rows = read_index(a.index)
    row = {"name": a.name, "ckpt": a.ckpt, "seed": targs.get("seed", 0), "kp": a.kp,
           "ckpt_mtime": int(os.path.getmtime(a.ckpt))}
    preds = {}
    for cond in ALL_CONDITIONS:
        if targs.get("arch") == "hwgate":
            from luxhand.hwgate.data import HWGATEEvalDataset
            ds = HWGATEEvalDataset(rows, a.kp, a.split, cond, classes)
        else:
            ds = EvalDataset(rows, a.kp, a.split, cond, classes, targs["T"], verbose=False)
        if len(ds) == 0:
            continue
        logits, y, *_ = run_inference(model, DataLoader(ds, batch_size=a.bs), device)
        row[f"{cond}_top1"] = topk_acc(logits, y, 1)
        row[f"{cond}_top5"] = topk_acc(logits, y, 5)
        preds[cond] = dict(pred=logits.argmax(1), y=y, vid=np.array(ds.vid_ids()))
    deg = [row[f"{c}_top1"] for c in ALL_CONDITIONS[1:] if f"{c}_top1" in row]
    row["degraded_mean_top1"] = float(np.mean(deg)) if deg else float("nan")
    for t in CONDITION_TYPES:
        v = [row[k] for k in row if k.startswith(t) and k.endswith("_top1")]
        row[f"{t}_mean_top1"] = float(np.mean(v)) if v else float("nan")
    row["relative_robustness"] = row["degraded_mean_top1"] / max(row.get("clean_top1", float("nan")), 1e-9)

    tag = "" if os.path.normpath(a.kp) == os.path.normpath("data/kp") else "_" + os.path.basename(os.path.normpath(a.kp))
    np.savez(os.path.join(os.path.dirname(a.ckpt), f"preds{tag}.npz"),
             **{f"{c}__{k}": v for c, d in preds.items() for k, v in d.items()})

    os.makedirs(os.path.dirname(a.results) or ".", exist_ok=True)
    exists = os.path.exists(a.results)
    fields = ["name", "ckpt", "seed", "kp", "ckpt_mtime", "clean_top1", "degraded_mean_top1", "relative_robustness"] + \
             [f"{t}_mean_top1" for t in CONDITION_TYPES] + \
             [f"{c}_{k}" for c in ALL_CONDITIONS for k in ("top1", "top5") if f"{c}_{k}" != "clean_top1"]
    with open(a.results, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerow(row)
    print(f"[eval] {a.name}: clean={row.get('clean_top1', float('nan')):.4f} "
          f"degraded={row['degraded_mean_top1']:.4f} robustness={row['relative_robustness']:.3f} "
          + " ".join(f"{t}={row[f'{t}_mean_top1']:.3f}" for t in CONDITION_TYPES))


if __name__ == "__main__":
    main()
