"""
Train the official HWGATE recogniser (Patra et al., 2025) on INCLUDE-Lux keypoints.

Recipe from the official code (hwgat/configs.py, utils.py): AdamW lr 5e-4, CosineAnnealingLR(T_max=20)
stepped per epoch, label-smoothed cross-entropy (0.01), the official augmentations. To fit a single GPU
in reasonable time the default is 150 epochs at batch 32 instead of 500 epochs at batch 4 (pass
--epochs 500 --bs 4 for the exact official schedule). The checkpoint is selected like every other model in
this project: best mean of clean and degraded validation accuracy.

Training saves last.pt every epoch and resumes from it automatically if it is interrupted. Gradient-norm
clipping (1.0) is the one addition to the official recipe, for stability (--clip 0 turns it off).

  python train_hwgate.py --out runs/HWGATE_s0 --seed 0              # with degradation augmentation (p_deg 0.7)
  python train_hwgate.py --out runs/HWGATEc_s0 --seed 0 --p_deg 0    # clean-trained, as published
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from luxhand.data import read_index, load_classes
from luxhand.hwgate import HWGATENet
from luxhand.hwgate.data import HWGATETrainDataset
from luxhand.utils import set_seed, get_device


def smooth_ce(logits, y, eps=0.01):
    lp = F.log_softmax(logits, -1)
    return ((1 - eps) * -lp.gather(-1, y[:, None]).squeeze(1) + eps * -lp.mean(-1)).mean()


@torch.no_grad()
def accuracy(model, ds, device, bs):
    model.eval()
    ok = n = 0
    for b in DataLoader(ds, batch_size=bs):
        p = model(b["x"].to(device).float())["logits"].argmax(1).cpu()
        ok += int((p == b["y"]).sum()); n += len(p)
    return ok / max(n, 1)


def _worker_init(wid):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--kp", default="data/kp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p_deg", type=float, default=0.7)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping (0 = off)")
    ap.add_argument("--sched", choices=["official", "cosine"], default="official",
                    help="official: CosineAnnealingLR(T_max=20), restarts every 40 epochs; "
                         "cosine: linear warm-up then one smooth decay over the whole run")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--allow_cpu", action="store_true")
    a = ap.parse_args()

    set_seed(a.seed)
    device = get_device()
    if device.type != "cuda" and not a.allow_cpu:
        raise SystemExit("No CUDA GPU found. Add --allow_cpu to train slowly on the CPU.")
    os.makedirs(a.out, exist_ok=True)
    rows = read_index(a.index)
    classes = load_classes([r for r in rows if r["split"] == "train"])
    tr = HWGATETrainDataset(rows, a.kp, "train", classes, True, a.p_deg)
    va_c = HWGATETrainDataset(rows, a.kp, "val", classes, False, 0.0)
    va_d = HWGATETrainDataset(rows, a.kp, "val", classes, False, 1.0)
    print(f"[hwgate] train {len(tr)}  val {len(va_c)}  classes {len(classes)}  p_deg={a.p_deg}  device={device}")
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=len(tr) > a.bs,
                    worker_init_fn=_worker_init, persistent_workers=a.workers > 0 and os.name != "nt")

    model = HWGATENet(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    if a.sched == "official":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    else:
        def factor(ep):
            if ep < a.warmup:
                return (ep + 1) / a.warmup
            return max(0.01, 0.5 * (1 + math.cos(math.pi * (ep - a.warmup) / max(1, a.epochs - a.warmup))))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    targs = {**vars(a), "arch": "hwgate", "T": 64, "gate": False, "complete": False, "film": False}
    best, hist, start, spent = -1.0, [], 0, 0.0
    last = os.path.join(a.out, "last.pt")
    if os.path.exists(last):
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["state_dict"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        best, hist, start, spent = st["best"], st["hist"], st["epoch"], st.get("minutes", 0.0)
        print(f"[hwgate] resuming after epoch {start} (best val mean so far {best:.4f})", flush=True)
    t0 = time.time()
    for ep in range(start, a.epochs):
        model.train()
        tot = n = 0
        for b in dl:
            x, y = b["x"].to(device).float(), b["y"].to(device)
            loss = smooth_ce(model(x)["logits"], y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        sched.step()
        vc, vd = accuracy(model, va_c, device, 64), accuracy(model, va_d, device, 64)
        mean = (vc + vd) / 2
        hist.append({"epoch": ep + 1, "loss": tot / max(n, 1), "val_clean": vc, "val_degraded": vd})
        flag = ""
        if mean > best:
            best, flag = mean, " *"
            torch.save({"state_dict": model.state_dict(), "args": targs, "classes": classes, "epoch": ep + 1,
                        "val": {"clean": vc, "degraded": vd, "mean": mean}}, os.path.join(a.out, "best.pt"))
        minutes = spent + (time.time() - t0) / 60
        torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "hist": hist, "epoch": ep + 1, "minutes": minutes}, last + ".tmp")
        os.replace(last + ".tmp", last)
        eta = (time.time() - t0) / (ep + 1 - start) * (a.epochs - ep - 1) / 60
        print(f"[ep {ep+1:3d}/{a.epochs}] loss={tot/max(n,1):.3f} | val clean={vc:.3f} deg={vd:.3f}{flag}"
              f" | ~{eta:.0f} min left", flush=True)
    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump({"args": targs, "train_minutes": spent + (time.time() - t0) / 60, "history": hist}, f, indent=1)
    print(f"[hwgate] done in {spent + (time.time()-t0)/60:.1f} min, best val mean acc={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
