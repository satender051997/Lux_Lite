"""
Train LUX-Hand Lite or a baseline.

Ablation ladder (see run_day2.sh):
  A0  --p_deg 0                                   clean-only baseline (also the distillation teacher)
  A1  --p_deg 0.7                                 + paired degraded augmentation (critical control)
  A2  A1 + --gate                                 + reliability gate (unsupervised)
  A3  A2 + --gate_sup                             + privileged reliability targets from clean pairs
  A4  A3 + --complete                             + reliability-guided keypoint completion
  A5  A4 + --distill runs/A0/best.pt              + lighting-privileged distillation
  A6  A5 + --film                                 + illumination FiLM (full model)

Losses:
  CE (label smoothing) on the student view
  gate_sup : BCE(r, 1[joint present and within tau of its clean counterpart])
  complete : L1(x_comp, x_clean) on joints present in the clean view
  distill  : KL(student || clean teacher) * T^2  +  (1 - cos(emb_s, emb_t))
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from luxhand.data import read_index, load_classes, PairedTrainDataset
from luxhand.models import build_model
from luxhand.utils import set_seed, get_device, load_checkpoint, run_inference, topk_acc


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--kp", default="data/kp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="luxhand", choices=["luxhand", "lstm", "transformer", "stgcn"])
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--gate_sup", action="store_true")
    ap.add_argument("--complete", action="store_true")
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--distill", default=None, help="teacher checkpoint (clean-trained)")
    ap.add_argument("--p_deg", type=float, default=0.7)
    ap.add_argument("--p_kmask", type=float, default=None, help="default 0.3 if --complete else 0")
    ap.add_argument("--classes_file", default=None, help="train only on these classes (few-shot base set)")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--lambda_rel", type=float, default=0.5)
    ap.add_argument("--lambda_rec", type=float, default=1.0)
    ap.add_argument("--lambda_kd", type=float, default=1.0)
    ap.add_argument("--lambda_feat", type=float, default=0.5)
    ap.add_argument("--kd_T", type=float, default=4.0)
    ap.add_argument("--rel_tau", type=float, default=0.15, help="shoulder-width units")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true", help="disable mixed precision (use if you see NaN losses)")
    ap.add_argument("--allow_cpu", action="store_true", help="allow training without a GPU (slow)")
    return ap.parse_args()


def _worker_init(worker_id):
    # Module-level (not nested) so it can be pickled on Windows, where DataLoader workers are spawned.
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % (2 ** 32))


def evaluate_val(model, ds_clean, ds_deg, device, bs):
    res = {}
    for name, ds in (("clean", ds_clean), ("degraded", ds_deg)):
        dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
        logits, y, *_ = run_inference(model, dl, device)
        res[name] = topk_acc(logits, y, 1)
    res["mean"] = (res["clean"] + res["degraded"]) / 2
    return res


def main():
    a = parse()
    if a.gate_sup and not a.gate:
        raise SystemExit("--gate_sup requires --gate")
    if a.p_kmask is None:
        a.p_kmask = 0.3 if a.complete else 0.0
    set_seed(a.seed)
    device = get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # faster convolutions for fixed input sizes
    elif not a.allow_cpu:
        raise SystemExit("No CUDA GPU found by PyTorch. Run `python setup_check.py` to diagnose, "
                         "or add --allow_cpu to train slowly on the CPU.")
    os.makedirs(a.out, exist_ok=True)
    rows = read_index(a.index)
    classes = load_classes([r for r in rows if r["split"] == "train"], a.classes_file)

    tr = PairedTrainDataset(rows, a.kp, "train", classes, a.T, True, a.p_deg, a.p_kmask, a.seed)
    va_c = PairedTrainDataset(rows, a.kp, "val", classes, a.T, False, 0.0)
    va_d = PairedTrainDataset(rows, a.kp, "val", classes, a.T, False, 1.0)

    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=len(tr) > a.bs,
                    worker_init_fn=_worker_init,
                    # persistent workers can crash Python at exit on Windows (0xC0000409)
                    persistent_workers=a.workers > 0 and os.name != "nt",
                    pin_memory=device.type == "cuda")

    model = build_model(a.arch, len(classes), a.gate, a.complete, a.film, a.T).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[train] {a.arch} gate={a.gate} sup={a.gate_sup} complete={a.complete} film={a.film} "
          f"distill={bool(a.distill)} p_deg={a.p_deg} params={n_par/1e6:.2f}M device={device}")

    teacher = None
    if a.distill:
        teacher, t_classes, _ = load_checkpoint(a.distill, device)
        if t_classes != classes:
            raise SystemExit("Teacher was trained on a different class list")
        for p in teacher.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl)
    warm = a.warmup * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    use_amp = device.type == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, hist = -1.0, []
    t_start = time.time()
    for ep in range(a.epochs):
        model.train()
        tot = {"loss": 0.0, "ce": 0.0, "rel": 0.0, "rec": 0.0, "kd": 0.0, "feat": 0.0}
        n = 0
        for b in dl:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(b["x"], b["conf"], b["light"])
                ce = F.cross_entropy(out["logits"].float(), b["y"], label_smoothing=0.1)
                loss = ce
                parts = {"ce": ce.item()}
                if a.gate_sup and out["r_logit"] is not None:
                    pres_s = (b["conf"] > 0).float()
                    pres_c = (b["conf_clean"] > 0).float()
                    err = (b["x"] - b["x_clean"]).norm(dim=-1)
                    target = pres_c * (err < a.rel_tau).float()
                    rel = (F.binary_cross_entropy_with_logits(out["r_logit"].float(), target, reduction="none")
                           * pres_s).sum() / pres_s.sum().clamp(min=1)
                    loss = loss + a.lambda_rel * rel; parts["rel"] = rel.item()
                if a.complete and out["x_comp"] is not None:
                    m = (b["conf_clean"] > 0).float()[..., None]
                    rec = ((out["x_comp"].float() - b["x_clean"]).abs() * m).sum() / (m.sum() * 3).clamp(min=1)
                    loss = loss + a.lambda_rec * rec; parts["rec"] = rec.item()
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(b["x_clean"], b["conf_clean"], b["light_clean"])
                    kd = F.kl_div(F.log_softmax(out["logits"].float() / a.kd_T, -1),
                                  F.softmax(t_out["logits"].float() / a.kd_T, -1),
                                  reduction="batchmean") * a.kd_T ** 2
                    feat = (1 - F.cosine_similarity(out["emb"].float(), t_out["emb"].float(), dim=-1)).mean()
                    loss = loss + a.lambda_kd * kd + a.lambda_feat * feat
                    parts["kd"], parts["feat"] = kd.item(), feat.item()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            bs = b["y"].shape[0]; n += bs
            tot["loss"] += loss.item() * bs
            for k, v in parts.items():
                tot[k] += v * bs
        val = evaluate_val(model, va_c, va_d, device, a.bs * 2)
        rec = {"epoch": ep + 1, **{k: v / max(n, 1) for k, v in tot.items()}, **{f"val_{k}": v for k, v in val.items()}}
        hist.append(rec)
        flag = ""
        if val["mean"] > best:
            best = val["mean"]; flag = " *"
            torch.save({"state_dict": model.state_dict(), "args": vars(a), "classes": classes, "epoch": ep + 1,
                        "val": val}, os.path.join(a.out, "best.pt"))
        print(f"[ep {ep+1:3d}] loss={rec['loss']:.3f} ce={rec['ce']:.3f} rel={rec['rel']:.3f} rec={rec['rec']:.3f} "
              f"kd={rec['kd']:.3f} | val clean={val['clean']:.3f} deg={val['degraded']:.3f}{flag}", flush=True)

    torch.save({"state_dict": model.state_dict(), "args": vars(a), "classes": classes, "epoch": a.epochs},
               os.path.join(a.out, "last.pt"))
    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump({"args": vars(a), "params": n_par, "train_minutes": (time.time() - t_start) / 60,
                   "history": hist}, f, indent=1)
    print(f"[train] done in {(time.time()-t_start)/60:.1f} min, best val mean acc={best:.4f}", flush=True)
    # clean shutdown of data workers and the GPU before Python exits (avoids Windows exit crashes)
    del dl
    if device.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
