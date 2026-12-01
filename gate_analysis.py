"""
Proof figure for the 'silent failure' claim.

For every hand joint in the degraded test videos we know the truth, because the clean copy of the
same frame exists: a joint is 'accurate' if it lies within --tau shoulder widths of its clean position.
We then ask which signal predicts accuracy better:
  * MediaPipe's per-hand score (the only per-hand score the Tasks API exposes: handedness confidence)
  * the learned reliability r from the trained gate (per joint, per frame)

Reported per condition:
  auroc_mediapipe, auroc_gate   area under ROC for separating accurate from inaccurate joints (0.5 = useless)
  confident_but_wrong           fraction of detected joints with MediaPipe score > 0.5 that are inaccurate
  gate_flags_those              fraction of those confident-but-wrong joints that the gate scores r < 0.5

  python gate_analysis.py --ckpt runs/A6_s0/best.pt --out results/gate_analysis
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from luxhand.data import read_index, load_npz, sample_indices, LH, RH
from luxhand.degrade import DEGRADED_CONDITIONS
from luxhand.utils import get_device, load_checkpoint

HANDS = LH + RH


def auroc(score, label):
    pos, neg = label.sum(), (~label).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--kp", default="data/kp")
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--out", default="results/gate_analysis")
    a = ap.parse_args()
    device = get_device()
    model, classes, targs = load_checkpoint(a.ckpt, device)
    if not targs.get("gate"):
        raise SystemExit("This checkpoint has no reliability gate (train with --gate).")
    T = targs["T"]
    rows = [r for r in read_index(a.index) if r["split"] == "test" and r["label"] in set(classes)]
    os.makedirs(a.out, exist_ok=True)
    recs = []
    for cond in DEGRADED_CONDITIONS:
        S_mp, S_gate, ACC = [], [], []
        batch = []

        def flush():
            if not batch:
                return
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
            c = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
            l = torch.from_numpy(np.stack([b[2] for b in batch])).to(device)
            r = model(x, c, l)["r"].float().cpu().numpy()
            for (xd, cd, _, xc, cc), rr in zip(batch, r):
                m = (cd[:, HANDS] > 0) & (cc[:, HANDS] > 0)          # joint detected in both copies
                err = np.linalg.norm(xd[:, HANDS] - xc[:, HANDS], axis=-1)
                S_mp.append(cd[:, HANDS][m]); S_gate.append(rr[:, HANDS][m]); ACC.append(err[m] < a.tau)
            batch.clear()

        for row in rows:
            pc = os.path.join(a.kp, "clean", f"{row['vid_id']}.npz")
            pd_ = os.path.join(a.kp, cond, f"{row['vid_id']}.npz")
            if not (os.path.exists(pc) and os.path.exists(pd_)):
                continue
            xc, cc, _ = load_npz(pc)
            xd, cd, ld = load_npz(pd_)
            n = min(len(xc), len(xd))
            idx = sample_indices(n, T, False, None)
            batch.append((xd[idx], cd[idx], ld[idx], xc[idx], cc[idx]))
            if len(batch) == 64:
                flush()
        flush()
        if not ACC:
            continue
        s_mp, s_gate, acc = np.concatenate(S_mp), np.concatenate(S_gate), np.concatenate(ACC)
        cw = (s_mp > 0.5) & ~acc
        recs.append(dict(condition=cond, joints=len(acc), inaccurate_rate=float((~acc).mean()),
                         auroc_mediapipe=auroc(s_mp, acc), auroc_gate=auroc(s_gate, acc),
                         confident_but_wrong=float(cw.mean()),
                         gate_flags_those=float((s_gate[cw] < 0.5).mean()) if cw.any() else float("nan")))
        print(f"[gate] {cond:13s} AUROC mediapipe={recs[-1]['auroc_mediapipe']:.3f} "
              f"gate={recs[-1]['auroc_gate']:.3f}  confident-but-wrong={recs[-1]['confident_but_wrong']:.3f}",
              flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(a.out, "gate_vs_mediapipe.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = df.set_index("condition")[["auroc_mediapipe", "auroc_gate"]].plot.bar(figsize=(10, 4),
                                                                                color=["#999999", "#4a6fa5"])
        ax.axhline(0.5, ls="--", c="k", lw=0.8)
        ax.set_ylabel("AUROC: predicting accurate joints"); ax.set_ylim(0.3, 1.0)
        ax.legend(["MediaPipe hand score", "Learned reliability (gate)"])
        plt.xticks(rotation=45); plt.tight_layout()
        plt.savefig(os.path.join(a.out, "gate_vs_mediapipe.png"), dpi=200)
    except Exception as e:
        print(f"[gate] plot skipped: {e}")
    print(f"[gate] saved -> {a.out}")


if __name__ == "__main__":
    main()
