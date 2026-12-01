"""
Phase-2 failure analysis: how does MediaPipe hand/pose extraction degrade with lighting?

For every test video and condition (compared with the same video's clean extraction):
  hand_detect_rate   fraction of frames with a detected hand (per hand slot, averaged)
  hand_lost_rate     fraction of frames where the clean video has a hand but this condition does not
  pose_detect_rate   fraction of frames with visible shoulders
  hand_error         mean hand-joint displacement vs clean (shoulder-width units), frames where both detected
  confident_but_wrong  fraction of detected hands with MediaPipe score > 0.5 but error > 0.15
                       shoulder widths (evidence for 'silent' failure; see also gate_analysis.py)
  jitter             mean hand-joint acceleration magnitude (shoulder-width units)
  light_*            mean lighting descriptor values

  python analyze_failures.py --index data/index.csv --kp data/kp --out results/failure_analysis
"""
import argparse
import os

import numpy as np
import pandas as pd

from luxhand.data import read_index
from luxhand.degrade import ALL_CONDITIONS


def shoulder_scale(pose, vis, W):
    ok = (vis[:, 1] > 0.3) & (vis[:, 2] > 0.3)
    if ok.any():
        return max(float(np.median(np.linalg.norm(pose[ok, 1, :2] - pose[ok, 2, :2], axis=1))), 0.05 * W)
    return 0.35 * W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--kp", default="data/kp")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/failure_analysis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in read_index(a.index) if r["split"] == a.split]
    recs = []
    for r in rows:
        pc = os.path.join(a.kp, "clean", f"{r['vid_id']}.npz")
        if not os.path.exists(pc):
            continue
        c = np.load(pc)
        W = float(c["size"][0])
        scale = shoulder_scale(c["pose"], c["pose_vis"], W)
        for cond in ALL_CONDITIONS:
            p = os.path.join(a.kp, cond, f"{r['vid_id']}.npz")
            if not os.path.exists(p):
                continue
            d = np.load(p)
            n = min(len(d["hands"]), len(c["hands"]))
            hs, hc = d["hand_score"][:n] > 0, c["hand_score"][:n] > 0
            both = hs & hc
            err = np.linalg.norm(d["hands"][:n, ..., :2] - c["hands"][:n, ..., :2], axis=-1).mean(-1) / scale
            h = d["hands"][:n, ..., :2] / scale
            acc = np.linalg.norm(h[2:] - 2 * h[1:-1] + h[:-2], axis=-1).mean(-1)   # (n-2, 2)
            ok3 = hs[2:] & hs[1:-1] & hs[:-2]
            sc = d["hand_score"][:n]
            conf_wrong = ((sc > 0.5) & (err > 0.15))[both].mean() if both.any() else np.nan
            recs.append(dict(
                vid=r["vid_id"], condition=cond,
                hand_detect_rate=hs.mean(),
                hand_lost_rate=(hc & ~hs).sum() / max(hc.sum(), 1),
                pose_detect_rate=((d["pose_vis"][:n, 1] > 0.3) & (d["pose_vis"][:n, 2] > 0.3)).mean(),
                hand_error=err[both].mean() if both.any() else np.nan,
                confident_but_wrong=conf_wrong,
                jitter=acc[ok3].mean() if ok3.any() else np.nan,
                **{f"light_{k}": v for k, v in zip(["mean", "std", "clip_hi", "crush_lo", "noise"],
                                                   d["light"][:n].mean(0))}))
    df = pd.DataFrame(recs)
    if df.empty:
        raise SystemExit("No keypoint files found.")
    df.to_csv(os.path.join(a.out, "per_video.csv"), index=False)
    summ = df.drop(columns=["vid"]).groupby("condition").mean().reindex(
        [c for c in ALL_CONDITIONS if c in set(df["condition"])])
    summ.to_csv(os.path.join(a.out, "summary.csv"))
    print(summ.round(3).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        for axi, col, title in zip(ax, ["hand_detect_rate", "hand_lost_rate", "hand_error"],
                                   ["Hand detection rate", "Hands lost vs clean", "Hand error (shoulder widths)"]):
            summ[col].plot.bar(ax=axi, color="#4a6fa5")
            axi.set_title(title); axi.set_xlabel(""); axi.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "failure_analysis.png"), dpi=200)
        print(f"[analysis] figure -> {a.out}/failure_analysis.png")
    except Exception as e:
        print(f"[analysis] plotting skipped: {e}")


if __name__ == "__main__":
    main()
