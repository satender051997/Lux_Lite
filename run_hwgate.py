"""
State-of-the-art check: does IAKE help HWGATE (Patra et al., 2025; 98.28% on INCLUDE in its paper)?

Trains the official HWGATE network on the official-split keypoints (3 seeds, with degradation augmentation,
and 3 seeds clean-trained as published), then evaluates every checkpoint on the plain extraction and on
every IAKE / enhancement extraction that already exists (no new keypoint extraction needed).

    python run_hwgate.py                       # everything (training ~ several hours per seed on one GPU)
    python run_hwgate.py --variants HWGATE     # only the degradation-augmented variant
    python run_hwgate.py --official            # exact official schedule: 500 epochs, batch 4
    python run_hwgate.py --long                # 600 epochs, batch 32, warm-up + one cosine decay (recommended)

--official writes to new folders (runs/HWGATEco_s*, runs/HWGATEo_s*, results/hwgate_official/), so the
earlier short-schedule runs are kept. Training resumes automatically after an interruption.

Output: results/hwgate/report.md, or results/hwgate_official/report.md with --official (upload it)
"""
import argparse
import glob
import os
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"

import numpy as np
import pandas as pd

from run_iake import mcnemar_pooled, eval_done, kp_dir, GROUPS, DEG

VARIANTS = {"HWGATEc": ("HWGATE clean-trained", "0"), "HWGATE": ("HWGATE +degraded aug", "0.7")}
METHODS = ["none", "gamma_clahe", "zerodce", "iake", "iake_safe", "iake_route"]


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    if subprocess.run([sys.executable, "-u"] + cmd).returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--variants", default="HWGATEc,HWGATE", help="clean-trained (as published) first")
    ap.add_argument("--official", action="store_true", help="500 epochs, batch 4, new folders")
    ap.add_argument("--long", action="store_true", help="600 epochs, batch 32, smooth cosine decay, new folders")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow_cpu", action="store_true", help="testing only")
    a = ap.parse_args()
    tag, sched = "", "official"
    if a.official:
        a.epochs, a.bs, tag = 500, 4, "o"
    if a.long:
        a.epochs, a.bs, tag, sched = 600, 32, "L", "cosine"
    OUT = {"o": "results/hwgate_official", "L": "results/hwgate_long"}.get(tag, "results/hwgate")
    RES = f"{OUT}/results.csv"
    os.makedirs(OUT, exist_ok=True)

    ckpts = []
    for v in a.variants.split(","):
        name, p_deg = VARIANTS[v]
        v = v + tag
        for s in a.seeds.split(","):
            out = f"runs/{v}_s{s}"
            if not os.path.exists(f"{out}/best.pt") or not os.path.exists(f"{out}/history.json"):
                run(["train_hwgate.py", "--index", a.index, "--out", out, "--seed", s, "--p_deg", p_deg,
                     "--epochs", str(a.epochs), "--bs", str(a.bs), "--workers", str(a.workers), "--sched", sched]
                    + (["--allow_cpu"] if a.allow_cpu else []))
            ckpts.append((v, name, s, f"{out}/best.pt"))

    methods = [m for m in METHODS if os.path.isdir(kp_dir(m))]
    for v, name, s, ck in ckpts:
        for m in methods:
            if not eval_done(RES, ck, kp_dir(m)):
                run(["evaluate.py", "--ckpt", ck, "--name", f"{name} | {m}", "--index", a.index,
                     "--kp", kp_dir(m), "--results", RES])

    df = pd.read_csv(RES).drop_duplicates(subset=["ckpt", "kp"], keep="last")
    df["method"] = df["name"].str.split(" | ", regex=False).str[1]
    df["model"] = df["name"].str.split(" | ", regex=False).str[0]
    rows = []
    for (model, m), d in df.groupby(["model", "method"], sort=False):
        r = {"model": model, "method": m, "seeds": len(d), "clean": d["clean_top1"].mean() * 100}
        for g, conds in list(GROUPS.items())[1:]:
            r[g] = d[[f"{c}_top1" for c in conds]].mean(axis=1).mean() * 100
        r["degraded mean"] = d["degraded_mean_top1"].mean() * 100
        r["± std (seeds)"] = d["degraded_mean_top1"].std() * 100
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab["method"] = pd.Categorical(tab["method"], METHODS, ordered=True)
    tab = tab.sort_values(["model", "method"])
    lines = ["# HWGATE (state-of-the-art recogniser) with IAKE", "",
             f"Official HWGATE network; {a.epochs} epochs, batch {a.bs}, LR schedule {sched}, gradient clipping 1.0; eye keypoints replaced by the nose "
             "(our extraction stores 7 body joints). Top-1 %, mean over seeds.", "",
             tab.round(2).to_markdown(index=False), ""]
    for other in ("none", "iake_safe"):
        lines += [f"## Significance: iake_route vs {other} (pooled degraded conditions)", "",
                  f"| Model / seed | acc {other} | acc iake_route | route-only correct | {other}-only correct | McNemar p |",
                  "|---|---|---|---|---|---|"]
        for v, name, s, ck in ckpts:
            d0 = os.path.dirname(ck)
            tag = "" if other == "none" else f"_kp_{other}"
            pa, pb = f"{d0}/preds_kp_iake_route.npz", f"{d0}/preds{tag}.npz"
            if os.path.exists(pa) and os.path.exists(pb):
                r = mcnemar_pooled(pa, pb)
                if r:
                    lines.append(f"| {v}_s{s} | {r[1]*100:.2f} | {r[0]*100:.2f} | {r[2]} | {r[3]} | {r[4]:.2e} |")
        lines.append("")
    open(f"{OUT}/report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))
    print(f"\nHWGATE COMPLETE -> {OUT}/report.md (upload this file)")


if __name__ == "__main__":
    main()
