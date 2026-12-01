"""
DAY 3 — Illumination-Adaptive Keypoint Extraction (IAKE) experiments.

Uses the models you ALREADY trained in Day 2 (no retraining needed):
  1. re-extract the TEST videos with IAKE and with fixed enhancement baselines
  2. failure analysis per extraction method (how many hands are recovered?)
  3. evaluate the trained recognizers on every extraction
  4. build results/iake/report.md: detection table, accuracy table, gains, McNemar tests

    python run_iake.py                          # IAKE + gamma_clahe + retinex baselines, all valid seeds
    python run_iake.py --methods iake           # only IAKE (fastest)
    python run_iake.py --methods iake_safe      # revised IAKE (identity-first, hands-only fallback)
    python run_iake.py --methods iake,gamma_clahe,iake_safe,iake_route,zerodce   # + Zero-DCE++ baseline
    python run_iake.py --train_iake             # ALSO re-extract train/val with IAKE and retrain A1 + Transformer
    python run_iake.py --quick                  # tiny test (uses data/index_limited.csv if present)

Resumable: extraction skips finished files, evaluation skips finished checkpoints.
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"  # child scripts print UTF-8 on Windows too

import numpy as np
import pandas as pd

OUT = "results/iake"
MODELS = {"A0": "A0 clean-trained", "A1": "A1 +degraded aug", "A6": "A6 LUX-Hand Lite (full)",
          "TRF": "Transformer", "STGCN": "ST-GCN", "LSTM": "BiLSTM",
          "HWGATE": "HWGATE (SOTA) +degraded aug", "HWGATEc": "HWGATE (SOTA) clean-trained"}
GROUPS = {"clean": ["clean"],
          "low light": ["lowlight_1", "lowlight_2", "lowlight_3"],
          "over-exposure": ["overexpose_1", "overexpose_2", "overexpose_3"],
          "backlight": ["backlight_1", "backlight_2", "backlight_3"]}
DEG = GROUPS["low light"] + GROUPS["over-exposure"] + GROUPS["backlight"]


def run(cmd, check=True):
    print("\n>>> " + " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable, "-u"] + cmd)
    if check and r.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")
    return r.returncode


def kp_dir(method):
    return "data/kp" if method == "none" else f"data/kp_{method}"


def eval_done(path, ckpt, kp):
    if not os.path.exists(path):
        return False
    mt = str(int(os.path.getmtime(ckpt)))
    with open(path) as f:
        return any(r.get("ckpt") == ckpt and r.get("kp") == kp and r.get("ckpt_mtime") == mt
                   for r in csv.DictReader(f))


def mcnemar_pooled(pa, pb):
    """pooled McNemar over all degraded conditions between two preds files of the same model."""
    from scipy.stats import binomtest
    A, B = np.load(pa, allow_pickle=True), np.load(pb, allow_pickle=True)
    ca, cb = [], []
    for c in DEG:
        if f"{c}__pred" not in A or f"{c}__pred" not in B:
            continue
        oa, ob = np.argsort(A[f"{c}__vid"]), np.argsort(B[f"{c}__vid"])
        if not (A[f"{c}__vid"][oa] == B[f"{c}__vid"][ob]).all():
            continue
        ca.append(A[f"{c}__pred"][oa] == A[f"{c}__y"][oa]); cb.append(B[f"{c}__pred"][ob] == B[f"{c}__y"][ob])
    if not ca:
        return None
    ca, cb = np.concatenate(ca), np.concatenate(cb)
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return ca.mean(), cb.mean(), b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def report(methods, index):
    lines = ["# IAKE results", ""]
    # ---- detection
    rows = []
    for m in ["none"] + methods:
        p = f"{OUT}/failure_{m}/summary.csv"
        if os.path.exists(p):
            s = pd.read_csv(p, index_col=0)["hand_detect_rate"].rename(m)
            rows.append(s)
    if rows:
        det = pd.concat(rows, axis=1) * 100
        lines += ["## Hand detection rate (%) on the test set", "", det.round(1).to_markdown(), ""]
        lines += ["Recovered hands vs no enhancement (percentage points):", "",
                  det.sub(det["none"], axis=0).drop(columns="none").round(1).to_markdown(), ""]
    # ---- accuracy
    rp = f"{OUT}/results.csv"
    if os.path.exists(rp):
        df = pd.read_csv(rp).drop_duplicates(subset=["ckpt", "kp"], keep="last")
        df["model"] = df["name"].str.split(" \\| ").str[0]
        df["method"] = df["name"].str.split(" \\| ").str[1]
        out = []
        for (model, method), d in df.groupby(["model", "method"], sort=False):
            r = {"model": model, "method": method, "seeds": len(d)}
            for gname, conds in GROUPS.items():
                cols = [f"{c}_top1" for c in conds if f"{c}_top1" in d]
                r[gname] = d[cols].mean(axis=1).mean() * 100
            r["degraded mean"] = d[[f"{c}_top1" for c in DEG if f"{c}_top1" in d]].mean(axis=1).mean() * 100
            r["± std (seeds)"] = d[[f"{c}_top1" for c in DEG if f"{c}_top1" in d]].mean(axis=1).std(ddof=0) * 100
            out.append(r)
        acc = pd.DataFrame(out)
        lines += ["## Recognition accuracy (top-1 %, mean over seeds)", "", acc.round(2).to_markdown(index=False), ""]
        per = df.groupby(["model", "method"], sort=False)[[f"{c}_top1" for c in ["clean"] + DEG if f"{c}_top1" in df]].mean() * 100
        per.columns = [c.replace("_top1", "") for c in per.columns]
        lines += ["## Per-condition accuracy (%)", "", per.round(2).to_markdown(), ""]
        # ---- significance: same model, each method vs none, per seed
        for m in methods:
            lines += [f"## Significance: {m} vs no enhancement (same trained model, pooled degraded conditions)", "",
                      f"| Model / seed | acc none | acc {m} | {m}-only correct | none-only correct | McNemar p |",
                      "|---|---|---|---|---|---|"]
            for ck in sorted(df["ckpt"].unique()):
                d0 = os.path.dirname(ck)
                pa, pb = os.path.join(d0, f"preds_kp_{m}.npz"), os.path.join(d0, "preds.npz")
                if os.path.exists(pa) and os.path.exists(pb):
                    r = mcnemar_pooled(pa, pb)
                    if r:
                        lines.append(f"| {os.path.basename(d0)} | {r[1]*100:.2f} | {r[0]*100:.2f} | {r[2]} | {r[3]} | {r[4]:.2e} |")
            lines.append("")
        lines.append("")
    txt = "\n".join(lines)
    open(f"{OUT}/report.md", "w", encoding="utf-8").write(txt + "\n")
    print("\n" + txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--methods", default="iake,gamma_clahe,retinex",
                    help="extraction methods to compare with 'none' (iake and/or fixed operators)")
    ap.add_argument("--models", default="A0,A1,A6,TRF,STGCN")
    ap.add_argument("--seeds", default="", help="default: every seed with a trained run")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--splits", default="test", help="splits to re-extract (test, or test,val)")
    ap.add_argument("--skip_extract", action="store_true")
    ap.add_argument("--train_iake", action="store_true", help="also train A1 + Transformer on IAKE keypoints")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="extraction without MediaPipe (plumbing test)")
    a = ap.parse_args()
    global OUT
    if a.quick:
        OUT = "results_quick/iake"
        if os.path.exists("data/index_limited.csv"):
            a.index = "data/index_limited.csv"
        a.epochs = 2
    os.makedirs(OUT, exist_ok=True)
    methods = [m for m in a.methods.split(",") if m]

    # 1. extraction (test split; all 10 conditions)
    if not a.skip_extract:
        for m in methods:
            if m == "iake_route":      # built from iake_safe + gamma_clahe by route_iake.py, not extracted
                continue
            cmd = ["scripts/extract.py", "--index", a.index, "--out", kp_dir(m), "--workers", str(a.workers),
                   "--splits", a.splits, "--enhance", m]
            if a.dry_run:
                cmd.append("--dry_run")
            run(cmd)
        if a.train_iake:
            cmd = ["scripts/extract.py", "--index", a.index, "--out", kp_dir("iake"), "--workers", str(a.workers),
                   "--splits", "train,val", "--enhance", "iake"]
            if a.dry_run:
                cmd.append("--dry_run")
            run(cmd)

    # 2. failure analysis per extraction
    for m in ["none"] + methods:
        if os.path.isdir(kp_dir(m)):
            run(["analyze_failures.py", "--index", a.index, "--kp", kp_dir(m), "--out", f"{OUT}/failure_{m}"])

    # 3. evaluate existing models on every extraction
    runs_root = "runs_quick" if a.quick else "runs"
    seeds = [s for s in a.seeds.split(",") if s]
    ckpts = []
    for mid in a.models.split(","):
        for p in sorted(glob.glob(f"{runs_root}/{mid}_s*/best.pt")):
            s = re.search(r"_s(\d+)", p).group(1)
            if not seeds or s in seeds:
                ckpts.append((mid, p))
    if a.train_iake:
        for mid, arch in (("A1", None), ("TRF", "transformer")):
            for p in sorted(glob.glob(f"{runs_root}/{mid}_s*/best.pt")):
                s = re.search(r"_s(\d+)", p).group(1)
                if seeds and s not in seeds:
                    continue
                out = f"{runs_root}/{mid}IAKE_s{s}"
                if not os.path.exists(f"{out}/best.pt"):
                    cmd = ["train.py", "--index", a.index, "--kp", kp_dir("iake"), "--out", out, "--seed", s,
                           "--p_deg", "0.7", "--epochs", str(a.epochs), "--bs", str(a.bs)]
                    if arch:
                        cmd += ["--arch", arch]
                    if a.quick:
                        cmd.append("--allow_cpu")
                    run(cmd)
                ckpts.append((mid + "-IAKEtrained", f"{out}/best.pt"))
    if not ckpts:
        raise SystemExit(f"No trained checkpoints found in {runs_root}/ — run run_day2.py first.")
    for mid, ck in ckpts:
        name = MODELS.get(mid, mid)
        for m in (["iake"] if mid.endswith("IAKEtrained") else ["none"] + methods):
            kp = kp_dir(m)
            if not os.path.isdir(kp) or eval_done(f"{OUT}/results.csv", ck, kp):
                continue
            run(["evaluate.py", "--ckpt", ck, "--name", f"{name} | {m}", "--index", a.index, "--kp", kp,
                 "--results", f"{OUT}/results.csv"])

    # 4. report
    report(methods, a.index)
    print(f"\nDAY 3 COMPLETE -> {OUT}/report.md")


if __name__ == "__main__":
    main()
