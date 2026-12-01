"""
IAKE-learn: a learned router that replaces IAKE-route's three hand-set thresholds.

For every video (and lighting condition) the router predicts whether sending the whole video to the
full-enhancement stream will help recognition, using features available at test time from the two
keypoint streams that IAKE-route already computes:
  * lighting descriptor of the original frames (median, 10th and 90th percentile of all 5 numbers),
  * hand-detection rate of IAKE-safe and of the enhanced stream, and how often each finds a hand the
    other misses, body-pose visibility in both streams.
The training target is measured, not assumed: on the VALIDATION split only, the change in correctness
(mean over all trained recognisers) when the video is routed instead of left to IAKE-safe. A gradient-
boosted regressor predicts that gain; a video is routed when the prediction exceeds a threshold chosen by
5-fold cross-validation on validation (grouped by video) with the same criterion as IAKE-route: best
degraded accuracy with clean accuracy within --clean_tol points of IAKE-safe. The test set is used once.

Also runs the held-out test: the router is trained without one lighting type and tested on that type.

    python learned_route.py          (needs route_iake.py to have finished; ~1 hour, no extraction)

Output: results/route/learned_report.md   (upload this file)
"""
import argparse
import json
import os
import pickle
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

from luxhand.data import read_index, load_npz
from luxhand.degrade import ALL_CONDITIONS, CONDITION_TYPES, DEGRADED_CONDITIONS
from luxhand.route import mix
from luxhand.utils import get_device, load_checkpoint, run_inference
from route_iake import read_pair, ItemsDataset, find_ckpts
from run_iake import mcnemar_pooled, eval_done

OUT = "results/route"
ALWAYS = {"name": "always", "kind": "always"}
NAMES = {"lowlight": "low light", "overexpose": "over-exposure", "backlight": "backlight"}
MODEL_NAMES = {"A0": "A0 clean-trained", "A1": "A1 +degraded aug", "A6": "A6 LUX-Hand Lite (full)",
               "TRF": "Transformer", "STGCN": "ST-GCN", "HWGATE": "HWGATE (SOTA) +degraded aug",
               "HWGATEc": "HWGATE (SOTA) clean-trained",
               "HWGATEo": "HWGATE (SOTA, official schedule) +degraded aug",
               "HWGATEco": "HWGATE (SOTA, official schedule) clean-trained",
               "HWGATEL": "HWGATE (SOTA) +degraded aug", "HWGATEcL": "HWGATE (SOTA) clean-trained"}
FEATURES = [f"{s}_{q}" for s in ("mean", "std", "clip", "crush", "detail") for q in ("p10", "p50", "p90")] + \
           ["hand_safe", "hand_enh", "hand_diff", "enh_only", "safe_only", "pose_safe", "pose_enh", "pose_diff"]


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    if subprocess.run([sys.executable, "-u"] + cmd).returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def features(s, e):
    L = np.asarray(s["light"], np.float32)
    f = list(np.percentile(L, [10, 50, 90], axis=0).T.reshape(-1))
    hs = np.asarray(s["hand_score"]).max(1) > 0
    ps = np.asarray(s["pose_vis"]).mean(1)
    if e is not None and len(e["light"]) == len(L):
        he = np.asarray(e["hand_score"]).max(1) > 0
        pe = np.asarray(e["pose_vis"]).mean(1)
    else:
        he, pe = hs, ps
    f += [hs.mean(), he.mean(), he.mean() - hs.mean(), (he & ~hs).mean(), (hs & ~he).mean(),
          ps.mean(), pe.mean(), pe.mean() - ps.mean()]
    return np.array(f, np.float32)


def collect_validation(a, rows_val, ckpts, device):
    """Per (condition, video): features and per-model correctness for never-route and always-route."""
    cache = f"{OUT}/learned_val_cache.pkl"
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    keys, X, items = [], [], {"never": {}, "always": {}}
    for cond in ALL_CONDITIONS:
        for r in rows_val:
            s, e = read_pair(a.val_safe, a.val_enh, cond, r["vid_id"])
            if s is None:
                continue
            keys.append((cond, r["vid_id"], r["label"]))
            X.append(features(s, e))
            for mode in ("never", "always"):
                m = s if mode == "never" else mix(s, e, ALWAYS)[0]
                items[mode][(cond, r["vid_id"])] = load_npz(m) + (r["label"], r["vid_id"])
    if not keys:
        raise SystemExit(f"No validation extractions in {a.val_safe}: run route_iake.py first.")
    correct = {"never": [], "always": []}
    for mid, seed, p in ckpts:
        model, classes, targs = load_checkpoint(p, device)
        cls2id = {c: i for i, c in enumerate(classes)}
        for mode in ("never", "always"):
            lst = [items[mode][(c, v)] for c, v, _ in keys]
            ds = ItemsDataset(lst, cls2id, targs["T"])
            logits, y, *_ = run_inference(model, DataLoader(ds, batch_size=a.bs), device)
            # ItemsDataset keeps order and drops unknown labels: map back by position
            kept = [i for i, (c, v, lab) in enumerate(keys) if lab in cls2id]
            col = np.zeros(len(keys), bool)
            col[kept] = logits.argmax(1) == y
            correct[mode].append(col)
        print(f"[learned] scored {mid}_s{seed} on validation", flush=True)
    data = {"keys": keys, "X": np.stack(X), "never": np.stack(correct["never"]),
            "always": np.stack(correct["always"])}
    pickle.dump(data, open(cache, "wb"))
    return data


def accuracy(route, data, mask):
    acc = np.where(route[None, :], data["always"], data["never"])  # models x samples
    return acc[:, mask].mean() * 100 if mask.any() else float("nan")


def fit_router(data, train_mask, tol, seed=0):
    """Fit on train_mask samples; threshold chosen by grouped 5-fold CV on the same samples."""
    X, gain = data["X"], (data["always"].astype(float) - data["never"].astype(float)).mean(0)
    conds = np.array([k[0] for k in data["keys"]])
    vids = np.array([k[1] for k in data["keys"]])
    idx = np.where(train_mask)[0]
    oof = np.zeros(len(X))
    for tr, va in GroupKFold(5).split(idx, groups=vids[idx]):
        m = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      random_state=seed).fit(X[idx[tr]], gain[idx[tr]])
        oof[idx[va]] = m.predict(X[idx[va]])
    clean = train_mask & (conds == "clean")
    deg = train_mask & (conds != "clean")
    base_clean = accuracy(np.zeros(len(X), bool), data, clean)
    best = None
    for t in np.unique(np.r_[np.quantile(oof[idx], np.linspace(0, 1, 101)), 1e9]):
        r = oof > t
        c, d = accuracy(r, data, clean), accuracy(r, data, deg)
        if c >= base_clean - tol and (best is None or d > best[1] + 1e-9):
            best = (t, d, c, r[clean].mean() * 100)
    model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      random_state=seed).fit(X[idx], gain[idx])
    return model, best


def build(model, thr, out_root, rows_test):
    rates = {c: [] for c in ALL_CONDITIONS}
    for cond in ALL_CONDITIONS:
        os.makedirs(os.path.join(out_root, cond), exist_ok=True)
        for r in rows_test:
            s, e = read_pair("data/kp_iake_safe", "data/kp_gamma_clahe", cond, r["vid_id"])
            if s is None:
                continue
            go = bool(model.predict(features(s, e)[None])[0] > thr) and e is not None
            m, mask = mix(s, e, ALWAYS) if go else mix(s, e, {"name": "never", "kind": "never"})
            m["routed"] = mask.astype(np.int8)
            p = os.path.join(out_root, cond, f"{r['vid_id']}.npz")
            np.savez_compressed(p + ".tmp.npz", **m)
            os.replace(p + ".tmp.npz", p)
            rates[cond].append(float(go))
    return {c: np.mean(v) * 100 if v else float("nan") for c, v in rates.items()}


def evaluate_all(a, ckpts_all, kp, results):
    for mid, seed, p in ckpts_all:
        if not eval_done(results, p, kp):
            run(["evaluate.py", "--ckpt", p, "--name", f"{MODEL_NAMES.get(mid, mid)} | {os.path.basename(kp)}",
                 "--index", a.index, "--kp", kp, "--results", results])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--models", default="A0,A1,A6,TRF,STGCN", help="recognisers whose validation results train the router")
    ap.add_argument("--eval_models", default="A0,A1,A6,TRF,STGCN,HWGATEcL,HWGATEL", help="recognisers evaluated on test")
    ap.add_argument("--runs_root", default="runs")
    ap.add_argument("--val_safe", default="data/kpval_iake_safe")
    ap.add_argument("--val_enh", default="data/kpval_gamma_clahe")
    ap.add_argument("--clean_tol", type=float, default=0.3)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows = read_index(a.index)
    device = get_device()
    ckpts = find_ckpts(a.models.split(","), a.runs_root)
    ckpts_all = find_ckpts(a.eval_models.split(","), a.runs_root)
    data = collect_validation(a, [r for r in rows if r["split"] == "val"], ckpts, device)
    conds = np.array([k[0] for k in data["keys"]])
    rows_test = [r for r in rows if r["split"] == "test"]
    RES = f"{OUT}/learned_results.csv"

    # 1. router trained on all validation conditions
    model, best = fit_router(data, np.ones(len(conds), bool), a.clean_tol)
    rates = build(model, best[0], "data/kp_iake_learn", rows_test)
    pickle.dump({"model": model, "threshold": best[0], "features": FEATURES}, open(f"{OUT}/learned_router.pkl", "wb"))
    evaluate_all(a, ckpts_all, "data/kp_iake_learn", RES)
    for kp in ("data/kp", "data/kp_iake_safe", "data/kp_iake_route"):
        evaluate_all(a, ckpts_all, kp, RES)

    # 2. held-out lighting types
    ho = {}
    for t in CONDITION_TYPES:
        m_t, b_t = fit_router(data, ~np.char.startswith(conds.astype(str), t), a.clean_tol)
        kp = f"data/kp_learn_ho_{t}"
        ho[t] = (b_t, build(m_t, b_t[0], kp, rows_test))
        evaluate_all(a, ckpts_all, kp, RES)

    # 3. report
    df = pd.read_csv(RES).drop_duplicates(subset=["ckpt", "kp"], keep="last")
    df["model"] = df["name"].str.split(" | ", regex=False).str[0]
    df["kpn"] = df["kp"].map(lambda k: os.path.basename(os.path.normpath(str(k))))
    show = {"kp": "none", "kp_iake_safe": "IAKE-safe", "kp_iake_route": "IAKE-route (rule)", "kp_iake_learn": "IAKE-learn"}
    lines = ["# IAKE-learn: learned router", "",
             f"Validation (cross-validated): degraded {best[1]:.2f}%, clean {best[2]:.2f}% "
             f"(IAKE-safe clean within {a.clean_tol} points), clean videos routed {best[3]:.1f}%. Threshold {best[0]:.4f}.", "",
             "## Test accuracy (%), mean over seeds", "",
             "| model | front end | seeds | clean | low light | over-exposure | backlight | degraded |", "|---|---|---|---|---|---|---|---|"]
    for mname in dict.fromkeys(df["model"]):
        for kpn, label in show.items():
            d = df[(df["model"] == mname) & (df["kpn"] == kpn)]
            if not len(d):
                continue
            g = [d[[f"{c}_top1" for c in DEGRADED_CONDITIONS if c.startswith(t)]].mean(axis=1).mean() * 100
                 for t in CONDITION_TYPES]
            lines.append(f"| {mname} | {label} | {len(d)} | {d['clean_top1'].mean()*100:.2f} | "
                         + " | ".join(f"{v:.2f}" for v in g) + f" | {d['degraded_mean_top1'].mean()*100:.2f} |")
    lines += ["", "## Test videos routed to full enhancement (%)", "", "| condition | IAKE-learn |", "|---|---|"]
    lines += [f"| {c} | {v:.1f} |" for c, v in rates.items()]
    for other, tag in (("none", ""), ("IAKE-route (rule)", "_kp_iake_route"), ("IAKE-safe", "_kp_iake_safe")):
        lines += ["", f"## Significance: IAKE-learn vs {other} (pooled degraded conditions)", "",
                  f"| Model / seed | acc {other} | acc IAKE-learn | learn-only correct | other-only correct | McNemar p |",
                  "|---|---|---|---|---|---|"]
        for mid, seed, p in ckpts_all:
            d0 = os.path.dirname(p)
            pa, pb = f"{d0}/preds_kp_iake_learn.npz", f"{d0}/preds{tag}.npz"
            if os.path.exists(pa) and os.path.exists(pb):
                r = mcnemar_pooled(pa, pb)
                if r:
                    lines.append(f"| {mid}_s{seed} | {r[1]*100:.2f} | {r[0]*100:.2f} | {r[2]} | {r[3]} | {r[4]:.2e} |")
    lines += ["", "## Held-out lighting type: router trained without it, tested on it", "",
              "| held-out type | routed % on that type (test) | clean routed % (test) |", "|---|---|---|"]
    for t, (b_t, r_t) in ho.items():
        tr = np.mean([v for c, v in r_t.items() if c.startswith(t)])
        lines.append(f"| {NAMES[t]} | {tr:.1f} | {r_t['clean']:.1f} |")
    lines += ["", "| model | held-out type | none | IAKE-safe | IAKE-learn (all types) | IAKE-learn (type held out) |",
              "|---|---|---|---|---|---|"]
    for mname in dict.fromkeys(df["model"]):
        for t in CONDITION_TYPES:
            cols = [f"{c}_top1" for c in DEGRADED_CONDITIONS if c.startswith(t)]
            vals = []
            for kpn in ("kp", "kp_iake_safe", "kp_iake_learn", f"kp_learn_ho_{t}"):
                d = df[(df["model"] == mname) & (df["kpn"] == kpn)]
                vals.append(f"{d[cols].mean(axis=1).mean()*100:.2f}" if len(d) else "n/a")
            lines.append(f"| {mname} | {NAMES[t]} | " + " | ".join(vals) + " |")
    open(f"{OUT}/learned_report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines[:20]))
    print(f"\nLEARNED ROUTER COMPLETE -> {OUT}/learned_report.md (upload this file)")


if __name__ == "__main__":
    main()
