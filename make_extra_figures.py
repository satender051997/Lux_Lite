"""
Extra result figures for the paper, made from files your earlier runs already saved. No training and no
keypoint extraction: about 10 to 30 minutes on a GPU (only the ROC figures run the models again).

    python make_extra_figures.py --include_root "C:/Users/Satender Singh/Downloads/Saty/dataset"

(--include_root is only needed for the example-frames figure; leave it out to skip that figure.)

Writes to results/extra_figures/  (PDF for the paper, PNG to look at, CSV of every plotted number):
  S1_training_curves      validation accuracy and training loss per epoch (A1, Transformer, ST-GCN, HWGATE)
  S2_accuracy_severity    accuracy vs severity per lighting type, per front end
  S3_confusion_category   15 x 15 sign-category confusion matrices: clean, backlight 2 plain, backlight 2 IAKE-learn
  S4_confusion_full       full 262 x 262 confusion matrix on clean test video, ordered by category
  S5_roc_topk             one-vs-rest ROC (micro-average) and top-k accuracy, plain vs IAKE-learn
  S6_roc_gate             ROC of joint reliability: learned gate vs MediaPipe's hand score
  S7_examples             example frames under each lighting, with plain and IAKE-learn keypoints
  summary.txt             AUC values and the files that were made or skipped

Upload the whole results/extra_figures folder (zip it) when it finishes.
"""
import argparse
import csv
import glob
import os
import re
import sys
import traceback

import numpy as np

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "results/extra_figures"
SUMMARY = []
plt.rcParams.update({"font.family": ["Times New Roman", "Liberation Serif", "DejaVu Serif"], "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8a8a85", "axes.linewidth": 0.6,
                     "xtick.color": "#4a4a46", "ytick.color": "#4a4a46", "pdf.fonttype": 42,
                     "legend.frameon": False})
INK, INK2, GRID = "#1f1f1d", "#5d5d58", "#e6e6e1"
FE = {"kp": ("None (plain)", "#8a8a85"), "kp_gamma_clahe": ("γ + CLAHE", "#2a78d6"),
      "kp_zerodce": ("Zero-DCE++", "#eb6834"), "kp_iake": ("IAKE v1", "#1baf7a"),
      "kp_iake_safe": ("IAKE-safe", "#eda100"), "kp_iake_route": ("IAKE-route", "#e87ba4"),
      "kp_iake_learn": ("IAKE-learn", "#6250d6")}
AUG = ["A1", "A6", "TRF", "STGCN", "HWGATEL"]
NAMES = {"A0": "A0", "A1": "A1", "A6": "A6", "TRF": "Transformer", "STGCN": "ST-GCN",
         "HWGATEcL": "HWGATE (clean-trained)", "HWGATEL": "HWGATE (+ deg. aug.)"}
CATS = ["Adjectives", "Animals", "Clothes", "Colours", "Days and Time", "Electronics", "Greetings", "Home",
        "Jobs", "Means of Transportation", "People", "Places", "Pronouns", "Seasons", "Society"]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)
    SUMMARY.append(f"[made] {name}")
    print(f"[made] {name}", flush=True)


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def run_dirs(mid):
    return sorted(d for d in glob.glob(f"runs/{mid}_s*") if re.search(rf"[\\/]{mid}_s\d+$", d))


def category_of(path):
    norm = lambda s: re.sub(r"[^a-z]", "", s.lower())
    keys = {norm(c): c for c in CATS}
    keys["colors"] = "Colours"
    for part in re.split(r"[\\/]", path):
        p = norm(part)
        for k, c in keys.items():
            if p.startswith(k):
                return c
    return "Other"


# ------------------------------------------------------------------ S1
def fig_training():
    import json
    show = ["A1", "TRF", "STGCN", "HWGATEcL"]
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.6), sharex="col")
    rows, any_ = [], False
    for k, mid in enumerate(show):
        H = [json.load(open(os.path.join(d, "history.json"))) for d in run_dirs(mid)
             if os.path.exists(os.path.join(d, "history.json"))]
        if not H:
            axes[0, k].set_visible(False); axes[1, k].set_visible(False); continue
        any_ = True
        n = min(len(h["history"]) for h in H)
        ep = np.arange(1, n + 1)
        get = lambda key: np.array([[e.get(key, np.nan) for e in h["history"][:n]] for h in H], float)
        vc, vd, ls = get("val_clean") * 100, get("val_degraded") * 100, get("loss")
        for arr_, col, lab in ((vc, "#2a78d6", "validation, clean"), (vd, "#eb6834", "validation, bad light")):
            m, s = np.nanmean(arr_, 0), np.nanstd(arr_, 0)
            axes[0, k].plot(ep, m, color=col, lw=1.2, label=lab)
            axes[0, k].fill_between(ep, m - s, m + s, color=col, alpha=0.18, lw=0)
        m, s = np.nanmean(ls, 0), np.nanstd(ls, 0)
        axes[1, k].plot(ep, m, color="#3d3d3a", lw=1.1)
        axes[1, k].fill_between(ep, m - s, m + s, color="#3d3d3a", alpha=0.15, lw=0)
        axes[0, k].set_title(f"{NAMES[mid]}  ({len(H)} seed{'s' if len(H) > 1 else ''})", fontsize=7.4, weight="bold")
        axes[1, k].set_xlabel("Epoch")
        for a in axes[:, k]:
            a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
        for i in range(n):
            rows.append([mid, i + 1, np.nanmean(vc[:, i]), np.nanmean(vd[:, i]), np.nanmean(ls[:, i])])
    if not any_:
        raise RuntimeError("no runs/*/history.json found")
    axes[0, 0].set_ylabel("Top-1 accuracy (%)"); axes[1, 0].set_ylabel("Training loss")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "S1_training_curves")
    write_csv("S1_training_curves", ["model", "epoch", "val_clean_pct", "val_degraded_pct", "train_loss"], rows)


# ------------------------------------------------------------------ results tables
def load_results():
    import pandas as pd
    frames = []
    for p in glob.glob("results/**/*.csv", recursive=True):
        if "extra_figures" in p:
            continue
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if {"ckpt", "kp", "clean_top1"} <= set(d.columns):
            frames.append(d)
    if not frames:
        raise RuntimeError("no result CSV files with ckpt/kp/clean_top1 columns under results/")
    d = pd.concat(frames, ignore_index=True)
    d["kpn"] = d["kp"].map(lambda k: os.path.basename(os.path.normpath(str(k))))
    d["mid"] = d["ckpt"].map(lambda c: (re.search(r"([A-Za-z0-9]+)_s(\d+)[\\/]best\.pt", str(c)) or [None, None])[1])
    d = d.dropna(subset=["mid"])
    d["ck"] = d["ckpt"].map(lambda c: os.path.normpath(str(c)))
    return d.drop_duplicates(subset=["ck", "kpn"], keep="last")


# ------------------------------------------------------------------ S2
def fig_severity():
    d = load_results()
    d = d[d["mid"].isin(AUG)]
    types = [("lowlight", "Low light"), ("overexpose", "Over-exposure"), ("backlight", "Backlight")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
    rows = []
    base = set(d[d["kpn"] == "kp"]["mid"])
    if not base:
        raise RuntimeError("no plain-pipeline results for the augmentation-trained recognisers")
    for k, (t, tn) in enumerate(types):
        ax = axes[k]
        for kpn, (lab, col) in FE.items():
            s = d[(d["kpn"] == kpn) & d["mid"].isin(base)]
            if s.empty or set(s["mid"]) != base:
                continue
            cols = ["clean_top1"] + [f"{t}_{i}_top1" for i in (1, 2, 3)]
            if not all(c in s.columns for c in cols):
                continue
            y = [s.groupby("mid")[c].mean().mean() * 100 for c in cols]
            ax.plot([0, 1, 2, 3], y, marker="o", ms=3.2, color=col, lw=1.8 if kpn in ("kp", "kp_iake_learn") else 1.1,
                    ls="--" if kpn == "kp" else "-", label=lab)
            rows.append([tn, lab] + [round(v, 2) for v in y])
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["clean", "1", "2", "3"]); ax.set_xlabel("Severity")
        ax.set_title(tn, fontsize=8, weight="bold"); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    if not rows:
        raise RuntimeError("no front end has results for all five augmentation-trained recognisers")
    axes[0].set_ylabel(f"Top-1 accuracy (%), mean of {len(base)} recognisers")
    SUMMARY.append("S2 recognisers: " + ", ".join(sorted(base)))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, fontsize=6.6, bbox_to_anchor=(0.5, 1.1), handlelength=1.5)
    save(fig, "S2_accuracy_severity")
    write_csv("S2_accuracy_severity", ["lighting", "front_end", "clean", "sev1", "sev2", "sev3"], rows)


# ------------------------------------------------------------------ S3 / S4
def load_preds(run, kpn):
    import torch
    tag = "" if kpn == "kp" else "_" + kpn
    p = os.path.join(run, f"preds{tag}.npz")
    if not os.path.exists(p):
        raise RuntimeError(f"{p} not found")
    z = np.load(p)
    classes = torch.load(os.path.join(run, "best.pt"), map_location="cpu", weights_only=False)["classes"]
    return z, classes


def fig_confusion(index):
    from luxhand.data import read_index
    rows = read_index(index)
    lab2cat = {}
    for r in rows:
        lab2cat.setdefault(r["label"], category_of(r["path"]))
    run = (run_dirs("STGCN") or [None])[0]
    if run is None:
        raise RuntimeError("runs/STGCN_s* not found")
    zp, classes = load_preds(run, "kp")
    zl, _ = load_preds(run, "kp_iake_learn")
    cats = [c for c in CATS if c in set(lab2cat.values())] + (["Other"] if "Other" in lab2cat.values() else [])
    ci = {c: i for i, c in enumerate(cats)}
    cid = np.array([ci[lab2cat.get(c, "Other")] if lab2cat.get(c, "Other") in ci else len(cats) - 1 for c in classes])
    panels = [("Clean, plain pipeline", zp, "clean"), ("Backlight 2, plain pipeline", zp, "backlight_2"),
              ("Backlight 2, IAKE-learn", zl, "backlight_2")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.9))
    out = []
    for k, (title, z, cond) in enumerate(panels):
        y, p = z[f"{cond}__y"], z[f"{cond}__pred"]
        M = np.zeros((len(cats), len(cats)))
        for a, b in zip(cid[y], cid[p]):
            M[a, b] += 1
        M = M / np.maximum(M.sum(1, keepdims=True), 1) * 100
        ax = axes[k]
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(f"{title}\nsign accuracy {np.mean(y == p) * 100:.1f}%", fontsize=7.2)
        ax.set_xticks(range(len(cats))); ax.set_yticks(range(len(cats)))
        short = [c.split()[0] for c in cats]
        ax.set_xticklabels(short, rotation=90, fontsize=5.4)
        ax.set_yticklabels(short if k == 0 else [], fontsize=5.4)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        out += [[title, cats[i], cats[j], round(M[i, j], 2)] for i in range(len(cats)) for j in range(len(cats))]
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01); cb.set_label("% of true category", fontsize=6.6)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6)
    fig.text(0.5, -0.02, "Predicted category (columns) for each true category (rows); ST-GCN, seed 0",
             ha="center", fontsize=6.6, color=INK2)
    save(fig, "S3_confusion_category")
    write_csv("S3_confusion_category", ["panel", "true", "predicted", "percent"], out)

    # full matrix, clean
    order = np.argsort(cid * 10000 + np.arange(len(classes)))
    pos = np.empty_like(order); pos[order] = np.arange(len(order))
    y, p = zp["clean__y"], zp["clean__pred"]
    F = np.zeros((len(classes), len(classes)))
    for a, b in zip(pos[y], pos[p]):
        F[a, b] += 1
    F = F / np.maximum(F.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(F, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    bounds = np.cumsum(np.bincount(cid, minlength=len(cats)))
    for b in bounds[:-1]:
        ax.axhline(b - 0.5, color="#c9c9c3", lw=0.4); ax.axvline(b - 0.5, color="#c9c9c3", lw=0.4)
    mids = (np.concatenate([[0], bounds[:-1]]) + bounds) / 2
    ax.set_xticks(mids); ax.set_xticklabels([c.split()[0] for c in cats], rotation=90, fontsize=5.6)
    ax.set_yticks(mids); ax.set_yticklabels([c.split()[0] for c in cats], fontsize=5.6)
    ax.tick_params(length=0)
    ax.set_title(f"All {len(classes)} signs, clean test video (ST-GCN, seed 0)", fontsize=7.4)
    save(fig, "S4_confusion_full")
    conf = [(classes[order[i]], classes[order[j]], F[i, j]) for i in range(len(classes)) for j in range(len(classes))
            if i != j and F[i, j] > 0]
    conf.sort(key=lambda t: -t[2])
    write_csv("S4_most_confused_pairs", ["true_sign", "predicted_sign", "share_of_true"],
              [[a, b, round(c, 3)] for a, b, c in conf[:30]])


# ------------------------------------------------------------------ S5
def fig_roc(index):
    import torch
    from torch.utils.data import DataLoader
    from sklearn.metrics import roc_curve, auc
    from luxhand.data import read_index, EvalDataset
    from luxhand.degrade import DEGRADED_CONDITIONS
    from luxhand.utils import get_device, load_checkpoint, run_inference
    run = (run_dirs("STGCN") or [None])[0]
    if run is None:
        raise RuntimeError("runs/STGCN_s* not found")
    device = get_device()
    model, classes, targs = load_checkpoint(os.path.join(run, "best.pt"), device)
    rows = read_index(index)

    def probs(kp, conds):
        P, Y = [], []
        for c in conds:
            ds = EvalDataset(rows, kp, "test", c, classes, targs["T"], verbose=False)
            if len(ds) == 0:
                continue
            lg, y, *_ = run_inference(model, DataLoader(ds, batch_size=128), device)
            P.append(torch.softmax(torch.from_numpy(lg), 1).numpy()); Y.append(y)
        if not P:
            raise RuntimeError(f"no test keypoints in {kp}")
        return np.concatenate(P), np.concatenate(Y)

    sets = [("Clean, plain", "data/kp", ["clean"], "#2a78d6", "-"),
            ("Bad light, plain", "data/kp", DEGRADED_CONDITIONS, "#8a8a85", "--"),
            ("Bad light, IAKE-learn", "data/kp_iake_learn", DEGRADED_CONDITIONS, "#6250d6", "-")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 3.3))
    ins = a1.inset_axes([0.42, 0.10, 0.54, 0.52])
    rows_out = []
    for name, kp, conds, col, ls in sets:
        if not os.path.isdir(kp):
            continue
        P, Y = probs(kp, conds)
        onehot = np.zeros_like(P, dtype=bool); onehot[np.arange(len(Y)), Y] = True
        fpr, tpr, _ = roc_curve(onehot.ravel(), P.ravel())
        A = auc(fpr, tpr)
        for a in (a1, ins):
            a.plot(fpr, tpr, color=col, ls=ls, lw=1.4, label=f"{name} (AUC {A:.3f})")
        ranks = (P > P[np.arange(len(Y)), Y][:, None]).sum(1)
        ks = np.arange(1, 11)
        topk = [(ranks < k).mean() * 100 for k in ks]
        a2.plot(ks, topk, color=col, ls=ls, lw=1.4, marker="o", ms=3, label=name)
        rows_out.append([name, round(A, 4)] + [round(v, 2) for v in topk])
        SUMMARY.append(f"micro-average AUC, {name}: {A:.4f}; top-1 {topk[0]:.2f}%, top-5 {topk[4]:.2f}%")
    a1.plot([0, 1], [0, 1], color="#c9c9c3", lw=0.7)
    a1.set_xlabel("False positive rate"); a1.set_ylabel("True positive rate")
    a1.set_title("One-vs-rest ROC, micro-average (ST-GCN)", fontsize=7.6, weight="bold")
    a1.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    ins.set_xlim(0, 0.05); ins.set_ylim(0.5, 1.0); ins.tick_params(labelsize=5.5); ins.set_title("FPR ≤ 0.05", fontsize=5.8)
    a2.set_xlabel("k"); a2.set_ylabel("Top-k accuracy (%)"); a2.set_xticks(range(1, 11))
    a2.set_title("Top-k accuracy (ST-GCN)", fontsize=7.6, weight="bold")
    a2.legend(fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    a2.yaxis.grid(True, color=GRID, lw=0.6); a2.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "S5_roc_topk")
    write_csv("S5_roc_topk", ["set", "micro_auc"] + [f"top{k}" for k in range(1, 11)], rows_out)


# ------------------------------------------------------------------ S6
def fig_gate_roc(index):
    import torch
    from sklearn.metrics import roc_curve, auc
    from luxhand.data import read_index, load_npz, sample_indices, LH, RH
    from luxhand.degrade import DEGRADED_CONDITIONS
    from luxhand.utils import get_device, load_checkpoint
    run = (run_dirs("A6") or [None])[0]
    if run is None:
        raise RuntimeError("runs/A6_s* not found")
    device = get_device()
    model, classes, targs = load_checkpoint(os.path.join(run, "best.pt"), device)
    if not targs.get("gate"):
        raise RuntimeError("A6 checkpoint has no gate")
    hands, T = LH + RH, targs["T"]
    rows = [r for r in read_index(index) if r["split"] == "test" and r["label"] in set(classes)]
    S_mp, S_g, ACC = [], [], []
    with torch.no_grad():
        for cond in DEGRADED_CONDITIONS:
            batch = []
            for r in rows + [None]:
                if r is not None:
                    pc, pd_ = (os.path.join("data/kp", c, f"{r['vid_id']}.npz") for c in ("clean", cond))
                    if os.path.exists(pc) and os.path.exists(pd_):
                        xc, cc, _ = load_npz(pc); xd, cd, ld = load_npz(pd_)
                        idx = sample_indices(min(len(xc), len(xd)), T, False, None)
                        batch.append((xd[idx], cd[idx], ld[idx], xc[idx], cc[idx]))
                if batch and (len(batch) == 64 or r is None):
                    t = lambda i: torch.from_numpy(np.stack([b[i] for b in batch])).to(device)
                    rr = model(t(0), t(1), t(2))["r"].float().cpu().numpy()
                    for (xd, cd, _, xc, cc), g in zip(batch, rr):
                        m = (cd[:, hands] > 0) & (cc[:, hands] > 0)
                        err = np.linalg.norm(xd[:, hands] - xc[:, hands], axis=-1)
                        S_mp.append(cd[:, hands][m]); S_g.append(g[:, hands][m]); ACC.append(err[m] < 0.15)
                    batch = []
    s_mp, s_g, acc = map(np.concatenate, (S_mp, S_g, ACC))
    rng = np.random.default_rng(0)
    if len(acc) > 600000:
        keep = rng.choice(len(acc), 600000, replace=False); s_mp, s_g, acc = s_mp[keep], s_g[keep], acc[keep]
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    out = []
    for name, s, col in (("Learned reliability (gate)", s_g, "#6250d6"), ("MediaPipe hand score", s_mp, "#8a8a85")):
        fpr, tpr, _ = roc_curve(acc, s)
        A = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, lw=1.5, label=f"{name} (AUC {A:.3f})")
        out.append([name, round(A, 4)])
        SUMMARY.append(f"joint-reliability AUC, {name}: {A:.4f} (pooled over 9 degraded conditions)")
    ax.plot([0, 1], [0, 1], color="#c9c9c3", lw=0.7)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Predicting accurate hand joints\n(all degraded test frames, A6)", fontsize=7.4)
    ax.legend(fontsize=6.3, loc="lower right")
    save(fig, "S6_roc_gate")
    write_csv("S6_roc_gate", ["score", "auc"], out)


# ------------------------------------------------------------------ S7
def fig_examples(index, include_root):
    import cv2
    from luxhand.data import read_index
    from luxhand.degrade import Degrader
    rows = [r for r in read_index(index) if r["split"] == "test"]
    conds = ["clean", "lowlight_2", "overexpose_2", "backlight_2"]
    best = None
    for r in rows:   # a video where IAKE-learn finds clearly more hands under backlight
        try:
            a = np.load(f"data/kp/backlight_2/{r['vid_id']}.npz"); b = np.load(f"data/kp_iake_learn/backlight_2/{r['vid_id']}.npz")
        except Exception:
            continue
        gain = (b["hand_score"] > 0).any(1).mean() - (a["hand_score"] > 0).any(1).mean()
        if best is None or gain > best[0]:
            best = (gain, r)
    if best is None:
        raise RuntimeError("no test video with keypoints in data/kp and data/kp_iake_learn")
    r = best[1]
    path = r["path"] if os.path.isabs(r["path"]) or not include_root else os.path.join(include_root, r["path"])
    if not os.path.exists(path):
        raise RuntimeError(f"video not found: {path}  (check --include_root)")
    z0 = np.load(f"data/kp/clean/{r['vid_id']}.npz")
    fidx = list(z0["frame_idx"])
    tgt = fidx[int(np.argmax((z0["hand_score"] > 0).sum(1)))]       # a frame with both hands in clean video
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.3))
    for k, cond in enumerate(conds):
        deg = Degrader(cond, r["vid_id"]) if cond != "clean" else (lambda im: im)
        cap = cv2.VideoCapture(path); i = -1; frame = None
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            i += 1
            if i % 2:
                continue
            h, w = fr.shape[:2]
            if w > 640:
                fr = cv2.resize(fr, (640, int(round(h * 640 / w))), interpolation=cv2.INTER_AREA)
            im = np.ascontiguousarray(deg(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
            if i == tgt:
                frame = im; break
        cap.release()
        for row, (kpd, lab) in enumerate((("data/kp", "plain pipeline"), ("data/kp_iake_learn", "IAKE-learn"))):
            ax = axes[row, k]; ax.axis("off")
            if frame is None:
                continue
            ax.imshow(frame)
            ax.set_xlim(0, frame.shape[1]); ax.set_ylim(frame.shape[0], 0)
            try:
                z = np.load(f"{kpd}/{cond}/{r['vid_id']}.npz")
                t = list(z["frame_idx"]).index(tgt)
                for hnd, col in ((0, "#ffb000"), (1, "#20d0ff")):
                    if z["hand_score"][t, hnd] > 0:
                        P = z["hands"][t, hnd]
                        for a_, b_ in HAND_EDGES:
                            ax.plot(P[[a_, b_], 0], P[[a_, b_], 1], color=col, lw=0.8)
                        ax.scatter(P[:, 0], P[:, 1], s=2, color=col)
                pv, pp = z["pose_vis"][t], z["pose"][t]
                for a_, b_ in ((1, 2), (1, 3), (3, 5), (2, 4), (4, 6)):
                    if pv[a_] > 0.3 and pv[b_] > 0.3:
                        ax.plot(pp[[a_, b_], 0], pp[[a_, b_], 1], color="#ff4f8b", lw=1.0)
                nh = int((z["hand_score"][t] > 0).sum())
                ax.text(0.02, 0.96, f"{lab}: {nh} hand{'s' if nh != 1 else ''}", transform=ax.transAxes, va="top",
                        fontsize=5.8, color="white", bbox=dict(fc="black", alpha=0.55, ec="none", pad=1.2))
            except Exception:
                pass
            if row == 0:
                ax.set_title({"clean": "Clean", "lowlight_2": "Low light 2", "overexpose_2": "Over-exposure 2",
                              "backlight_2": "Backlight 2"}[cond], fontsize=7.4, weight="bold")
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    save(fig, "S7_examples")
    SUMMARY.append(f"example video: {r['vid_id']} ({r['label']}), frame {tgt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--include_root", default=None)
    ap.add_argument("--only", default=None, help="comma list, e.g. S1,S3")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [("S1", fig_training, ()), ("S2", fig_severity, ()), ("S3", fig_confusion, (a.index,)),
            ("S5", fig_roc, (a.index,)), ("S6", fig_gate_roc, (a.index,)),
            ("S7", fig_examples, (a.index, a.include_root))]
    for tag, fn, args in jobs:
        if a.only and tag not in a.only.split(","):
            continue
        if tag == "S7" and not a.include_root:
            SUMMARY.append("[skip] S7_examples: give --include_root to make it"); continue
        print(f"\n--- {tag}", flush=True)
        try:
            fn(*args)
        except Exception as e:
            SUMMARY.append(f"[skip] {tag}: {e}")
            print(f"[skip] {tag}: {e}", flush=True)
            traceback.print_exc(limit=1)
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(SUMMARY) + "\n")
    print("\n" + "\n".join(SUMMARY))
    print(f"\nDone. Zip and upload the folder {OUT}")


if __name__ == "__main__":
    main()
