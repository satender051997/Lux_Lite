"""
REAL-LIGHTING TEST — the answer to "your degradations are synthetic".

Evaluates the models you already trained on your own recordings (see RECORDING_PROTOCOL.md) under
REAL normal / dim / backlit / bright light. Nothing is tuned here: the IAKE-route rule is the one
frozen on the INCLUDE validation split (results/route/chosen_rule.json).

    python scripts/make_real_index.py --root real_lighting      # once, after recording
    python run_real.py                                          # extraction + evaluation + report
    python run_real.py --skip_extract                           # re-run evaluation/report only

Output: results/real/report.md (upload this file)
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from luxhand.data import read_index, load_npz
from luxhand.route import mix
from luxhand.utils import get_device, load_checkpoint, run_inference
from route_iake import ItemsDataset

OUT = "results/real"
CONDS = ["real_normal", "real_dim", "real_backlight", "real_bright"]
DEG = CONDS[1:]
EXTRACTED = ["none", "iake_safe", "gamma_clahe", "zerodce"]
METHODS = ["none", "gamma_clahe", "zerodce", "iake_safe", "iake_route"]
NAMES = {"A0": "A0 clean-trained", "A1": "A1 +degraded aug", "A6": "A6 LUX-Hand Lite (full)",
         "TRF": "Transformer", "STGCN": "ST-GCN", "HWGATE": "HWGATE (SOTA) +degraded aug",
         "HWGATEc": "HWGATE (SOTA) clean-trained",
               "HWGATEo": "HWGATE (SOTA, official schedule) +degraded aug",
               "HWGATEco": "HWGATE (SOTA, official schedule) clean-trained",
               "HWGATEL": "HWGATE (SOTA) +degraded aug", "HWGATEcL": "HWGATE (SOTA) clean-trained"}
ROUTER = "results/route/learned_router.pkl"


def kp_dir(m):
    return "data/kp_real" if m == "none" else f"data/kp_real_{m}"


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    if subprocess.run([sys.executable, "-u"] + cmd).returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def mcnemar(a, b):
    from scipy.stats import binomtest
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    return x, y, (binomtest(x, x + y, 0.5).pvalue if x + y else 1.0)


class HWItems(torch.utils.data.Dataset):
    """HWGATE inputs with the same item layout as route_iake.ItemsDataset (vid id at index 4)."""

    def __init__(self, items, cls2id):
        self.items = [(x, None, None, cls2id[lab], vid) for x, lab, vid in items if lab in cls2id]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, _, _, y, _ = self.items[i]
        z = torch.zeros(1)
        return dict(x=torch.from_numpy(x), conf=z, light=z, y=torch.tensor(y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_real", default="data/index_real.csv")
    ap.add_argument("--models", default="A0,A1,A6,TRF,STGCN,HWGATEcL,HWGATEL")
    ap.add_argument("--runs_root", default="runs")
    ap.add_argument("--rule", default="results/route/chosen_rule.json")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--skip_extract", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="extraction without MediaPipe (plumbing test)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(a.index_real):
        raise SystemExit("data/index_real.csv not found: run  python scripts/make_real_index.py --root real_lighting")
    if not os.path.exists(a.rule):
        raise SystemExit(f"{a.rule} not found: run route_iake.py first (the rule must be fixed BEFORE this test)")
    rule = json.load(open(a.rule))
    rule_hash = hashlib.md5(open(a.rule, "rb").read()).hexdigest()[:10]

    # 1. extraction (real videos are used as captured)
    if not a.skip_extract:
        for m in EXTRACTED:
            cmd = ["scripts/extract.py", "--index", a.index_real, "--out", kp_dir(m), "--workers", str(a.workers),
                   "--splits", "real", "--enhance", m]
            if a.dry_run:
                cmd.append("--dry_run")
            run(cmd)

    rows = [r for r in read_index(a.index_real) if r["split"] == "real"]
    vocab = sorted({r["label"] for r in rows})

    # 2. IAKE-route with the frozen rule
    routed = {c: [] for c in CONDS}
    for r in rows:
        c = r["condition"]
        ps, pe = (os.path.join(kp_dir(m), c, f"{r['vid_id']}.npz") for m in ("iake_safe", "gamma_clahe"))
        if not os.path.exists(ps):
            continue
        s = dict(np.load(ps))
        e = dict(np.load(pe)) if os.path.exists(pe) else None
        mixed, mask = mix(s, e, rule)
        os.makedirs(os.path.join(kp_dir("iake_route"), c), exist_ok=True)
        np.savez_compressed(os.path.join(kp_dir("iake_route"), c, f"{r['vid_id']}.npz"), **mixed)
        routed[c].append(mask.mean() if len(mask) else 0.0)

    # 2b. IAKE-learn with the router frozen on the INCLUDE validation split (if learned_route.py was run)
    methods = list(METHODS)
    if os.path.exists(ROUTER):
        import pickle
        from learned_route import features, ALWAYS
        R = pickle.load(open(ROUTER, "rb"))
        methods.append("iake_learn")
        routed_learn = {c: [] for c in CONDS}
        for r in rows:
            c = r["condition"]
            ps, pe = (os.path.join(kp_dir(m), c, f"{r['vid_id']}.npz") for m in ("iake_safe", "gamma_clahe"))
            if not os.path.exists(ps):
                continue
            s_ = dict(np.load(ps))
            e_ = dict(np.load(pe)) if os.path.exists(pe) else None
            go = e_ is not None and bool(R["model"].predict(features(s_, e_)[None])[0] > R["threshold"])
            mixed, _ = mix(s_, e_, ALWAYS if go else {"name": "never", "kind": "never"})
            os.makedirs(os.path.join(kp_dir("iake_learn"), c), exist_ok=True)
            np.savez_compressed(os.path.join(kp_dir("iake_learn"), c, f"{r['vid_id']}.npz"), **mixed)
            routed_learn[c].append(float(go))

    # 3. hand detection per method
    det = {}
    for m in methods:
        det[m] = {}
        for c in CONDS:
            v = []
            for r in rows:
                p = os.path.join(kp_dir(m), c, f"{r['vid_id']}.npz")
                if r["condition"] == c and os.path.exists(p):
                    v.append((np.load(p)["hand_score"].max(1) > 0).mean())
            det[m][c] = np.mean(v) * 100 if v else np.nan

    # 4. recognition
    data, data_hw = {}, {}
    from luxhand.hwgate.data import hwgate_eval_input, _load as hw_load
    for m in methods:
        for c in CONDS:
            items, items_hw = [], []
            for r in rows:
                p = os.path.join(kp_dir(m), c, f"{r['vid_id']}.npz")
                if r["condition"] == c and os.path.exists(p):
                    x, cf, l = load_npz(p)
                    items.append((x, cf, l, r["label"], r["vid_id"]))
                    items_hw.append((hwgate_eval_input(hw_load(p)), r["label"], r["vid_id"]))
            data[(m, c)], data_hw[(m, c)] = items, items_hw
    device = get_device()
    res, correct = [], {}
    for mid in a.models.split(","):
        for ck in sorted(glob.glob(f"{a.runs_root}/{mid}_s*/best.pt")):
            seed = re.search(r"_s(\d+)", ck).group(1)
            model, classes, targs = load_checkpoint(ck, device)
            cls2id = {c: i for i, c in enumerate(classes)}
            vidx = [cls2id[v] for v in vocab if v in cls2id]
            for m in methods:
                row = dict(model=NAMES.get(mid, mid), method=m, seed=seed)
                for c in CONDS:
                    if targs.get("arch") == "hwgate":
                        ds = HWItems(data_hw[(m, c)], cls2id)
                    else:
                        ds = ItemsDataset(data[(m, c)], cls2id, targs["T"])
                    if not len(ds):
                        continue
                    logits, y, *_ = run_inference(model, DataLoader(ds, batch_size=a.bs), device)
                    ok_full = logits.argmax(1) == y
                    sub = logits[:, vidx]
                    ok_voc = np.array(vidx)[sub.argmax(1)] == y
                    row[c] = ok_full.mean() * 100
                    row[c + "|vocab"] = ok_voc.mean() * 100
                    order = np.argsort([it[4] for it in ds.items])
                    correct[(mid, seed, m, c)] = ok_full[order]
                res.append(row)
    if not res:
        raise SystemExit(f"No checkpoints found in {a.runs_root}/")
    df = pd.DataFrame(res)
    df.to_csv(f"{OUT}/real_runs.csv", index=False)

    # 5. report
    L = ["# Real-lighting test", "",
         f"{len(rows)} videos, {len(vocab)} signs, {len({r['signer'] for r in rows})} signers. "
         f"IAKE-route rule frozen from the INCLUDE validation split: `{rule['name']}` (file hash {rule_hash}).", "",
         "Videos per condition: " + ", ".join(f"{c[5:]} {sum(r['condition'] == c for r in rows)}" for c in CONDS), "",
         "## Hand detection rate (% of frames)", "",
         pd.DataFrame(det).round(1).rename(index=lambda c: c[5:]).to_markdown(), "",
         "## Frames routed to full enhancement by IAKE-route (%)", "",
         "| condition | routed % |", "|---|---|"] + \
        [f"| {c[5:]} | {np.mean(v) * 100:.1f} |" for c, v in routed.items() if v] + [""]
    if "iake_learn" in methods:
        L += ["## Videos routed to full enhancement by IAKE-learn (%)", "", "| condition | routed % |", "|---|---|"] + \
             [f"| {c[5:]} | {np.mean(v) * 100:.1f} |" for c, v in routed_learn.items() if v] + [""]
    for tag, suffix, note in (("Full 263-class vocabulary", "", "top-1 over all INCLUDE classes"),
                              ("Recorded vocabulary only", "|vocab", f"top-1 among the {len(vocab)} recorded signs")):
        cols = [c + suffix for c in CONDS if c + suffix in df]
        g = df.groupby(["model", "method"], sort=False)[cols].mean()
        g.columns = [c.replace(suffix, "")[5:] if suffix else c[5:] for c in cols]
        degc = [c[5:] for c in DEG if c[5:] in g]
        g["degraded mean"] = g[degc].mean(axis=1)
        sd = df.groupby(["model", "method"], sort=False)[[c + suffix for c in DEG if c + suffix in df]] \
            .apply(lambda d: d.mean(axis=1).std(ddof=0))
        g["± std (seeds)"] = sd
        L += [f"## Accuracy (%), {tag} ({note}), mean over seeds", "", g.round(2).to_markdown(), ""]
    L += ["## Significance on real degraded light (dim + backlight + bright pooled, full vocabulary)", "",
          "| model / seed | comparison | A | B | A-only correct | B-only correct | McNemar p |",
          "|---|---|---|---|---|---|---|"]
    keys = sorted({(k[0], k[1]) for k in correct})
    for mid, seed in keys:
        for ma, mb in (("iake_route", "none"), ("iake_route", "iake_safe"), ("iake_route", "zerodce"),
                       ("iake_safe", "none"), ("iake_learn", "none"), ("iake_learn", "iake_route")):
            ca = [correct.get((mid, seed, ma, c)) for c in DEG]
            cb = [correct.get((mid, seed, mb, c)) for c in DEG]
            if any(v is None for v in ca + cb) or any(len(x) != len(y) for x, y in zip(ca, cb)):
                continue
            A, B = np.concatenate(ca), np.concatenate(cb)
            x, y, p = mcnemar(A, B)
            L.append(f"| {mid}_s{seed} | {ma} vs {mb} | {A.mean() * 100:.1f} | {B.mean() * 100:.1f} | {x} | {y} | {p:.2e} |")
    L.append("")
    open(f"{OUT}/report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nREAL-LIGHTING TEST COMPLETE -> {OUT}/report.md (upload this file)")


if __name__ == "__main__":
    main()
