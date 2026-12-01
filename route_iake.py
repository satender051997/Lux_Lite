"""
DAY 4 — IAKE-route: choose the backlight routing rule on the VALIDATION split, apply it once to TEST.

Uses the models you already trained (no retraining) and the TEST extractions from Day 3
(data/kp_iake_safe and data/kp_gamma_clahe must exist).

    python route_iake.py                 # everything (val extraction takes most of one night)
    python route_iake.py --skip_extract  # val extraction already done

Steps
  1. extract the VALIDATION videos under all 10 lighting conditions with iake_safe and gamma_clahe
     -> data/kpval_iake_safe, data/kpval_gamma_clahe   (resumable)
  2. score every rule (luxhand/route.py) with every trained model on validation; pick the rule with the
     best degraded accuracy whose clean accuracy is within --clean_tol points of iake_safe
     -> results/route/val_selection.md / .csv, results/route/chosen_rule.json
  3. build data/kp_iake_route for the TEST set with the chosen rule only
  4. run_iake.py report with all methods, plus iake_route vs iake_safe McNemar tests and routing rates
     -> results/iake/report.md   (upload this file)
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from luxhand.data import read_index, load_npz, sample_indices
from luxhand.degrade import ALL_CONDITIONS, DEGRADED_CONDITIONS
from luxhand.route import make_rules, mix
from luxhand.utils import get_device, load_checkpoint, run_inference, topk_acc

OUT = "results/route"
NPZ_KEYS = ("hands", "hand_score", "pose", "pose_vis", "light", "size", "frame_idx", "fps", "op_idx")


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    r = subprocess.run([sys.executable, "-u"] + cmd)
    if r.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def read_pair(root_safe, root_enh, cond, vid):
    ps, pe = os.path.join(root_safe, cond, f"{vid}.npz"), os.path.join(root_enh, cond, f"{vid}.npz")
    if not os.path.exists(ps):
        return None, None
    s = dict(np.load(ps))
    e = dict(np.load(pe)) if os.path.exists(pe) else None
    return s, e


class ItemsDataset(Dataset):
    def __init__(self, items, cls2id, T):
        self.items = [it for it in items if it[3] in cls2id]
        self.cls2id, self.T = cls2id, T

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, c, l, lab, _ = self.items[i]
        idx = sample_indices(len(x), self.T, False, None)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return dict(x=f(x[idx]), conf=f(c[idx]), light=f(l[idx]), y=torch.tensor(self.cls2id[lab]))


def find_ckpts(models, runs_root):
    ck = []
    for mid in models:
        for p in sorted(glob.glob(f"{runs_root}/{mid}_s*/best.pt")):
            ck.append((mid, re.search(r"_s(\d+)", p).group(1), p))
    return ck


def select_rule(a, rows_val, ckpts, device):
    rules = make_rules()
    print(f"[route] loading validation pairs ({len(rows_val)} videos x {len(ALL_CONDITIONS)} conditions)")
    pairs = {}
    for cond in ALL_CONDITIONS:
        for r in rows_val:
            s, e = read_pair(a.val_safe, a.val_enh, cond, r["vid_id"])
            if s is not None:
                pairs[(cond, r["vid_id"])] = (s, e, r["label"])
    if not pairs:
        raise SystemExit(f"No validation extractions found in {a.val_safe} — run without --skip_extract.")
    models = []
    for mid, seed, p in ckpts:
        m, classes, targs = load_checkpoint(p, device)
        models.append((mid, seed, m, {c: i for i, c in enumerate(classes)}, targs["T"]))
    res = []
    for k, rule in enumerate(rules):
        items, routed = {c: [] for c in ALL_CONDITIONS}, {c: [] for c in ALL_CONDITIONS}
        for (cond, vid), (s, e, lab) in pairs.items():
            mixed, mask = mix(s, e, rule)
            x, c, l = load_npz(mixed)
            items[cond].append((x, c, l, lab, vid))
            routed[cond].append(mask.mean() if len(mask) else 0.0)
        for mid, seed, m, cls2id, T in models:
            row = dict(rule=rule["name"], model=mid, seed=seed)
            for cond in ALL_CONDITIONS:
                ds = ItemsDataset(items[cond], cls2id, T)
                if len(ds):
                    logits, y, *_ = run_inference(m, DataLoader(ds, batch_size=a.bs), device)
                    row[cond] = topk_acc(logits, y, 1) * 100
            res.append(row)
        rr = {c: float(np.mean(v)) * 100 if v else 0.0 for c, v in routed.items()}
        res_rule = pd.DataFrame([r for r in res if r["rule"] == rule["name"]])
        deg = res_rule[[c for c in DEGRADED_CONDITIONS if c in res_rule]].mean(axis=1).mean()
        print(f"[route] {k + 1}/{len(rules)} {rule['name']:55s} clean {res_rule['clean'].mean():6.2f} "
              f"degraded {deg:6.2f}  routed clean {rr['clean']:5.1f}%  backlight "
              f"{np.mean([rr[c] for c in ALL_CONDITIONS if c.startswith('backlight')]):5.1f}%", flush=True)
        rule["_routed"] = rr
    df = pd.DataFrame(res)
    df.to_csv(f"{OUT}/val_all_runs.csv", index=False)
    summ = []
    for rule in rules:
        d = df[df["rule"] == rule["name"]]
        degc = [c for c in DEGRADED_CONDITIONS if c in d]
        rr = rule["_routed"]
        summ.append({"rule": rule["name"], "clean": d["clean"].mean(), "degraded": d[degc].mean(axis=1).mean(),
                     "low light": d[[c for c in degc if c.startswith("lowlight")]].mean(axis=1).mean(),
                     "over-exposure": d[[c for c in degc if c.startswith("overexpose")]].mean(axis=1).mean(),
                     "backlight": d[[c for c in degc if c.startswith("backlight")]].mean(axis=1).mean(),
                     "routed clean %": rr["clean"],
                     "routed lowlight %": np.mean([rr[c] for c in rr if c.startswith("lowlight")]),
                     "routed overexpose %": np.mean([rr[c] for c in rr if c.startswith("overexpose")]),
                     "routed backlight %": np.mean([rr[c] for c in rr if c.startswith("backlight")])})
    S = pd.DataFrame(summ)
    base_clean = S.loc[S["rule"].str.startswith("never"), "clean"].iloc[0]
    ok = S[S["clean"] >= base_clean - a.clean_tol]
    best = ok.sort_values(["degraded", "routed clean %"], ascending=[False, True]).iloc[0]
    chosen = next(r for r in rules if r["name"] == best["rule"])
    chosen = {k: v for k, v in chosen.items() if not k.startswith("_")}
    S.to_csv(f"{OUT}/val_selection.csv", index=False)
    md = ["## Rule selection on the VALIDATION split (mean over all trained models and seeds)", "",
          f"Selection: highest validation degraded accuracy among rules whose validation clean accuracy is within "
          f"{a.clean_tol} points of iake_safe ({base_clean:.2f}). The test set was not used.", "",
          f"**Chosen rule:** `{chosen['name']}`", "",
          S.sort_values("degraded", ascending=False).round(2).to_markdown(index=False), ""]
    open(f"{OUT}/val_selection.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(chosen, open(f"{OUT}/chosen_rule.json", "w"), indent=2)
    print("\n".join(md[:5]))
    return chosen


def build_test(a, rows_test, rule):
    out_root = "data/kp_iake_route"
    meta = os.path.join(out_root, "rule.json")
    if os.path.exists(meta) and json.load(open(meta)) != rule:
        print("[route] rule changed -> rebuilding data/kp_iake_route and clearing its old evaluations")
        shutil.rmtree(out_root)
        rp = "results/iake/results.csv"
        if os.path.exists(rp):
            df = pd.read_csv(rp)
            df[df["kp"].map(lambda k: os.path.normpath(str(k))) != os.path.normpath(out_root)].to_csv(rp, index=False)
    os.makedirs(out_root, exist_ok=True)
    json.dump(rule, open(meta, "w"), indent=2)
    rates, n, miss = {c: [] for c in ALL_CONDITIONS}, 0, 0
    for cond in ALL_CONDITIONS:
        os.makedirs(os.path.join(out_root, cond), exist_ok=True)
        for r in rows_test:
            s, e = read_pair("data/kp_iake_safe", "data/kp_gamma_clahe", cond, r["vid_id"])
            if s is None:
                miss += 1
                continue
            mixed, mask = mix(s, e, rule)
            if "op_idx" in s:
                mixed["op_idx"] = s["op_idx"]
            mixed["routed"] = mask.astype(np.int8)
            p = os.path.join(out_root, cond, f"{r['vid_id']}.npz")
            np.savez_compressed(p + ".tmp.npz", **mixed)
            os.replace(p + ".tmp.npz", p)
            rates[cond].append(mask.mean() if len(mask) else 0.0)
            n += 1
    print(f"[route] wrote {n} test files ({miss} missing iake_safe extractions)")
    if n == 0:
        raise SystemExit("No test files in data/kp_iake_safe — run Day 3 (run_iake.py --methods iake_safe) first.")
    return {c: float(np.mean(v)) * 100 if v else float("nan") for c, v in rates.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--models", default="A0,A1,A6,TRF,STGCN")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--clean_tol", type=float, default=0.3, help="max clean-accuracy loss (points) vs iake_safe on val")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--skip_extract", action="store_true")
    ap.add_argument("--runs_root", default="runs")
    ap.add_argument("--val_safe", default="data/kpval_iake_safe")
    ap.add_argument("--val_enh", default="data/kpval_gamma_clahe")
    ap.add_argument("--report_methods", default="iake,gamma_clahe,iake_safe,iake_route",
                    help="methods shown in the final report (add zerodce once it is extracted)")
    ap.add_argument("--no_report", action="store_true", help="skip the final run_iake.py report (testing)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    # 1. validation extraction (all lighting conditions)
    if not a.skip_extract:
        for m, out in (("iake_safe", a.val_safe), ("gamma_clahe", a.val_enh)):
            run(["scripts/extract.py", "--index", a.index, "--out", out, "--workers", str(a.workers),
                 "--splits", "val", "--all_cond_splits", "val", "--enhance", m])

    rows = read_index(a.index)
    ckpts = find_ckpts(a.models.split(","), a.runs_root)
    if not ckpts:
        raise SystemExit(f"No trained checkpoints in {a.runs_root}/")
    device = get_device()

    # 2. choose the rule on validation
    rule = select_rule(a, [r for r in rows if r["split"] == "val"], ckpts, device)

    # 3. apply it once to test
    rates = build_test(a, [r for r in rows if r["split"] == "test"], rule)

    # 4. full report
    if a.no_report:
        return
    run(["run_iake.py", "--index", a.index, "--methods", a.report_methods,
         "--models", a.models, "--skip_extract"])
    sys.path.insert(0, ".")
    from run_iake import mcnemar_pooled
    lines = ["", "## Significance: iake_route vs iake_safe (same trained model, pooled degraded conditions)", "",
             "| Model / seed | acc iake_safe | acc iake_route | route-only correct | safe-only correct | McNemar p |",
             "|---|---|---|---|---|---|"]
    for mid, seed, p in ckpts:
        d0 = os.path.dirname(p)
        pa, pb = os.path.join(d0, "preds_kp_iake_route.npz"), os.path.join(d0, "preds_kp_iake_safe.npz")
        if os.path.exists(pa) and os.path.exists(pb):
            r = mcnemar_pooled(pa, pb)
            if r:
                lines.append(f"| {os.path.basename(d0)} | {r[1]*100:.2f} | {r[0]*100:.2f} | {r[2]} | {r[3]} | {r[4]:.2e} |")
    lines += ["", "## Test frames routed to full enhancement (%), chosen rule applied once", "",
              f"Rule: `{rule['name']}`", "",
              "| condition | routed % |", "|---|---|"] + [f"| {c} | {v:.1f} |" for c, v in rates.items()] + [""]
    lines += [open(f"{OUT}/val_selection.md", encoding="utf-8").read()]
    with open("results/iake/report.md", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:30]))
    print("\nDAY 4 COMPLETE -> results/iake/report.md (upload this file)")


if __name__ == "__main__":
    main()
