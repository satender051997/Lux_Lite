"""
HELD-OUT CORRUPTION TEST for IAKE-route (answers: "the routing rule was tuned on the same corruption types
it is tested on").

For each lighting type (low light, over-exposure, backlight):
  1. choose the routing rule on VALIDATION using clean + the OTHER two lighting types only
     (same selection criterion as route_iake.py, read from results/route/val_all_runs.csv: no new extraction)
  2. apply it once to TEST and evaluate every trained model on the held-out type

    python heldout_route.py          (needs route_iake.py to have finished; about 30-60 minutes, no extraction)

Output: results/route/heldout_report.md  (upload this file)
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"

import numpy as np
import pandas as pd

from luxhand.data import read_index
from luxhand.degrade import ALL_CONDITIONS, CONDITION_TYPES, DEGRADED_CONDITIONS
from luxhand.route import make_rules, mix

OUT = "results/route"
RES = f"{OUT}/heldout_results.csv"
NAMES = {"lowlight": "low light", "overexpose": "over-exposure", "backlight": "backlight"}
MODEL_NAMES = {"A0": "A0 clean-trained", "A1": "A1 +degraded aug", "A6": "A6 LUX-Hand Lite (full)",
               "TRF": "Transformer", "STGCN": "ST-GCN"}


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    if subprocess.run([sys.executable, "-u"] + cmd).returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def select(val, held, tol):
    """Same criterion as route_iake.py, but the held-out type is invisible."""
    seen = [c for c in DEGRADED_CONDITIONS if not c.startswith(held)]
    s = val.groupby("rule").apply(lambda d: pd.Series({"clean": d["clean"].mean(),
                                                       "degraded": d[seen].mean(axis=1).mean()}))
    base = s.loc[[r for r in s.index if r.startswith("never")][0], "clean"]
    ok = s[s["clean"] >= base - tol].sort_values("degraded", ascending=False)
    return ok.index[0]


def build(rule, out_root, rows):
    meta = os.path.join(out_root, "rule.json")
    if os.path.exists(meta) and json.load(open(meta)) == rule:
        return
    rates = []
    for cond in ALL_CONDITIONS:
        os.makedirs(os.path.join(out_root, cond), exist_ok=True)
        for r in rows:
            ps = os.path.join("data/kp_iake_safe", cond, f"{r['vid_id']}.npz")
            pe = os.path.join("data/kp_gamma_clahe", cond, f"{r['vid_id']}.npz")
            if not os.path.exists(ps):
                continue
            s = dict(np.load(ps))
            e = dict(np.load(pe)) if os.path.exists(pe) else None
            m, mask = mix(s, e, rule)
            p = os.path.join(out_root, cond, f"{r['vid_id']}.npz")
            np.savez_compressed(p + ".tmp.npz", **m)
            os.replace(p + ".tmp.npz", p)
    json.dump(rule, open(meta, "w"), indent=2)
    if os.path.exists(RES):                                   # rule changed: drop stale evaluations
        df = pd.read_csv(RES)
        df[df["kp"].map(lambda k: os.path.normpath(str(k))) != os.path.normpath(out_root)].to_csv(RES, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--models", default="A0,A1,A6,TRF,STGCN")
    ap.add_argument("--runs_root", default="runs")
    ap.add_argument("--clean_tol", type=float, default=0.3)
    a = ap.parse_args()
    vp = f"{OUT}/val_all_runs.csv"
    if not os.path.exists(vp):
        raise SystemExit(f"{vp} not found: run route_iake.py first")
    val = pd.read_csv(vp)
    rules = {r["name"]: r for r in make_rules()}
    rows = [r for r in read_index(a.index) if r["split"] == "test"]
    full_rule = json.load(open(f"{OUT}/chosen_rule.json"))["name"]

    chosen = {}
    for t in CONDITION_TYPES:
        name = select(val, t, a.clean_tol)
        chosen[t] = name
        print(f"[heldout] {NAMES[t]} held out -> rule chosen without it: {name}")
        build(rules[name], f"data/kp_route_ho_{t}", rows)

    ckpts = []
    for mid in a.models.split(","):
        ckpts += [(mid, p) for p in sorted(glob.glob(f"{a.runs_root}/{mid}_s*/best.pt"))]
    done = set()
    if os.path.exists(RES):
        d = pd.read_csv(RES)
        done = set(zip(d["ckpt"], d["kp"].map(os.path.normpath)))
    for t in CONDITION_TYPES:
        kp = f"data/kp_route_ho_{t}"
        for mid, ck in ckpts:
            if (ck, os.path.normpath(kp)) in done:
                continue
            run(["evaluate.py", "--ckpt", ck, "--name", f"{MODEL_NAMES.get(mid, mid)} | heldout_{t}",
                 "--index", a.index, "--kp", kp, "--results", RES])

    ho = pd.read_csv(RES).drop_duplicates(subset=["ckpt", "kp"], keep="last")
    main_res = pd.read_csv("results/iake/results.csv").drop_duplicates(subset=["ckpt", "kp"], keep="last")
    lines = ["# Held-out corruption test for IAKE-route", "",
             "For each lighting type, the routing rule is chosen on validation WITHOUT that type "
             f"(clean-accuracy tolerance {a.clean_tol} points), then applied once to test. "
             f"Rule chosen with all types: `{full_rule}`.", "",
             "| held-out type | rule chosen without it | same as full rule? |", "|---|---|---|"]
    lines += [f"| {NAMES[t]} | `{chosen[t]}` | {'yes' if chosen[t] == full_rule else 'no'} |" for t in CONDITION_TYPES]
    lines += ["", "## Test accuracy (%) on the held-out type, mean over seeds", "",
              "| model | held-out type | none | iake_safe | iake_route (all types seen) | iake_route (type held out) |",
              "|---|---|---|---|---|---|"]
    meth_kp = {"none": "data/kp", "iake_safe": "data/kp_iake_safe", "iake_route": "data/kp_iake_route"}
    for mid, _ in sorted(set((m, None) for m, _ in ckpts), key=lambda x: list(MODEL_NAMES).index(x[0])
                         if x[0] in MODEL_NAMES else 99):
        pat = re.compile(rf"(^|[\\/]){re.escape(mid)}_s\d+[\\/]")
        for t in CONDITION_TYPES:
            cols = [f"{c}_top1" for c in DEGRADED_CONDITIONS if c.startswith(t)]
            vals = []
            for m, kp in list(meth_kp.items()) + [("ho", f"data/kp_route_ho_{t}")]:
                src = ho if m == "ho" else main_res
                d = src[(src["kp"].map(os.path.normpath) == os.path.normpath(kp)) & src["ckpt"].map(lambda c: bool(pat.search(c)))]
                vals.append(f"{d[cols].mean(axis=1).mean() * 100:.2f}" if len(d) and all(c in d for c in cols) else "n/a")
            lines.append(f"| {MODEL_NAMES.get(mid, mid)} | {NAMES[t]} | " + " | ".join(vals) + " |")
    lines += ["", "Reading: if the last column is close to the 'all types seen' column, the router does not depend on "
                  "having seen that lighting type during rule selection.", ""]
    txt = "\n".join(lines)
    open(f"{OUT}/heldout_report.md", "w", encoding="utf-8").write(txt + "\n")
    print("\n" + txt + f"\nHELD-OUT TEST COMPLETE -> {OUT}/heldout_report.md (upload this file)")


if __name__ == "__main__":
    main()
