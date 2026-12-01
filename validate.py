"""
Automatic validation of LUX-Hand Lite results: are they publishable?

Run after Day 2:
    python validate.py
Writes results/validation_report.md and prints it.

Each check is PASS / WARN / FAIL with the numbers behind it. The thresholds are practical rules
of thumb, not universal standards; the final judgement should be discussed with your supervisor.
Checks that cannot be automated (real-lighting test set, held-out corruption, enhancement baseline)
are listed at the end as TODO.
"""
import argparse
import sys
import csv
import os
import re

import numpy as np
import pandas as pd

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"


class Report:
    def __init__(self):
        self.rows, self.lines = [], []

    def check(self, section, status, title, detail, critical=False):
        self.rows.append(dict(section=section, status=status, title=title, critical=critical))
        self.lines.append(f"- **[{status}]** {title}  \n  {detail}")

    def h(self, text):
        self.lines.append(f"\n## {text}\n")


def pct(x):
    return f"{x * 100:.2f}%"


def main():
    try:  # Windows terminals cannot print every character; never crash on printing
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--fewshot", default="results/fewshot.csv")
    ap.add_argument("--failure", default="results/failure_analysis/summary.csv")
    ap.add_argument("--gate", default="results/gate_analysis/gate_vs_mediapipe.csv")
    ap.add_argument("--mcnemar", default="results/mcnemar_A6_vs_A1.txt")
    ap.add_argument("--fewshot_base", default="data/fewshot/base.txt")
    ap.add_argument("--fewshot_novel", default="data/fewshot/novel.txt")
    ap.add_argument("--out", default="results/validation_report.md")
    ap.add_argument("--min_gain", type=float, default=0.02, help="minimum meaningful degraded-accuracy gain")
    a = ap.parse_args()
    R = Report()

    # ------------------------------------------------------------------ 1. correctness
    R.h("1. Correctness (bugs and leakage)")
    if os.path.exists(a.index):
        idx = pd.read_csv(a.index)
        dup = idx.groupby("vid_id")["split"].nunique()
        n_dup = int((dup > 1).sum())
        R.check("correct", FAIL if n_dup else PASS, "No video appears in more than one split",
                f"{n_dup} videos in several splits; {len(idx)} videos, {idx['label'].nunique()} classes, "
                f"splits: {idx['split'].value_counts().to_dict()}", critical=True)
        tr_cls = set(idx[idx.split == "train"].label); te_cls = set(idx[idx.split == "test"].label)
        missing = te_cls - tr_cls
        R.check("correct", WARN if missing else PASS, "Every test class has training videos",
                f"{len(missing)} test classes without training data" + (f": {sorted(missing)[:5]}" if missing else ""))
        R.check("correct", INFO, "Signer independence must be checked by you",
                "INCLUDE file names do not encode signer IDs; state in the paper whether the official split is "
                "signer-independent.")
    else:
        R.check("correct", WARN, "Index file not found", a.index)

    if os.path.exists(a.fewshot_base) and os.path.exists(a.fewshot_novel):
        base = {l.strip() for l in open(a.fewshot_base) if l.strip()}
        novel = {l.strip() for l in open(a.fewshot_novel) if l.strip()}
        ov = base & novel
        R.check("correct", FAIL if ov else PASS, "Few-shot novel classes never used in training",
                f"{len(novel)} novel, {len(base)} base, overlap {len(ov)}", critical=True)
        if len(novel) < 20:
            R.check("correct", WARN, "Few-shot novel set is small", f"only {len(novel)} novel classes")

    # ------------------------------------------------------------------ 2. problem is real
    R.h("2. Is the problem real? (failure analysis)")
    if os.path.exists(a.failure):
        fa = pd.read_csv(a.failure, index_col=0)
        clean_det = fa.loc["clean", "hand_detect_rate"] if "clean" in fa.index else np.nan
        for t in ("lowlight", "overexpose", "backlight"):
            lv = [f"{t}_{i}" for i in (1, 2, 3) if f"{t}_{i}" in fa.index]
            if not lv:
                continue
            det = [fa.loc[c, "hand_detect_rate"] for c in lv]
            err = [fa.loc[c, "hand_error"] for c in lv]
            mono = all(det[i] >= det[i + 1] - 0.01 for i in range(len(det) - 1))
            drop = clean_det - det[-1]
            st = PASS if (drop >= 0.10 or err[-1] >= 2 * fa.loc["clean", "hand_error"] + 0.02) and mono else \
                (WARN if drop >= 0.03 else FAIL)
            R.check("problem", st, f"{t}: hand pose degrades with severity",
                    f"detection clean {pct(clean_det)} -> " + " -> ".join(pct(d) for d in det) +
                    f"; hand error (shoulder widths) " + " -> ".join(f"{e:.3f}" for e in err) +
                    ("" if mono else "; NOT monotonic in severity"), critical=(t == "lowlight"))
        if "confident_but_wrong" in fa.columns:
            cw = fa.drop(index="clean", errors="ignore")["confident_but_wrong"].mean()
            R.check("problem", PASS if cw >= 0.05 else WARN, "Silent failures exist (confident-but-wrong hands)",
                    f"mean {pct(cw)} of detected hands have MediaPipe score > 0.5 but large error")
    else:
        R.check("problem", WARN, "Failure analysis not found", a.failure)

    # ------------------------------------------------------------------ 3. main results
    R.h("3. Main results (ablation and baselines)")
    if not os.path.exists(a.results):
        R.check("main", FAIL, "results.csv not found", a.results, critical=True)
        df = None
    else:
        df = pd.read_csv(a.results)
        keys = ["ckpt"] + (["kp"] if "kp" in df.columns else [])
        df = df.drop_duplicates(subset=keys, keep="last")
        g = df.groupby("name")
        stats = g[["clean_top1", "degraded_mean_top1"]].agg(["mean", "std", "count"])

        def get(name_prefix):
            m = [n for n in stats.index if n.startswith(name_prefix)]
            return (m[0], stats.loc[m[0]]) if m else (None, None)

        nseeds = int(stats[("clean_top1", "count")].min())
        R.check("main", PASS if nseeds >= 3 else WARN, "Each model run with >= 3 seeds",
                f"minimum seeds per model: {nseeds}")

        n0, a0 = get("A0"); n1, a1 = get("A1"); n6, a6 = get("A6")
        if a0 is not None:
            c = a0[("clean_top1", "mean")]
            st = FAIL if c > 0.995 else (WARN if c < 0.60 else PASS)
            R.check("main", st, "Clean accuracy of the baseline is plausible",
                    f"A0 clean = {pct(c)} (published MediaPipe/keypoint INCLUDE results are typically far from 100%; "
                    f">99.5% suggests leakage, <60% suggests an extraction/normalisation problem)", critical=True)
            d = a0[("clean_top1", "mean")] - a0[("degraded_mean_top1", "mean")]
            R.check("main", PASS if d >= 0.05 else (WARN if d >= 0.02 else FAIL),
                    "A clean-trained model loses accuracy under degraded lighting",
                    f"A0 clean {pct(a0[('clean_top1','mean')])} vs degraded {pct(a0[('degraded_mean_top1','mean')])} "
                    f"(drop {pct(d)})", critical=True)
        if a1 is not None and a6 is not None:
            gain = a6[("degraded_mean_top1", "mean")] - a1[("degraded_mean_top1", "mean")]
            sd = np.sqrt((np.nan_to_num(a6[("degraded_mean_top1", "std")]) ** 2 +
                          np.nan_to_num(a1[("degraded_mean_top1", "std")]) ** 2) / 2)
            st = PASS if gain >= max(a.min_gain, 2 * sd) else (WARN if gain > sd else FAIL)
            if st == PASS and nseeds < 3:
                st = WARN  # with fewer than 3 seeds the variation between runs is unknown
            R.check("main", st, "Full model beats augmentation-only (A6 vs A1) on degraded data",
                    f"A6 {pct(a6[('degraded_mean_top1','mean')])} vs A1 {pct(a1[('degraded_mean_top1','mean')])}: "
                    f"gain {pct(gain)}, seed std ~ {pct(sd)}", critical=True)
            dc = a6[("clean_top1", "mean")] - a1[("clean_top1", "mean")]
            R.check("main", PASS if dc >= -0.01 else (WARN if dc >= -0.03 else FAIL),
                    "Clean accuracy not hurt", f"A6 - A1 clean = {dc * 100:+.2f} points")
        # McNemar
        if os.path.exists(a.mcnemar):
            m = re.search(r"ALL DEGRADED\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)\s+(\S+)", open(a.mcnemar).read())
            if m:
                acc_a, acc_b, only_a, only_b, p = float(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))
                better = only_a > only_b   # the test is two-sided: also check the DIRECTION
                st = PASS if (p < 0.05 and better) else FAIL
                R.check("main", st, "Full model significantly BETTER than A1 (McNemar, seed 0 only)",
                        f"pooled degraded: A6 {acc_a*100:.2f}% vs A1 {acc_b*100:.2f}%, A6-only correct {only_a}, "
                        f"A1-only correct {only_b}, p = {p:.2e}" + ("" if better else " — difference favours A1"),
                        critical=True)
        # ladder
        ladder = [n for n in stats.index if re.match(r"A[0-6] ", n)]
        ladder.sort()
        if len(ladder) >= 3:
            steps = []
            bad = 0
            for prev, cur in zip(ladder[1:-1], ladder[2:]):
                dlt = stats.loc[cur, ("degraded_mean_top1", "mean")] - stats.loc[prev, ("degraded_mean_top1", "mean")]
                steps.append(f"{cur.split()[0]} {dlt * 100:+.2f}")
                bad += dlt < -0.005
            R.check("main", PASS if bad == 0 else WARN, "Each added component helps (degraded accuracy, from A1)",
                    ", ".join(steps) + ("" if bad == 0 else f" — {bad} component(s) hurt: drop them or explain"))
        # baselines
        bl = [n for n in stats.index if not re.match(r"A[0-6] ", n)]
        if bl and a6 is not None:
            best = max(bl, key=lambda n: stats.loc[n, ("degraded_mean_top1", "mean")])
            diff = a6[("degraded_mean_top1", "mean")] - stats.loc[best, ("degraded_mean_top1", "mean")]
            R.check("main", PASS if diff > 0.01 else (WARN if diff > -0.01 else FAIL),
                    "Full model beats the strongest keypoint baseline on degraded data",
                    f"A6 vs {best}: {diff * 100:+.2f} points")
        R.lines.append("\n**Mean ± std over seeds (top-1):**\n")
        R.lines.append("| Model | Clean | Degraded | Seeds |\n|---|---|---|---|")
        for n in sorted(stats.index):
            s = stats.loc[n]
            R.lines.append(f"| {n} | {pct(s[('clean_top1','mean')])} ± {np.nan_to_num(s[('clean_top1','std')])*100:.2f} "
                           f"| {pct(s[('degraded_mean_top1','mean')])} ± {np.nan_to_num(s[('degraded_mean_top1','std')])*100:.2f} "
                           f"| {int(s[('clean_top1','count')])} |")

    # ------------------------------------------------------------------ 4. mechanism
    R.h("4. Does the mechanism work? (gate analysis)")
    if os.path.exists(a.gate):
        ga = pd.read_csv(a.gate).dropna(subset=["auroc_mediapipe", "auroc_gate"])
        if len(ga):
            wins = int((ga.auroc_gate > ga.auroc_mediapipe).sum())
            R.check("mechanism", PASS if wins >= 0.7 * len(ga) and ga.auroc_gate.mean() > 0.6 else
                    (WARN if wins >= len(ga) / 2 else FAIL),
                    "Learned reliability predicts wrong joints better than MediaPipe's score",
                    f"gate wins {wins}/{len(ga)} conditions; mean AUROC gate {ga.auroc_gate.mean():.3f} vs "
                    f"MediaPipe {ga.auroc_mediapipe.mean():.3f}")
    else:
        R.check("mechanism", WARN, "Gate analysis not found", a.gate)

    # ------------------------------------------------------------------ 5. few-shot
    R.h("5. Few-shot contribution")
    if os.path.exists(a.fewshot):
        fs = pd.read_csv(a.fewshot)
        full = fs[fs.name.str.contains("A6") & (fs["query"] == "degraded") & (fs.support == "clean")]
        if len(full):
            res = []
            wins = sig = 0
            for (w, k), d in full.groupby(["n_way", "k_shot"]):
                p = d[d.method == "proto"].iloc[0]; r = d[d.method == "rw_proto"].iloc[0]
                diff = r.acc - p.acc
                wins += diff > 0
                sig += diff > (r.ci95 + p.ci95)
                res.append(f"{w}-way {k}-shot: proto {pct(p.acc)} -> rw_proto {pct(r.acc)} ({diff*100:+.2f})")
            n = len(res)
            R.check("fewshot", PASS if sig >= n / 2 else (WARN if wins >= n / 2 else FAIL),
                    "Reliability-weighted prototypes beat standard prototypes (clean support, degraded query)",
                    "; ".join(res) + f" — clearly significant in {sig}/{n} settings")
        a1fs = fs[fs.name.str.contains("A1") & (fs["query"] == "degraded") & (fs.support == "clean") & (fs.method == "proto")]
        a6fs = fs[fs.name.str.contains("A6") & (fs["query"] == "degraded") & (fs.support == "clean") & (fs.method == "rw_proto")]
        if len(a1fs) and len(a6fs):
            m = a6fs.merge(a1fs, on=["n_way", "k_shot"], suffixes=("_6", "_1"))
            d = (m.acc_6 - m.acc_1).mean()
            R.check("fewshot", PASS if d > 0.02 else (WARN if d > 0 else FAIL),
                    "Full few-shot system beats the augmentation-only encoder",
                    f"mean gain {d * 100:+.2f} points over {len(m)} settings")
    else:
        R.check("fewshot", WARN, "Few-shot results not found", a.fewshot)

    # ------------------------------------------------------------------ verdict
    crit_fail = [r for r in R.rows if r["critical"] and r["status"] == FAIL]
    fails = [r for r in R.rows if r["status"] == FAIL]
    warns = [r for r in R.rows if r["status"] == WARN]
    if crit_fail:
        verdict = ("NOT YET PUBLISHABLE — a critical check failed: " + "; ".join(r["title"] for r in crit_fail) +
                   ". Fix or rethink before writing.")
    elif fails:
        verdict = ("PROMISING BUT INCOMPLETE — core results hold, but some checks failed: " +
                   "; ".join(r["title"] for r in fails) + ". Address these or narrow the claims.")
    elif len(warns) > 3:
        verdict = "PROMISING — core results hold; resolve the warnings to strengthen the paper."
    else:
        verdict = ("STRONG on the automated checks — the core claims are supported. Complete the generalization "
                   "experiments below before submitting to a Q1 journal.")

    head = ["# LUX-Hand Lite validation report", "", f"**Verdict:** {verdict}", "",
            f"Checks: {sum(r['status']==PASS for r in R.rows)} pass, {len(warns)} warn, {len(fails)} fail."]
    tail = ["\n## 6. Not automated — still needed for a Q1 submission\n",
            "- Real-lighting test set (a few signers recorded in genuinely dim/backlit/bright rooms): the strongest "
            "answer to 'the degradations are synthetic'.",
            "- Held-out corruption: train without one lighting type, test on it.",
            "- Enhance-then-recognize baseline (low-light enhancement before MediaPipe).",
            "- Official INCLUDE split and a statement on signer independence.",
            "- Literature re-check for newly published competing work.",
            "\n*Thresholds are rules of thumb. Discuss the verdict with your supervisor before submitting.*"]
    txt = "\n".join(head + R.lines + tail)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
