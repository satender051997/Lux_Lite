"""
Aggregate results.csv (one row per checkpoint) into mean ± std tables over seeds.

  python summarize.py --results results/results.csv --out results/table.md
"""
import argparse
import pandas as pd

from luxhand.degrade import ALL_CONDITIONS

MAIN = ["clean_top1", "lowlight_mean_top1", "overexpose_mean_top1", "backlight_mean_top1",
        "degraded_mean_top1", "relative_robustness"]


def fmt(m, s, pct=True):
    return f"{m*100:.2f} ± {s*100:.2f}" if pct else f"{m:.3f} ± {s:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--out", default="results/table.md")
    a = ap.parse_args()
    df = pd.read_csv(a.results)
    keys = ["ckpt"] + (["kp"] if "kp" in df.columns else [])
    df = df.drop_duplicates(subset=keys, keep="last")   # stale evaluations of re-trained runs are dropped
    order = list(dict.fromkeys(df["name"]))
    g = df.groupby("name", sort=False)
    lines = ["## Main results (top-1 %, mean ± std over seeds)", "",
             "| Model | n | Clean | Low light | Over-exp. | Backlight | Degraded mean | Rel. robustness |",
             "|---|---|---|---|---|---|---|---|"]
    for name in order:
        d = g.get_group(name)
        cells = [fmt(d[c].mean(), d[c].std(ddof=0), c != "relative_robustness") for c in MAIN]
        lines.append(f"| {name} | {len(d)} | " + " | ".join(cells) + " |")
    lines += ["", "## Per-condition top-1 (%)", "",
              "| Model | " + " | ".join(ALL_CONDITIONS) + " |", "|---|" + "---|" * len(ALL_CONDITIONS)]
    for name in order:
        d = g.get_group(name)
        cells = [f"{d[f'{c}_top1'].mean()*100:.2f}" if f"{c}_top1" in d else "-" for c in ALL_CONDITIONS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
