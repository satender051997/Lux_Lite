"""
Re-run EVERY experiment on the OFFICIAL INCLUDE train/test split (comparable with published INCLUDE results).

    python run_official.py --include_root "C:/Users/Satender Singh/Downloads/Saty/dataset"

The official train / validation / test lists are bundled in official_split/ (from the authors' GitHub
repository github.com/AI4Bharat/INCLUDE, MIT licence): nothing to download.

What it does (resumable: stop it any time and run the same command again):
  0. converts the official lists, and the FIRST time moves the old random-split work to
     archive_random_split/ (runs, results, index, few-shot split) so nothing is mixed up.
     Keypoint folders (data/kp*) are KEPT: extraction does not depend on the split, so every video and
     lighting condition already extracted is reused and only the missing ones are computed.
  1. Day 1: index (official train / val / test lists), extraction,
     failure analysis, few-shot split
  2. Day 2: all ablations and baselines, 3 seeds
  3. Day 3: IAKE v1, gamma_clahe, IAKE-safe and the Zero-DCE++ baseline on the test set
  4. Day 4: IAKE-route rule chosen on validation, applied once to test -> results/iake/report.md
  5. validate.py -> results/validation_report.md

Expect several nights in total. Upload results/iake/report.md and results/validation_report.md at the end.
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from collections import Counter

os.environ["PYTHONIOENCODING"] = "utf-8"
MARK = "data/OFFICIAL_SPLIT.txt"
ARCH = "archive_random_split"


def run(cmd):
    print(f"\n>>> [{time.strftime('%H:%M')}] " + " ".join(cmd), flush=True)
    if subprocess.run([sys.executable, "-u"] + cmd).returncode != 0:
        raise SystemExit(f"\nSTOPPED at: {' '.join(cmd)}\nFix the error above, then run the same command again.")


def archive_random_split():
    os.makedirs(ARCH, exist_ok=True)
    moved = []
    for p in ("runs", "results", "data/index.csv", "data/fewshot", "data/kp_iake_route"):
        if os.path.exists(p):
            dst = os.path.join(ARCH, p.replace("/", "_"))
            if os.path.exists(dst):
                dst += time.strftime("_%Y%m%d_%H%M%S")
            shutil.move(p, dst)
            moved.append(f"{p} -> {dst}")
    print("[official] archived the random-split work:\n  " + "\n  ".join(moved or ["(nothing to move)"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include_root", required=True)
    ap.add_argument("--official_train", default="official_split/include_train.txt")
    ap.add_argument("--official_val", default="official_split/include_val.txt")
    ap.add_argument("--official_test", default="official_split/include_test.txt")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--dl_workers", type=int, default=2, help="DataLoader workers for training")
    ap.add_argument("--iake_methods", default="iake,gamma_clahe,iake_safe,zerodce")
    a = ap.parse_args()

    # 0. official lists + one-time archive
    run(["scripts/official_split.py", "--root", a.include_root, "--train", a.official_train,
         "--val", a.official_val, "--test", a.official_test])
    if not os.path.exists(MARK):
        archive_random_split()
        os.makedirs("data", exist_ok=True)
        open(MARK, "w").write(f"official split in use since {time.ctime()}\n")

    # 1. Day 1
    run(["run_day1.py", "--include_root", a.include_root, "--train_list", "data/official_train.txt",
         "--test_list", "data/official_test.txt", "--val_list", "data/official_val.txt",
         "--workers", str(a.workers)])
    cnt = Counter(r["split"] for r in csv.DictReader(open("data/index.csv")))
    print(f"[official] split sizes: {dict(cnt)}  (official: train 3127, val 348, test 817)")
    if cnt.get("test", 0) < 700:
        raise SystemExit("Too few test videos matched: check the output of scripts/official_split.py")

    # 2. Day 2
    run(["run_day2.py", "--bs", str(a.bs), "--workers", str(a.dl_workers)])
    # 3. Day 3
    run(["run_iake.py", "--methods", a.iake_methods, "--workers", str(a.workers)])
    # 4. Day 4 (also writes the final combined report)
    run(["route_iake.py", "--workers", str(a.workers), "--report_methods", a.iake_methods + ",iake_route"])
    # 5. checks
    run(["validate.py"])
    print("\nALL DONE on the official split.\nUpload results/iake/report.md and results/validation_report.md")


if __name__ == "__main__":
    main()
