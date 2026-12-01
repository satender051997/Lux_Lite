"""
DAY 1 — prepare all data. Works on Windows, Linux and macOS.

    python run_day1.py --include_root "D:/datasets/INCLUDE"

Steps (each is skipped/resumed automatically if already done):
  1. download MediaPipe models
  2. build data/index.csv (list of videos, labels, train/val/test split)
  3. extract keypoints: clean + degraded lighting  (the long step: several hours, resumable)
  4. failure analysis  -> results/failure_analysis/
  5. few-shot class split -> data/fewshot/

Useful options:
  --subset_classes data/include50_classes.txt   only these words (quick first test)
  --train_list train.txt --test_list test.txt   official INCLUDE split (recommended)
  --workers 7                                   CPU processes for extraction (default: cores - 1)
  --limit 20                                    only the first N videos (a 5-minute smoke test)
"""
import argparse
import csv
import os
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"  # child scripts print UTF-8 on Windows too


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include_root", required=True, help="folder that contains the INCLUDE category folders")
    ap.add_argument("--subset_classes", default=None)
    ap.add_argument("--train_list", default=None)
    ap.add_argument("--test_list", default=None)
    ap.add_argument("--val_list", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N videos (testing)")
    ap.add_argument("--n_novel", type=int, default=50)
    ap.add_argument("--dry_run", action="store_true", help="skip MediaPipe (plumbing test only)")
    a = ap.parse_args()

    if not os.path.isdir(a.include_root):
        raise SystemExit(f"Folder not found: {a.include_root}")

    # 1. models
    if not a.dry_run:
        run(["download_models.py"])

    # 2. index
    cmd = ["scripts/make_index.py", "--root", a.include_root, "--out", "data/index.csv"]
    if a.subset_classes:
        cmd += ["--classes_file", a.subset_classes]
    if a.train_list and a.test_list:
        cmd += ["--train_list", a.train_list, "--test_list", a.test_list]
        if a.val_list:
            cmd += ["--val_list", a.val_list]
    run(cmd)
    index = "data/index.csv"
    if a.limit:
        rows = list(csv.DictReader(open(index)))
        # keep a few videos of a few classes in every split
        keep, per_split = [], {}
        for r in rows:
            if per_split.get(r["split"], 0) < max(2, a.limit // 3):
                keep.append(r); per_split[r["split"]] = per_split.get(r["split"], 0) + 1
        index = "data/index_limited.csv"
        with open(index, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(keep)
        print(f"[limit] using {len(keep)} videos -> {index}")

    # 3. keypoints
    cmd = ["scripts/extract.py", "--index", index, "--out", "data/kp", "--workers", str(a.workers),
           "--stride", str(a.stride)]
    if a.dry_run:
        cmd.append("--dry_run")
    run(cmd)

    # 4. failure analysis
    run(["analyze_failures.py", "--index", index, "--kp", "data/kp", "--out", "results/failure_analysis"])

    # 5. few-shot split
    run(["scripts/make_fewshot_split.py", "--index", index, "--n_novel", str(a.n_novel),
         "--out_dir", "data/fewshot"])

    print("\nDAY 1 COMPLETE.\nOpen results/failure_analysis/summary.csv and failure_analysis.png "
          "and check that hand detection drops under the degraded conditions before starting Day 2.")


if __name__ == "__main__":
    main()
