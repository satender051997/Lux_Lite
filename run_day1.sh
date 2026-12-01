#!/usr/bin/env bash
# DAY 1 — data. Edit INCLUDE_ROOT, then:  bash run_day1.sh
# Tip: first run with SUBSET=include50 to check everything in ~1-2 h, then the full set overnight.
set -e
INCLUDE_ROOT=${INCLUDE_ROOT:-/path/to/INCLUDE}
WORKERS=${WORKERS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}
CLASSES_ARG=""
if [ "${SUBSET}" = "include50" ]; then
  [ -f data/include50_classes.txt ] || { echo "Create data/include50_classes.txt (one INCLUDE-50 word per line)"; exit 1; }
  CLASSES_ARG="--classes_file data/include50_classes.txt"
fi

bash download_models.sh

# 1. index (add --train_list/--test_list to use the official INCLUDE split)
python scripts/make_index.py --root "$INCLUDE_ROOT" --out data/index.csv $CLASSES_ARG

# 2. keypoints: test videos x 10 conditions, train/val videos x (clean + 1 degraded copy). Resumable.
python scripts/extract.py --index data/index.csv --out data/kp --workers "$WORKERS" --stride 2

# 3. failure analysis (paper Section: "How lighting breaks hand pose")
python analyze_failures.py --index data/index.csv --kp data/kp --out results/failure_analysis

# 4. few-shot class split (novel classes never used for training)
python scripts/make_fewshot_split.py --index data/index.csv --n_novel 50 --out_dir data/fewshot
