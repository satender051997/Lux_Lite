#!/usr/bin/env bash
# DAY 2 — training + evaluation.  bash run_day2.sh
# Runs are skipped if their best.pt already exists, so the script can be restarted safely.
set -e
SEEDS=${SEEDS:-"0 1 2"}
EPOCHS=${EPOCHS:-80}
BS=${BS:-64}
COMMON="--index data/index.csv --kp data/kp --epochs $EPOCHS --bs $BS"
mkdir -p runs results

run () {  # run <name> <eval-name> <args...>
  local name=$1; local label=$2; shift 2
  if [ ! -f runs/$name/best.pt ]; then
    python train.py $COMMON --out runs/$name "$@" 2>&1 | tee runs/$name.log | grep -E "^\[train\]|\*$" | tail -3
  fi
  python evaluate.py --ckpt runs/$name/best.pt --name "$label" --results results/results.csv
}

for s in $SEEDS; do
  # ---- ablation ladder
  run A0_s$s "A0 clean-trained"            --seed $s --p_deg 0
  run A1_s$s "A1 +degraded aug"            --seed $s --p_deg 0.7
  run A2_s$s "A2 +gate"                    --seed $s --p_deg 0.7 --gate
  run A3_s$s "A3 +gate sup."               --seed $s --p_deg 0.7 --gate --gate_sup
  run A4_s$s "A4 +completion"              --seed $s --p_deg 0.7 --gate --gate_sup --complete
  run A5_s$s "A5 +distillation"            --seed $s --p_deg 0.7 --gate --gate_sup --complete --distill runs/A0_s$s/best.pt
  run A6_s$s "A6 LUX-Hand Lite (full)"     --seed $s --p_deg 0.7 --gate --gate_sup --complete --distill runs/A0_s$s/best.pt --film
  # ---- keypoint baselines, trained on exactly the same data (incl. degraded copies)
  run LSTM_s$s  "BiLSTM"                   --seed $s --p_deg 0.7 --arch lstm
  run TRF_s$s   "Transformer"              --seed $s --p_deg 0.7 --arch transformer
  run STGCN_s$s "ST-GCN"                   --seed $s --p_deg 0.7 --arch stgcn
done

python summarize.py --results results/results.csv --out results/table.md

# ---- significance: full model vs strongest control, seed 0
python compare.py --a runs/A6_s0/preds.npz --b runs/A1_s0/preds.npz | tee results/mcnemar_A6_vs_A1.txt

# ---- few-shot: encoders trained on base classes only
FS="--classes_file data/fewshot/base.txt"
for s in ${FS_SEEDS:-0}; do
  [ -f runs/FS_A0_s$s/best.pt ] || python train.py $COMMON $FS --out runs/FS_A0_s$s --seed $s --p_deg 0 | tail -1
  [ -f runs/FS_A1_s$s/best.pt ] || python train.py $COMMON $FS --out runs/FS_A1_s$s --seed $s --p_deg 0.7 | tail -1
  [ -f runs/FS_A6_s$s/best.pt ] || python train.py $COMMON $FS --out runs/FS_A6_s$s --seed $s --p_deg 0.7 \
      --gate --gate_sup --complete --film --distill runs/FS_A0_s$s/best.pt | tail -1
  for m in A1 A6; do
    python fewshot.py --ckpt runs/FS_${m}_s$s/best.pt --name "FS_$m" --novel data/fewshot/novel.txt \
        --results results/fewshot.csv
  done
done
echo "Done. Tables: results/table.md, results/fewshot.csv, results/failure_analysis/"
