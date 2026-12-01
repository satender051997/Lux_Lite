# LUX-Hand Lite

Illumination-robust, hand-pose-based Indian Sign Language recognition on INCLUDE, built to be
trained and evaluated in two days.

## What the model does

MediaPipe hand + upper-body keypoints are extracted from each video, both from the clean video and
from copies degraded with three lighting corruptions (low light, over-exposure, backlight) at three
severities (**INCLUDE-Lux**). The model then learns which joints to trust and repairs the rest.

| Component | Flag | File | Idea taken from |
|---|---|---|---|
| Part-based ST-GCN + temporal transformer encoder | (always) | `luxhand/models.py` | Uni-Sign part-wise pose encoding (ICLR 2025) |
| **ICRG** illumination-conditioned joint reliability gate | `--gate` | `ReliabilityGate` | Uni-Sign score-aware sampling, extended to per-joint learned reliability |
| Privileged reliability targets from clean/degraded pairs | `--gate_sup` | `train.py` | ExLPose (CVPR 2023) privileged well-lit supervision |
| **RMKC** reliability-guided keypoint completion | `--complete` | `KeypointCompletion` | SignBERT+ masked hand modelling, with illumination-like kinematic masks |
| **LPD** lighting-privileged distillation | `--distill` | `train.py` | ExLPose LUPI teacher-student, moved to sequence level |
| Illumination FiLM | `--film` | `LuxHand` | FiLM conditioning |
| **Reliability-weighted part prototypes** (few-shot) | – | `fewshot.py` | Prototypical Networks (Snell et al. 2017) |

## Hardware and time

Planned for one NVIDIA GPU (RTX 3060 or better) and a CPU with 8+ cores.

| Step | Rough time |
|---|---|
| Keypoint extraction, full INCLUDE, 8 CPU workers | 6–12 h (overnight). INCLUDE-50 alone: ~1–2 h |
| One training run (80 epochs) on GPU | ~5–15 min |
| All of Day 2 (≈33 runs incl. 3 seeds, baselines, few-shot) | ~4–8 h |

Without a GPU, training also works on CPU but is roughly 10–30× slower: use `SEEDS=0` and fewer epochs.
Measure the real speed on your machine with the first run and adjust.

## Setup

**Beginners: follow `GUIDE_VSCODE.md` step by step.** It covers Python, VS Code, the GPU version of
PyTorch, a 15-minute test run, Day 1, Day 2 and troubleshooting.

Short version (any OS):

```bash
# install the CUDA build of PyTorch first (command from pytorch.org), then:
pip install -r requirements.txt
python download_models.py
python setup_check.py                                   # checks GPU and recommends --bs
python run_day1.py --include_root /path/to/INCLUDE      # Day 1 (overnight)
python run_day2.py --bs 64                              # Day 2
```
The `.sh` scripts do the same on Linux; the `.py` runners work everywhere, including Windows.

Download INCLUDE (Sridhar et al., ACM MM 2020; hosted on Zenodo) and unzip all categories into one
folder, so the layout is `INCLUDE/<Category>/<N. word>/<video>.MOV`.

## Day 1: data

```bash
python run_day1.py --include_root /path/to/INCLUDE
```

This builds `data/index.csv`, extracts keypoints (resumable, so you can stop and restart), runs the
failure analysis and makes the few-shot class split.

**Use the official INCLUDE split** if you have its train/test file lists, because published SOTA
numbers use it. Convert them to text files with one relative video path per line and add
`--train_list train.txt --test_list test.txt` to `make_index.py` in `run_day1.sh`. Without them a
seeded stratified split is used; say so in the paper.

For a quick first check, put the INCLUDE-50 words in `data/include50_classes.txt` and run
`SUBSET=include50 bash run_day1.sh`.

**Check before Day 2:** open `results/failure_analysis/summary.csv` and the figure. If hand detection
barely drops under the degraded conditions, the problem is weaker than expected; decide on that
before training.

## Day 2: training and evaluation

```bash
python run_day2.py --bs 64          # options: --seeds 0,1,2 --epochs 80 --part ablation --quick
```

Outputs:

| File | Paper use |
|---|---|
| `results/failure_analysis/` | Analysis section: how lighting breaks hand pose |
| `results/table.md` | Ablation table (A0–A6) and SOTA table (BiLSTM, Transformer, ST-GCN vs full) |
| `results/mcnemar_A6_vs_A1.txt` | Significance of the gain over the augmentation-only control |
| `results/gate_analysis/` | Learned reliability vs MediaPipe score: evidence for the silent-failure claim |
| `results/fewshot.csv` | Cross-illumination few-shot table (proto vs rw_proto, 5/10-way, 1/5-shot) |
| `runs/*/history.json` | Training curves, parameters, training time |

## Ablation ladder

| ID | Adds | Question it answers |
|---|---|---|
| A0 | clean-only training | How bad is the problem? (also the distillation teacher) |
| A1 | paired degraded augmentation | **Is it just augmentation?** Every later gain is measured against A1 |
| A2 | reliability gate | Does learned joint trust help? |
| A3 | privileged reliability targets | Does supervising the gate with clean pairs help? |
| A4 | keypoint completion | Does repairing untrusted joints help? |
| A5 | lighting-privileged distillation | Does the clean teacher help? |
| A6 | illumination FiLM (full model) | Does lighting conditioning help? |

## Things to report honestly

- MediaPipe gives one detection score per hand, not per joint. Per-joint reliability comes from the
  gate (temporal dynamics + lighting + privileged targets). Say this in the method section.
- The degradations are synthetic. Validate that the resulting keypoint failures look like real
  ones (the failure analysis helps), and add a small real-lighting test set if you can.
- The ST-GCN / LSTM / Transformer baselines are re-implementations trained on the same keypoints
  and data; for published RGB methods, quote their reported clean numbers and label them as reported.
- Keypoints are extracted at half frame rate (`--stride 2`) and frames are resized to 640 px width.

## Test without INCLUDE

```bash
python tests/make_synthetic.py --out /tmp/lux_synth
python train.py --index /tmp/lux_synth/index.csv --kp /tmp/lux_synth/kp --out /tmp/run --epochs 3 --gate --gate_sup --complete
```
