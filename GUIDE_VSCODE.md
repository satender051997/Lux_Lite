# LUX-Hand Lite: Step-by-Step Guide for VS Code (Beginner)

This guide assumes **Windows 10/11 with an NVIDIA GPU**. Linux commands are given where they differ.
Follow the steps in order. Do not skip Step 7 (the check) or Step 9 (the quick test).

Commands go in the **VS Code terminal** (menu **Terminal → New Terminal**). Type or paste one command,
press Enter, and wait until it finishes before the next one.

---

## Part A — One-time setup (about 1 hour)

### Step 1. Check your GPU driver

Open **Command Prompt** (Windows key → type `cmd` → Enter) and run:

```
nvidia-smi
```

You should see a table with your GPU name and a **CUDA Version** in the top-right corner (for example
`12.6`). Write that number down.

- If you get "not recognized": install the latest driver from the NVIDIA website
  (search "NVIDIA driver download"), restart the computer, and try again.

### Step 2. Install Python 3.11

1. Go to python.org → Downloads → pick **Python 3.11.x** for Windows (64-bit installer).
2. Run the installer. **Tick "Add python.exe to PATH"** on the first screen, then click "Install Now".
3. Do **not** use Python 3.13 or newer: MediaPipe does not support it.

### Step 3. Install VS Code and the Python extension

1. Install VS Code from code.visualstudio.com.
2. Open VS Code → click the **Extensions** icon on the left (four squares) → search **Python** →
   install the one published by **Microsoft**.

### Step 4. Open the project

1. Unzip `lux_hand_lite.zip` to a **short path without spaces**, e.g. `D:\lux_hand_lite`.
2. In VS Code: **File → Open Folder…** → choose `D:\lux_hand_lite` → click "Yes, I trust the authors".
3. Open a terminal: **Terminal → New Terminal**. The prompt should end in `D:\lux_hand_lite>`.

### Step 5. Create a virtual environment and install the libraries

A virtual environment keeps this project's libraries separate from everything else.

```
py -3.11 -m venv .venv
.venv\Scripts\activate
```
(Linux: `python3.11 -m venv .venv` then `source .venv/bin/activate`)

Your prompt now starts with `(.venv)`. **Every time you open a new terminal, run the activate line
again.**

- If activation says "running scripts is disabled": run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and activate again.

Tell VS Code to use this environment: press **Ctrl+Shift+P** → type **Python: Select Interpreter** →
choose the one that shows `.venv`.

**Install PyTorch with GPU support. This is the most important step.**
1. Go to pytorch.org → "Get Started".
2. Select: **Stable**, **Windows** (or Linux), **Pip**, **Python**, and a **CUDA** version that is
   **equal to or lower than** the CUDA Version from Step 1.
3. Copy the command it shows and run it. It looks like this (the exact numbers may differ):
   ```
   pip install torch --index-url https://download.pytorch.org/whl/cu126
   ```

Then install everything else:
```
pip install -r requirements.txt
```

### Step 6. Download the MediaPipe models

```
python download_models.py
```
If the download fails, the script prints two links: open them in your browser and save the files into
the `models` folder with the names shown.

### Step 7. Check everything

```
python setup_check.py
```
Every line must say `[OK]` or `[WARN]`. It also runs a real training step on your GPU and prints a
**recommended batch size**; write it down (use it as `--bs` in Step 12).

- `[FAIL] PyTorch cannot see a CUDA GPU` → you installed the CPU version of PyTorch. Run
  `pip uninstall torch -y`, then repeat the PyTorch command from Step 5.

### Step 8. Download INCLUDE

1. Search the web for **"INCLUDE Indian Lexicon Sign Language Dataset Zenodo"** (published by
   AI4Bharat with the ACM Multimedia 2020 paper).
2. Download all category zip files and extract them into one folder, e.g. `D:\datasets\INCLUDE`, so it
   looks like:
   ```
   D:\datasets\INCLUDE\Adjectives\1. loud\MVI_xxxx.MOV
   D:\datasets\INCLUDE\Animals\...
   ```
3. If the dataset page provides official **train/test split files**, download them too (see Step 10).

---

## Part B — Quick test (about 15 minutes)

### Step 9. Test the whole pipeline on 20 videos

This catches problems before the long runs.

```
python run_day1.py --include_root "D:\datasets\INCLUDE" --limit 20
python run_day2.py --quick --index data/index_limited.csv
```

It should end with `DAY 2 COMPLETE`. The numbers will be meaningless (only 20 videos and 2 epochs);
this is just a test.

**Then delete the test results** (quick tests now use separate folders, so this is just tidying):
```
Remove-Item -Recurse -Force runs_quick, results_quick, data\index_limited.csv -ErrorAction SilentlyContinue
```
(Linux: `rm -rf runs_quick results_quick data/index_limited.csv`)
Keep the `data\kp` folder: the keypoints already extracted are reused.

---

## Part C — Day 1: data (runs overnight)

### Step 10. Extract everything

Before starting, set Windows to **never sleep** (Settings → System → Power → Screen and sleep → Never)
and keep the laptop plugged in.

With the official split (recommended; the split files must list one relative video path per line,
e.g. `Adjectives/1. loud/MVI_5177.MOV`):
```
python run_day1.py --include_root "D:\datasets\INCLUDE" --train_list train.txt --test_list test.txt
```
Without official split files:
```
python run_day1.py --include_root "D:\datasets\INCLUDE"
```

You will see progress lines with an ETA, like:
`[extract] 1250/15400  fails=0  elapsed=42.0m  eta=470.3m`

- If the computer stops or restarts, **run the same command again**: finished videos are skipped.
- A few `fails` are normal (damaged videos). They are listed in `data\kp\extract_log.txt`.

### Step 11. Check the failure analysis (5 minutes, important)

Open `results\failure_analysis\summary.csv` (VS Code shows it as a table) and
`failure_analysis.png`. Look at `hand_detect_rate`:
- It should drop clearly from `clean` to the level-3 conditions. **Send me this file** before Day 2 if
  you are unsure; it decides how strong the paper's claim is.

---

## Part D — Day 2: training and results

### Step 12. Train and evaluate everything

```
python run_day2.py --bs 64
```
(use the batch size from Step 7)

The first training run shows lines like:
```
[ep   1] loss=5.123 ce=4.980 ... | val clean=0.120 deg=0.080 *
```
A `*` means a new best model was saved. Time how long the first run takes and multiply by about 33
runs to estimate the total. If it is too long, use one seed:
```
python run_day2.py --bs 64 --seeds 0
```
To watch the GPU while training, open a second terminal and run `nvidia-smi -l 5`.
If the computer restarts, run the same command again: finished runs are skipped.

### Step 13. Your results

| File | What it is |
|---|---|
| `results\validation_report.md` | **Automatic check of every publishability criterion, with a verdict. Read this first.** |
| `results\table.md` | Ablation (A0–A6) and baseline table, mean ± std over seeds |
| `results\mcnemar_A6_vs_A1.txt` | Is the full model significantly better than augmentation alone? |
| `results\gate_analysis\gate_vs_mediapipe.png` | Does the learned reliability detect wrong keypoints better than MediaPipe's own score? (proof for the "silent failure" claim) |
| `results\fewshot.csv` | Few-shot results (proto vs rw_proto) |
| `results\failure_analysis\` | How lighting breaks hand detection |
| `runs\<name>\history.json` | Training curves and training time |

Open `table.md` in VS Code and press **Ctrl+Shift+V** to see it as a formatted table.

---

## Part E — Day 3: IAKE experiments (the revised paper)

### Step 14. Repair seed 0 (the quick-test leftovers)

Delete every seed-0 run folder, keep the old results aside, then rerun Day 2 (PowerShell):
```
Remove-Item -Recurse -Force runs\*_s0
Rename-Item results results_old
python run_day2.py --seeds 0,1,2 --bs 64
```
Seeds 1 and 2 are skipped automatically; stale rows are replaced in the tables.

### Step 15. Run IAKE on the test videos (overnight)

```
python run_iake.py --methods iake,gamma_clahe
```
It re-extracts only the test videos (IAKE and one fixed baseline), then evaluates the models you
already trained. Result: `results\iake\report.md`.

### Step 16. Real-image check (15 minutes)

Download the Sign Language Digits Dataset from GitHub (ardamavi/Sign-Language-Digits-Dataset, green
"Code" button → Download ZIP), unzip it, then:
```
python scripts/iake_image_benchmark.py --images "D:\datasets\Sign-Language-Digits-Dataset-master\Dataset" --n 300
```
Result: `results\iake_image\summary.csv`. My run of the same test is in `evidence\`.

### Step 17. Upload for the final check

`results\iake\report.md`, `results\validation_report.md`, `results\fewshot.csv`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not recognized | Reinstall Python with "Add to PATH" ticked, then restart VS Code |
| `(.venv)` missing from the prompt | Run `.venv\Scripts\activate` again in this terminal |
| `No CUDA GPU found by PyTorch` | Step 7 fix: reinstall PyTorch with the CUDA command |
| `CUDA out of memory` | Use a smaller batch: `--bs 32` (or 16) |
| Errors mentioning `DataLoader worker` or `pickle` | Add `--workers 0` |
| Loss becomes `nan` | Add `--no_amp` to the train command, or rerun that run |
| MediaPipe fails to install | You are not on Python 3.9–3.12; redo Step 2 and Step 5 |
| Extraction very slow or the PC freezes | Use fewer processes: `--workers 4` |
| `cannot open video` in extract_log.txt | That video file is damaged or uses an unusual codec; a few are fine |
| Results table has duplicate rows | Rename `results` to `results_old` and rerun Day 2 (finished trainings are kept) |
| `rmdir /s /q` gives an error | You are in PowerShell: use `Remove-Item -Recurse -Force <folder>` |

---

## What each file does

| File | Purpose |
|---|---|
| `setup_check.py` | Checks Python, libraries, GPU, models |
| `download_models.py` | Downloads the MediaPipe hand and pose models |
| `run_day1.py` | Runs all Day 1 steps in order |
| `run_day2.py` | Runs all Day 2 steps in order |
| `scripts/make_index.py` | Lists videos, labels and train/val/test split |
| `scripts/extract.py` | Degrades frames and extracts keypoints with MediaPipe (parallel, resumable) |
| `luxhand/degrade.py` | The lighting corruptions (INCLUDE-Lux) |
| `luxhand/data.py` | Loads keypoints, normalises them to the body, pairs clean/degraded copies |
| `luxhand/models.py` | The LUX-Hand model (gate, completion, FiLM, encoder) and the baselines |
| `train.py` | Trains one model; all ablation switches are flags |
| `evaluate.py` | Tests one model on all 10 lighting conditions |
| `summarize.py` | Builds the mean ± std tables |
| `compare.py` | McNemar significance test |
| `analyze_failures.py` | How MediaPipe fails under each condition |
| `gate_analysis.py` | Learned reliability vs MediaPipe score (silent-failure proof) |
| `fewshot.py` | Cross-illumination few-shot evaluation (proto, part_proto, rw_proto) |
| `luxhand/enhance.py` | IAKE: enhancement operators and the adaptive policy |
| `run_iake.py` | Day 3: IAKE extraction, evaluation and report |
| `scripts/iake_image_benchmark.py` | Real-detector test of IAKE on hand photographs |
| `tests/make_synthetic.py` | Fake data for testing the code without INCLUDE |
