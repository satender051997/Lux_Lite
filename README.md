# Seeing Hands in Bad Light

Code for the paper **"Seeing hands in bad light: a lighting-robustness benchmark and illumination-adaptive
keypoint extraction for Indian Sign Language recognition"** (submitted).

Satender Singh and Priyanka Mathur (corresponding author), Manipal University Jaipur, India.

<!-- After the first Zenodo release, replace the DOI below and uncomment:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

## What this repository contains

- **INCLUDE-Lux**: a lighting-robustness benchmark for skeleton-based Indian Sign Language (ISL) recognition.
  It re-renders the official INCLUDE split under low light, over-exposure and backlight, each at three
  severities, with a camera model in linear light (sensor noise, clipping, veiling glare) and deterministic
  per-video parameters. Test videos are rendered under all ten conditions; training and validation videos
  get one degraded copy each for augmentation.
- **IAKE** (Illumination-Adaptive Keypoint Extraction): a front end between the camera and the pose
  estimator. It changes neither the pose estimator (MediaPipe) nor the recogniser and needs no retraining.
  - **IAKE-safe** keeps the plain pipeline's output wherever a hand is found and recovers missing hands from
    enhanced copies of the frame, so it never detects fewer hands than the plain pipeline.
  - **IAKE-route** sends a video to full-frame enhancement when a three-threshold rule on its lighting
    statistics fires.
  - **IAKE-learn** replaces the rule with a gradient-boosted router that predicts the accuracy gain.

  Both routers are calibrated on the validation split only; the test set was used once.

## Main results

Official INCLUDE split (262 signs), top-1 accuracy (%), mean of three seeds. "Bad light" is the mean over the
nine INCLUDE-Lux conditions.

| Recogniser | Clean | Bad light, plain | Bad light, IAKE-learn |
|---|---|---|---|
| A0 (clean-trained) | 92.77 | 45.61 | 52.17 |
| A1 (degradation augmentation) | 90.32 | 60.73 | 67.04 |
| Transformer | 93.14 | 60.22 | 66.98 |
| ST-GCN | 87.09 | 61.13 | 67.17 |
| HWGATE, clean-trained (our pipeline) | 92.77 | 50.28 | 56.98 |
| HWGATE + degradation augmentation | 86.07 | 56.25 | 63.07 |

- IAKE-learn raises bad-light accuracy of all seven recognisers tested by 6.0 to 6.8 points, with clean-video
  changes between -0.9 and +0.3 points; significant in 21 of 21 runs (per-seed McNemar tests).
- HWGATE was not used to calibrate either router, so it also tests transfer to an unseen recogniser.
- Always-on enhancement does not work: Zero-DCE++ lowers bad-light accuracy by 4.9 to 6.7 points.

The HWGATE numbers come from our keypoint pipeline and training schedule. They are not a reproduction of the
published 98.28% (Patra et al., 2025), which uses MediaPipe Holistic and pre-training on 40,033 further videos.

## Repository layout

| Path | Contents |
|---|---|
| `luxhand/degrade.py` | INCLUDE-Lux corruption model (low light, over-exposure, backlight) |
| `luxhand/enhance.py` | Enhancement operators, lighting descriptor, IAKE-safe |
| `luxhand/route.py` | IAKE-route rules |
| `learned_route.py` | IAKE-learn router (calibration on validation, held-out lighting test) |
| `luxhand/models.py`, `train.py` | Project recognisers (A0-A6, BiLSTM, Transformer, ST-GCN) |
| `luxhand/hwgate/`, `train_hwgate.py`, `run_hwgate.py` | HWGATE network and data transforms from the authors' code (MIT licence, see `LICENSE_HWGATE.txt`) and our training script |
| `scripts/extract.py` | MediaPipe Tasks keypoint extraction, plain or with IAKE / enhancement |
| `scripts/official_split.py`, `official_split/` | Official INCLUDE train/val/test lists (from AI4Bharat, MIT licence) |
| `run_official.py`, `run_iake.py`, `route_iake.py`, `heldout_route.py` | Experiment pipelines |
| `evaluate.py`, `analyze_failures.py`, `gate_analysis.py`, `fewshot.py` | Evaluation, failure analysis, ablation analyses |
| `make_extra_figures.py` | Training curves, accuracy vs severity, confusion matrices, ROC / top-k, example frames |
| `paper/` | `data.py` (every number in the paper, with its source report), `tables.py`, `make_figs.py` |
| `results_summary/` | Result reports and CSVs behind the paper's tables, the calibrated IAKE-learn router and the chosen rule thresholds |
| `docs/` | Supplementary Material (PDF), step-by-step Windows / VS Code guide, development notes |
| `RECORDING_PROTOCOL.md`, `run_real.py` | Protocol and scripts for a real-lighting test set (future work) |

## Setup

Python 3.10 or 3.11; one NVIDIA GPU recommended for training (keypoint extraction runs on the CPU).

```bash
pip install -r requirements.txt          # install the CUDA build of PyTorch first if you have a GPU
python download_models.py                # MediaPipe model files and Zero-DCE++ weights
python setup_check.py                    # checks libraries and GPU
```

Download INCLUDE from its authors ([Zenodo record 4010759](https://zenodo.org/records/4010759)) and unzip all
categories into one folder (`INCLUDE/<Category>/<N. word>/<video>.MOV`). The videos, extracted keypoints and
model checkpoints are not redistributed here. Beginners can follow `docs/GUIDE_VSCODE.md`.

## Reproducing the paper

Every step is resumable: if it stops, run the same command again.

```bash
# 1. Keypoints, project recognisers (3 seeds), failure analysis and ablation on the official split
python run_official.py --include_root /path/to/INCLUDE

# 2. IAKE v1 / IAKE-safe / always-on baselines on the test split
python run_iake.py --methods iake,iake_safe,gamma_clahe,zerodce

# 3. IAKE-route: rule chosen on validation, applied once to test; held-out lighting test
python route_iake.py
python heldout_route.py

# 4. HWGATE (600 epochs, batch 32, warm-up + cosine; clean-trained and degradation-trained)
python run_hwgate.py --long

# 5. IAKE-learn: learned router, test evaluation and held-out lighting test
python learned_route.py

# 6. Extra figures (training curves, confusion matrices, ROC / top-k, example frames)
python make_extra_figures.py --include_root /path/to/INCLUDE
```

Reports are written to `results/` (for example `results/route/learned_report.md`); the versions used in the
paper are in `results_summary/`. Rebuild the paper's tables and figures with
`python paper/tables.py out_tables` and `python paper/make_figs.py out_figs`.

## Limitations

- INCLUDE-Lux is synthetic. A real-lighting test set is future work (`RECORDING_PROTOCOL.md`).
- Both routers were calibrated on the same three lighting types as the test set; IAKE-safe needs no calibration.
- One pose estimator (MediaPipe Tasks) and one dataset (INCLUDE); the keypoints exclude the face.
- INCLUDE does not release signer identities, so no claim of signer independence is made.

## Privacy

Do not publish raw INCLUDE frames. Example frames in the paper have the signer's face blurred.

## Licence

Code in this repository: MIT licence (see `LICENSE`). Third-party parts keep their own licences:
HWGATE code (`luxhand/hwgate/LICENSE_HWGATE.txt`) and the INCLUDE split lists
(`official_split/LICENSE_AI4Bharat_INCLUDE.txt`). The INCLUDE videos are subject to their authors' licence.

## Citation

If you use this code or INCLUDE-Lux, please cite the paper (see `CITATION.cff`; details will be updated on
publication).

## Contact

Priyanka Mathur (corresponding author): priyanka.mathur@jaipur.manipal.edu
