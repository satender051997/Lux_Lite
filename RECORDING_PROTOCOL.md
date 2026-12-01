# Real-lighting recording protocol (test set only)

Goal: show that the results on synthetic INCLUDE-Lux hold in real rooms. These videos are used for
testing only; nothing is trained or tuned on them.

## 1. Before recording
- Get written informed consent from every signer (template from your ethics committee), and ethics
  approval if your institution requires it for video of people. Record the approval number for the paper.
- Signers: 4 to 5 people who sign ISL fluently (Deaf signers or trained interpreters preferred).
- Signs: run `python scripts/make_real_index.py --suggest 25` and use exactly those 25 sign names as
  folder names. They are spread across INCLUDE categories.

## 2. Camera
- A phone on a tripod or stand, landscape, 1080p, 30 fps. Same phone for everything if possible.
- Signer framed from the top of the head to the waist, both hands visible at full arm span.
- Camera about 1.5 to 2 m away at chest height. Do not use the front (selfie) camera mirror mode.
- Leave auto-exposure ON (that is how users record). Turn off beauty filters and HDR video if you can.

## 3. The four lighting conditions (same signer, same place, same session if possible)
| Folder | How to set it up | Check |
|---|---|---|
| `normal` | Ordinary indoor room light, lights on, curtains as usual | Face and hands clearly visible |
| `dim` | Evening room with only one weak lamp or a phone torch pointed at the wall | Hands visible to a person but grainy on the phone screen |
| `backlight` | Signer stands in front of a bright window (daytime) or a bright lamp behind them; no light in front | Signer looks dark against a bright background |
| `bright` | Strong direct light on the signer: sunlight through a window onto them, or a bright lamp close in front | Face and hands look washed out, some areas pure white |

Take one 2-second photo of each set-up and keep it: it goes in the paper's supplementary material.

## 4. Recording
- Each signer performs each of the 25 signs once per condition (add a second take if time allows).
  That is 25 x 4 = 100 short clips per signer, about 30 to 40 minutes.
- Start each clip with hands down, sign once, hands down again. One sign per file.
- Keep the clothing the same across conditions; avoid gloves, rings and long sleeves covering the hands.

## 5. Folder layout (exactly this)
```
real_lighting/<condition>/<signer>/<sign>/<take>.mp4
real_lighting/backlight/S03/good morning/take1.mp4
```
condition = normal | dim | backlight | bright; signer = S01, S02, ...; sign = name from --suggest.

## 6. Run the test
```
python scripts/make_real_index.py --root real_lighting      # checks names and counts
python run_real.py                                          # extraction + evaluation (a few hours)
```
Upload `results\real\report.md`. The IAKE-route rule and the IAKE-learn router are frozen from the
INCLUDE validation split before this test, so the result is an honest out-of-domain check.
