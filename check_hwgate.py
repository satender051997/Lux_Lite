"""
Print the training curve of every HWGATE run, to see whether training learned, stalled or broke.

    python check_hwgate.py
"""
import glob
import json
import math
import os

for p in sorted(glob.glob("runs/HWGATE*/history.json")):
    h = json.load(open(p))
    hist, args = h["history"], h["args"]
    print(f"\n=== {os.path.dirname(p)}  ({args.get('epochs')} epochs, batch {args.get('bs')}, "
          f"{h['train_minutes']:.0f} min)")
    nan = [e["epoch"] for e in hist if not math.isfinite(e["loss"])]
    if nan:
        print(f"  LOSS BECAME NaN/inf at epoch {nan[0]}")
    best = max(hist, key=lambda e: e["val_clean"] + e["val_degraded"])
    print(f"  best epoch {best['epoch']}: val clean {best['val_clean']:.3f}, val degraded {best['val_degraded']:.3f}")
    show = {1, 2, 3, 5, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 500, len(hist)}
    for e in hist:
        if e["epoch"] in show:
            print(f"  ep {e['epoch']:3d}  loss {e['loss']:.3f}  val clean {e['val_clean']:.3f}  "
                  f"val degraded {e['val_degraded']:.3f}")
