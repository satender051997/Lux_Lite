"""
Real-detector evidence for IAKE on real hand photographs.

For each image: apply each INCLUDE-Lux lighting condition, then each extraction method
(none, fixed operators, IAKE), run MediaPipe hand detection, and compare with the detection on the
clean image.

Metrics per (condition, method):
  detect      fraction of images with a detected hand
  accurate    fraction of images whose clean detection exists AND the method's detection lies within
              10% of the clean hand's bounding-box diagonal (mean over 21 landmarks) — counts only
              correct recoveries, not spurious detections
  error       mean normalised landmark error over images detected in both

Works with either MediaPipe API:
  * Tasks API (mediapipe >= 0.10.x, needs models/hand_landmarker.task)
  * legacy mp.solutions.hands (mediapipe <= 0.10.14, models bundled)

  python scripts/iake_image_benchmark.py --images path/to/hand/images --n 400 --out results/iake_image
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from luxhand.degrade import Degrader, lighting_descriptor, ALL_CONDITIONS  # noqa
from luxhand.enhance import apply_operator, IAKEPolicy  # noqa

FIXED = ["gamma", "clahe", "gamma_clahe", "retinex"]


class HandDetector:
    def __init__(self, model_path, min_conf=0.3):
        import mediapipe as mp
        self.mp = mp
        if hasattr(mp, "solutions"):
            self.kind = "legacy"
            self.h = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                              min_detection_confidence=min_conf)
        else:
            from mediapipe.tasks.python import BaseOptions, vision
            self.kind = "tasks"
            self.h = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path), running_mode=vision.RunningMode.IMAGE,
                num_hands=2, min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf))

    def __call__(self, rgb):
        """returns (21,2) pixel landmarks of the most confident hand, or None"""
        H, W = rgb.shape[:2]
        if self.kind == "legacy":
            r = self.h.process(rgb)
            if not r.multi_hand_landmarks:
                return None
            best = int(np.argmax([h.classification[0].score for h in r.multi_handedness]))
            lms = r.multi_hand_landmarks[best].landmark
        else:
            r = self.h.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            if not r.hand_landmarks:
                return None
            best = int(np.argmax([h[0].score for h in r.handedness]))
            lms = r.hand_landmarks[best]
        return np.array([(l.x * W, l.y * H) for l in lms], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--size", type=int, default=320, help="resize images to this width")
    ap.add_argument("--hand_model", default="models/hand_landmarker.task")
    ap.add_argument("--out", default="results/iake_image")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.images, "**", "*.*"), recursive=True))
    files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    rng = np.random.default_rng(a.seed)
    files = list(rng.choice(files, min(a.n, len(files)), replace=False))
    det = HandDetector(a.hand_model)
    print(f"[bench] {len(files)} images, detector={det.kind}", flush=True)

    methods = ["none"] + FIXED + ["iake"]
    recs, t0 = [], time.time()
    for i, f in enumerate(files):
        img = cv2.imread(f)
        if img is None:
            continue
        h, w = img.shape[:2]
        img = cv2.resize(img, (a.size, int(round(h * a.size / w))), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ref = det(rgb)  # clean reference
        diag = None
        if ref is not None:
            x0, y0 = ref.min(0); x1, y1 = ref.max(0)
            diag = max(float(np.hypot(x1 - x0, y1 - y0)), 1.0)
        vid = os.path.basename(f)
        for cond in ALL_CONDITIONS:
            deg = Degrader(cond, vid)(rgb)
            light = lighting_descriptor(deg)
            for m in methods:
                tries = 1
                if m == "none":
                    out = det(deg)
                elif m in FIXED:
                    out = det(apply_operator(m, deg, light))
                else:
                    pol, out, tries = IAKEPolicy(max_tries=3), None, 0
                    for name in pol.candidates(light):
                        tries += 1
                        out = det(apply_operator(name, deg, light))
                        if out is not None:
                            pol.success(name); break
                err = float(np.linalg.norm(out - ref, axis=1).mean() / diag) if (out is not None and ref is not None) else np.nan
                recs.append(dict(image=vid, condition=cond, method=m, clean_detected=ref is not None,
                                 detected=out is not None, error=err,
                                 accurate=(ref is not None and out is not None and err < 0.10), tries=tries))
        if (i + 1) % 25 == 0:
            print(f"[bench] {i+1}/{len(files)}  {(time.time()-t0)/60:.1f} min", flush=True)

    df = pd.DataFrame(recs)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    base = df[df.clean_detected]
    summ = df.groupby(["condition", "method"]).agg(detect=("detected", "mean"), tries=("tries", "mean")).join(
        base.groupby(["condition", "method"]).agg(accurate=("accurate", "mean"), error=("error", "mean")))
    summ = summ.reset_index()
    summ["condition"] = pd.Categorical(summ["condition"], ALL_CONDITIONS, ordered=True)
    summ["method"] = pd.Categorical(summ["method"], methods, ordered=True)
    summ = summ.sort_values(["condition", "method"])
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    piv = summ.pivot(index="condition", columns="method", values="accurate") * 100
    piv.to_csv(os.path.join(a.out, "accurate_pivot.csv"))
    print("\nAccurate hand recovery (% of clean-detectable images):")
    print(piv.round(1).to_string())
    print(f"\n[bench] clean-detectable images: {int(df[df.condition=='clean'].groupby('image').clean_detected.first().sum())}"
          f"/{df.image.nunique()}  -> {a.out}")


if __name__ == "__main__":
    main()
