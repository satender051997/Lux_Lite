"""
INCLUDE-Lux keypoint files -> HWGATE input.

HWGATE (Patra et al., 2025) uses 29 2D keypoints per frame: 9 body points (nose, both eyes, shoulders,
elbows, wrists) and 10 points per hand (MediaPipe hand joints 0, 4, 5, 8, 9, 12, 13, 16, 17, 20), arranged
into four 16-point windows. Our extraction stores 7 body joints (no eyes), so the two eye slots repeat the
nose. Everything else follows the official code: missing-hand spline interpolation (HandCorrection), the
nose/shoulder normalisation, the training augmentations and the window layout. The transforms below are
ported from hwgat/dataTransform.py (MIT License, Copyright (c) 2024 Suvajit Patra); the only functional
change is a fallback in the normalisation for videos where no frame has both shoulders and the nose
(possible under severe degradation), where the official code would crash.
"""
import os
import random

import numpy as np
import torch
from scipy import interpolate
from torch.utils.data import Dataset

from ..degrade import random_train_condition

HAND_SUBSET = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20]
# our pose order: 0 nose, 1 L shoulder, 2 R shoulder, 3 L elbow, 4 R elbow, 5 L wrist, 6 R wrist
BODY_FROM_OURS = [0, 0, 0, 1, 2, 3, 4, 5, 6]          # HWGATE body slots 0..8 (eyes -> nose)
LEFT_SLICE, RIGHT_SLICE = [9, 19, 7], [19, 29, 8]     # hand range + wrist used to fill a missing hand
ORIGIN, ANCHORS = 0, [3, 4]                            # nose; shoulders
SRC_LEN = 64


def npz_to_hwgate(d):
    """(T, 29, 2) pixel coordinates; undetected points are 0, as in the official pipeline."""
    hands, hs = d["hands"], d["hand_score"]
    pose, pv = d["pose"], d["pose_vis"]
    T = hands.shape[0]
    out = np.zeros((T, 29, 2), np.float32)
    body = pose[:, BODY_FROM_OURS, :2].copy()
    body[pv[:, BODY_FROM_OURS] <= 0] = 0
    out[:, :9] = body
    for slot, start in ((0, 9), (1, 19)):
        h = hands[:, slot][:, HAND_SUBSET, :2].copy()
        h[hs[:, slot] <= 0] = 0
        out[:, start:start + 10] = h
    return out


# ---------------- transforms (ported from hwgat/dataTransform.py) ----------------
def hand_correction(v, slices, k_spline=2):
    v = v.copy()
    s0, s1, wrist = slices
    if np.sum(v[:, s0:s1]) == 0:
        v[:, s0:s1, :] = v[:, wrist:wrist + 1, :]
        return v
    start = end = 0
    for f in range(len(v)):
        if not v[f, s0:s1].any():
            v[f, s0:s1, :] = v[f, wrist:wrist + 1, :]
        else:
            start = f
            break
    for f in reversed(range(len(v))):
        if not v[f, s0:s1].any():
            v[f, s0:s1, :] = v[f, wrist:wrist + 1, :]
        else:
            end = f
            break
    present = [f for f in range(start, end + 1) if v[f, s0:s1].any()]
    missing = [f for f in range(start, end + 1) if not v[f, s0:s1].any()]
    if missing:
        try:
            for kp in range(s0, s1):
                for c in range(2):
                    tck = interpolate.splrep(present, v[present, kp, c], k=k_spline)
                    v[missing, kp, c] = interpolate.splev(missing, tck)
        except Exception:  # too few frames for a spline: leave as is (official behaviour)
            pass
    return v


def normalise(v, width, height):
    for kp in v:
        if kp[ORIGIN].all() != 0 and kp[ANCHORS[0]].all() != 0 and kp[ANCHORS[1]].all() != 0:
            root = kp[ORIGIN]
            unit = np.linalg.norm(kp[ANCHORS[0]] - kp[ANCHORS[1]])
            left_top = root - 3 * unit
            left_top[1] = root[1] - 2 * unit
            return (v - left_top) / (6 * unit)
    unit = 0.2 * width  # fallback (not in the official code): no frame with nose and both shoulders
    left_top = np.array([width / 2 - 3 * unit, height * 0.3 - 2 * unit], np.float32)
    return (v - left_top) / (6 * unit)


def keypoint_masking(v, prob=0.2):
    n = int(prob * v.shape[0])
    if n > 0:
        v[np.array(sorted(random.sample(range(v.shape[0]), n))), 9:29] = 0.0
    return v


def shear(v, std=0.1):
    origin = np.clip(np.random.normal(0.5, 0.1, size=v.shape[2]), 0, 1)
    x = v - origin
    m = np.eye(2)
    m[0][1] = np.random.normal(0, std)
    x[:, :, :2] = x[:, :, :2] @ m
    return x + origin


def rotate(v, std=0.1):
    origin = np.clip(np.random.normal(0.5, 0.1, size=v.shape[2]), 0, 1)
    a = np.random.normal(0, std)
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (v - origin) @ m + origin


def temporal_augment(v, lo=0.5, hi=1.5):
    r = (hi - lo) * random.uniform(0, 1) + lo
    n = max(2, int(v.shape[0] * r))
    if random.uniform(0, 1) < 0.5:
        idx = sorted(random.sample(range(v.shape[0]), n)) if r <= 1 else sorted(random.choices(range(v.shape[0]), k=n))
    else:
        idx = np.linspace(0, v.shape[0] - 1, n).astype(int)
    return v[np.array(idx)]


def temporal_sample(v, max_len=SRC_LEN, random_shift=False):
    if v.shape[0] <= max_len:
        s = np.clip(np.random.normal(0.5, 0.1), 0, 1) if random_shift else 0.5
        i = int((max_len - v.shape[0]) * s)
        out = np.concatenate([np.full((max_len // 2,) + v.shape[1:], v[0], np.float32),
                              np.full((max_len - max_len // 2,) + v.shape[1:], v[-1], np.float32)])
        out[i:i + v.shape[0]] = v
        return out
    return v[np.linspace(0, v.shape[0] - 1, max_len).astype(int)]


def random_flip(v):
    if random.uniform(0, 1) <= 0.5:
        v[:, :, 0] = -v[:, :, 0] + 1
    return v


WINDOWS = [[0, 1, 2, 3, 5, 7] + list(range(9, 19)), [0, 1, 2, 4, 6, 8] + list(range(19, 29)),
           [0, 1, 2, 3, 5, 7] + list(range(19, 29)), [0, 1, 2, 4, 6, 8] + list(range(9, 19))]


def window_create(v):
    return np.concatenate([v[:, w] for w in WINDOWS], axis=1).astype(np.float32)  # (T, 64, 2)


def hwgate_eval_input(d):
    W, H = [float(x) for x in d["size"]]
    v = npz_to_hwgate(d)
    v = hand_correction(v, LEFT_SLICE)
    v = hand_correction(v, RIGHT_SLICE)
    v = normalise(v, W, H)
    return window_create(temporal_sample(v))


def hwgate_train_input(d):
    W, H = [float(x) for x in d["size"]]
    v = npz_to_hwgate(d)
    v = keypoint_masking(v)
    v = hand_correction(v, LEFT_SLICE)
    v = hand_correction(v, RIGHT_SLICE)
    v = normalise(v, W, H)
    v = rotate(shear(v))
    v = temporal_augment(v)
    v = temporal_sample(v, random_shift=True)
    v = random_flip(v)
    return window_create(v)


def _load(p):
    with np.load(p) as z:
        return {k: z[k] for k in ("hands", "hand_score", "pose", "pose_vis", "size")}


class HWGATETrainDataset(Dataset):
    """Clean copy, or with probability p_deg the frame-aligned degraded copy (same pairing as train.py)."""

    def __init__(self, rows, kp_root, split, classes, train=True, p_deg=0.0):
        self.cls2id = {c: i for i, c in enumerate(classes)}
        self.train, self.p_deg = train, p_deg
        self.items, missing = [], 0
        for r in rows:
            if r["split"] != split or r["label"] not in self.cls2id:
                continue
            pc = os.path.join(kp_root, "clean", f"{r['vid_id']}.npz")
            pd = os.path.join(kp_root, random_train_condition(r["vid_id"]), f"{r['vid_id']}.npz")
            if not os.path.exists(pc) or (p_deg > 0 and not os.path.exists(pd)):
                missing += 1
                continue
            if train:
                self.items.append((_load(pc), _load(pd) if p_deg > 0 else None, self.cls2id[r["label"]]))
            else:  # validation input is deterministic: build it once instead of every epoch
                src = _load(pd) if (p_deg >= 1) else _load(pc)
                self.items.append((hwgate_eval_input(src), None, self.cls2id[r["label"]]))
        if missing:
            print(f"[hwgate] {split}: skipped {missing} videos with missing keypoint files")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, d, y = self.items[i]
        if self.train:
            src = d if (d is not None and random.random() < self.p_deg) else c
            x = hwgate_train_input(src)
        else:
            x = c
        return dict(x=torch.from_numpy(x), y=torch.tensor(y))


class HWGATEEvalDataset(Dataset):
    """One lighting condition of an evaluation split; same interface as luxhand.data.EvalDataset."""

    def __init__(self, rows, kp_root, split, condition, classes, verbose=False):
        self.cls2id = {c: i for i, c in enumerate(classes)}
        self.items = []
        for r in rows:
            if r["split"] != split or r["label"] not in self.cls2id:
                continue
            p = os.path.join(kp_root, condition, f"{r['vid_id']}.npz")
            if os.path.exists(p):
                self.items.append((hwgate_eval_input(_load(p)), self.cls2id[r["label"]], r["vid_id"]))
        if verbose:
            print(f"[hwgate] {split}/{condition}: {len(self.items)} videos")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y, _ = self.items[i]
        z = torch.zeros(1)
        return dict(x=torch.from_numpy(x), conf=z, light=z, y=torch.tensor(y))

    def vid_ids(self):
        return [it[2] for it in self.items]
