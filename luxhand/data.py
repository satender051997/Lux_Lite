"""
Datasets for LUX-Hand Lite.

Joint layout (J = 49):
  0-20   signer's left hand  (MediaPipe hand order)
  21-41  signer's right hand
  42-48  nose, L shoulder, R shoulder, L elbow, R elbow, L wrist, R wrist

Coordinates are normalised per video to a signer-centred frame:
  origin = median mid-shoulder point, unit = median shoulder width.
Hand locations therefore stay relative to the body, which matters in ISL.
"""
import csv
import os
import numpy as np
import torch
from torch.utils.data import Dataset

from .degrade import DEGRADED_CONDITIONS, random_train_condition, LIGHT_DIM

J_HAND = 21
J = 2 * J_HAND + 7
LH = list(range(0, 21))
RH = list(range(21, 42))
BODY = list(range(42, 49))
FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]


def read_index(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def load_classes(index_rows, classes_file=None):
    if classes_file:
        with open(classes_file) as f:
            return [l.strip().lower() for l in f if l.strip()]
    return sorted({r["label"] for r in index_rows})


def load_npz(path):
    """Load one extracted file (path, or an already-loaded dict of arrays) and return
    normalised (x (T,J,3), conf (T,J), light (T,5))."""
    d = np.load(path) if isinstance(path, (str, os.PathLike)) else path
    hands, hs = d["hands"].astype(np.float32), d["hand_score"].astype(np.float32)
    pose, pv = d["pose"].astype(np.float32), d["pose_vis"].astype(np.float32)
    light = d["light"].astype(np.float32)
    W, H = [float(v) for v in d["size"]]
    T = hands.shape[0]

    x = np.zeros((T, J, 3), np.float32)
    conf = np.zeros((T, J), np.float32)
    x[:, LH], x[:, RH] = hands[:, 0], hands[:, 1]
    conf[:, LH] = hs[:, 0:1]
    conf[:, RH] = hs[:, 1:2]
    x[:, BODY, :2] = pose[:, :, :2]  # pose z is too noisy; keep 0
    conf[:, BODY] = pv

    sh_ok = (pv[:, 1] > 0.3) & (pv[:, 2] > 0.3)
    if sh_ok.sum() >= 1:
        mid = (pose[sh_ok, 1, :2] + pose[sh_ok, 2, :2]) / 2
        center = np.median(mid, axis=0)
        scale = float(np.median(np.linalg.norm(pose[sh_ok, 1, :2] - pose[sh_ok, 2, :2], axis=1)))
        scale = max(scale, 0.05 * W)
    else:
        center, scale = np.array([W / 2, H / 2], np.float32), 0.35 * W

    x[..., :2] = (x[..., :2] - center) / scale
    x[..., 2] = x[..., 2] / scale
    x[conf <= 0] = 0.0
    return x, conf, light


def sample_indices(T0, T, train, rng):
    if train:
        # random speed (0.8x-1.2x coverage) and offset
        span = min(T0, max(2, int(round(T0 * rng.uniform(0.8, 1.0)))))
        start = rng.integers(0, T0 - span + 1)
        idx = np.linspace(start, start + span - 1, T)
        idx = idx + rng.uniform(-0.5, 0.5, size=T)
        return np.clip(np.round(idx), 0, T0 - 1).astype(np.int64)
    return np.clip(np.round(np.linspace(0, T0 - 1, T)), 0, T0 - 1).astype(np.int64)


def spatial_augment(xs, confs, rng):
    """Same random similarity transform for every array in xs (keeps pairs aligned)."""
    ang = np.deg2rad(rng.uniform(-10, 10))
    s = rng.uniform(0.9, 1.1)
    t = rng.uniform(-0.1, 0.1, size=2)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32) * s
    out = []
    for x, c in zip(xs, confs):
        y = x.copy()
        y[..., :2] = y[..., :2] @ R.T + t
        y[..., 2] *= s
        y[c <= 0] = 0.0
        out.append(y)
    return out


def kinematic_mask(x, conf, rng):
    """Illumination-like structured dropout: a finger, a whole hand burst, or fingertips."""
    x, conf = x.copy(), conf.copy()
    T = x.shape[0]
    hand = LH if rng.random() < 0.5 else RH
    r = rng.random()
    if r < 0.4:  # one finger for a time window
        f = FINGERS[rng.integers(5)]
        j = [hand[k] for k in f]
        t0 = rng.integers(0, T); t1 = min(T, t0 + rng.integers(T // 4, T))
        conf[t0:t1, j] = 0
    elif r < 0.8:  # whole hand burst
        t0 = rng.integers(0, T); t1 = min(T, t0 + rng.integers(4, max(5, T // 3)))
        conf[t0:t1, hand] = 0
    else:  # all fingertips
        j = [hand[k] for k in (4, 8, 12, 16, 20)]
        t0 = rng.integers(0, T); t1 = min(T, t0 + rng.integers(T // 4, T))
        conf[t0:t1, j] = 0
    x[conf <= 0] = 0.0
    return x, conf


class PairedTrainDataset(Dataset):
    """Returns aligned (student, clean-teacher) views of the same video.

    p_deg   : probability that the student view is the degraded copy (0 = clean-only training)
    p_kmask : probability of structured kinematic masking on the student view
    """

    def __init__(self, index_rows, kp_root, split, classes, T=64, train=True, p_deg=0.0,
                 p_kmask=0.0, seed=0):
        self.T, self.train, self.p_deg, self.p_kmask = T, train, p_deg, p_kmask
        self.cls2id = {c: i for i, c in enumerate(classes)}
        self.rng = np.random.default_rng(seed)
        self.items = []
        missing = 0
        for r in index_rows:
            if r["split"] != split or r["label"] not in self.cls2id:
                continue
            vid = r["vid_id"]
            pc = os.path.join(kp_root, "clean", f"{vid}.npz")
            dcond = random_train_condition(vid) if split != "test" else None
            pd = os.path.join(kp_root, dcond, f"{vid}.npz") if dcond else None
            if not os.path.exists(pc) or (pd and not os.path.exists(pd)):
                missing += 1
                continue
            xc, cc, lc = load_npz(pc)
            if pd:
                xd, cd, ld = load_npz(pd)
                n = min(len(xc), len(xd))
                xc, cc, lc, xd, cd, ld = xc[:n], cc[:n], lc[:n], xd[:n], cd[:n], ld[:n]
            else:
                xd, cd, ld = xc, cc, lc
            self.items.append((xc, cc, lc, xd, cd, ld, self.cls2id[r["label"]], vid))
        if missing:
            print(f"[data] {split}: skipped {missing} videos with missing keypoint files")
        print(f"[data] {split}: {len(self.items)} videos, {len(classes)} classes")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rng = self.rng if self.train else np.random.default_rng(i)
        xc, cc, lc, xd, cd, ld, y, _ = self.items[i]
        idx = sample_indices(len(xc), self.T, self.train, rng)
        xc, cc, lc = xc[idx], cc[idx], lc[idx]
        xd, cd, ld = xd[idx], cd[idx], ld[idx]
        use_deg = rng.random() < self.p_deg
        xs, cs, ls = (xd, cd, ld) if use_deg else (xc, cc, lc)
        if self.train:
            xs, xc = spatial_augment([xs, xc], [cs, cc], rng)
            if self.p_kmask > 0 and rng.random() < self.p_kmask:
                xs, cs = kinematic_mask(xs, cs, rng)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return dict(x=f(xs), conf=f(cs), light=f(ls), x_clean=f(xc), conf_clean=f(cc), light_clean=f(lc),
                    y=torch.tensor(y), is_deg=torch.tensor(float(use_deg)))


class EvalDataset(Dataset):
    """Test-time dataset for one lighting condition."""

    def __init__(self, index_rows, kp_root, split, condition, classes, T=64, verbose=True):
        self.T = T
        self.cls2id = {c: i for i, c in enumerate(classes)}
        self.items = []
        for r in index_rows:
            if r["split"] != split or r["label"] not in self.cls2id:
                continue
            p = os.path.join(kp_root, condition, f"{r['vid_id']}.npz")
            if os.path.exists(p):
                x, c, l = load_npz(p)
                self.items.append((x, c, l, self.cls2id[r["label"]], r["vid_id"]))
        if verbose:
            print(f"[data] {split}/{condition}: {len(self.items)} videos")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, c, l, y, _ = self.items[i]
        idx = sample_indices(len(x), self.T, False, None)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return dict(x=f(x[idx]), conf=f(c[idx]), light=f(l[idx]), y=torch.tensor(y))

    def vid_ids(self):
        return [it[4] for it in self.items]
