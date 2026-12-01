"""
Physics-inspired lighting degradation engine for INCLUDE-Lux.

Three corruption types x three severity levels (1 = mild, 3 = severe):
  lowlight   : exposure reduction in linear space + Poisson-Gaussian sensor noise
               + per-video colour cast + 8-bit quantisation
  overexpose : exposure gain in linear space + highlight clipping + veiling glare
  backlight  : strong light source behind the signer + auto-exposure darkening
               of the foreground + lens flare veil

All randomness that should be constant within a video (colour cast, glow position)
is drawn once per (video_id, condition); sensor noise is drawn per frame.

Also provides `lighting_descriptor`, the cheap per-frame illumination descriptor
used by the reliability gate (computed on the frame the model actually sees).
"""
import hashlib
import numpy as np
import cv2

CONDITION_TYPES = ["lowlight", "overexpose", "backlight"]
LEVELS = [1, 2, 3]
DEGRADED_CONDITIONS = [f"{t}_{l}" for t in CONDITION_TYPES for l in LEVELS]
ALL_CONDITIONS = ["clean"] + DEGRADED_CONDITIONS
LIGHT_DIM = 5  # size of lighting descriptor

# Severity parameters
_LOWLIGHT = {1: dict(k=0.25, a=0.002, b=0.002),
             2: dict(k=0.10, a=0.004, b=0.004),
             3: dict(k=0.04, a=0.008, b=0.006)}
_OVEREXP = {1: dict(g=2.5, veil=0.03), 2: dict(g=4.0, veil=0.06), 3: dict(g=7.0, veil=0.10)}
_BACKLIGHT = {1: dict(s=0.50, glow=0.6, veil=0.03),
              2: dict(s=0.30, glow=1.0, veil=0.06),
              3: dict(s=0.15, glow=1.5, veil=0.10)}


def stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from strings (stable across runs and machines)."""
    h = hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def parse_condition(cond: str):
    if cond == "clean":
        return "clean", 0
    t, l = cond.rsplit("_", 1)
    return t, int(l)


class Degrader:
    """Stateful per-video degrader. Create one per (video, condition)."""

    def __init__(self, condition: str, video_id: str):
        self.condition = condition
        self.ctype, self.level = parse_condition(condition)
        seed = stable_seed(video_id, condition)
        self.rng = np.random.default_rng(seed)
        # per-video constants
        self.cast = self.rng.uniform(0.85, 1.15, size=3).astype(np.float32)  # RGB gains
        self.glow_center = (self.rng.uniform(0.1, 0.9), self.rng.uniform(0.0, 0.3))  # (x, y) rel
        self._glow_cache = {}

    def _glow(self, h, w):
        key = (h, w)
        if key not in self._glow_cache:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = self.glow_center[0] * w, self.glow_center[1] * h
            sigma = 0.22 * max(h, w)  # localised source (window / lamp) behind the signer
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
            self._glow_cache[key] = g[..., None]
        return self._glow_cache[key]

    def __call__(self, frame_rgb_uint8: np.ndarray) -> np.ndarray:
        if self.ctype == "clean":
            return frame_rgb_uint8
        img = frame_rgb_uint8.astype(np.float32) / 255.0
        lin = srgb_to_linear(img)
        h, w = lin.shape[:2]

        if self.ctype == "lowlight":
            p = _LOWLIGHT[self.level]
            dark = lin * p["k"] * self.cast
            std = np.sqrt(np.maximum(dark, 0) * p["a"] + p["b"] ** 2)
            noisy = dark + self.rng.standard_normal(dark.shape).astype(np.float32) * std
            # camera applies digital gain back towards a dim-but-visible exposure
            out_lin = np.clip(noisy, 0, 1) * min(1.0 / p["k"], 4.0) * 0.35
        elif self.ctype == "overexpose":
            p = _OVEREXP[self.level]
            bright = lin * p["g"]
            out_lin = np.clip(bright, 0, 1) * (1 - p["veil"]) + p["veil"]
        elif self.ctype == "backlight":
            p = _BACKLIGHT[self.level]
            fg = lin * p["s"]
            glow = self._glow(h, w) * p["glow"]
            out_lin = np.clip(fg + glow, 0, 1) * (1 - p["veil"]) + p["veil"]
            # mild per-frame sensor noise in the darkened foreground
            out_lin = out_lin + self.rng.standard_normal(out_lin.shape).astype(np.float32) * 0.003
        else:
            raise ValueError(f"Unknown condition {self.condition}")

        out = linear_to_srgb(out_lin)
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)  # 8-bit quantisation


def lighting_descriptor(frame_rgb_uint8: np.ndarray) -> np.ndarray:
    """5-dim per-frame illumination descriptor, computed on a small copy.
    [mean luminance, luminance std, clipped-high fraction, crushed-dark fraction, noise level]"""
    h, w = frame_rgb_uint8.shape[:2]
    scale = 160.0 / max(w, 1)
    small = cv2.resize(frame_rgb_uint8, (160, max(int(h * scale), 1)), interpolation=cv2.INTER_AREA)
    y = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
    noise = float(np.median(np.abs(lap))) * 5.0
    return np.array([y.mean(), y.std(), (y > 0.98).mean(), (y < 0.02).mean(), min(noise, 1.0)],
                    dtype=np.float32)


def random_train_condition(video_id: str) -> str:
    """Deterministic 'random' degraded condition for a training/validation video."""
    rng = np.random.default_rng(stable_seed(video_id, "train_condition"))
    return DEGRADED_CONDITIONS[int(rng.integers(len(DEGRADED_CONDITIONS)))]
