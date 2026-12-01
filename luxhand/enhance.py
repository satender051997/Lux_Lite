"""
IAKE — Illumination-Adaptive Keypoint Extraction (training-free, test-time).

Motivation (from the INCLUDE-Lux failure analysis): under adverse lighting the dominant failure of
MediaPipe is not wrong keypoints but *missing hands* (e.g. 85% of hands lost at lowlight_2).
Keypoint-level repair cannot recover hands that were never detected, so IAKE acts *before* the
pose estimator:

  1. a cheap lighting descriptor ranks a small bank of classical enhancement operators;
  2. the hand detector is run on the top-ranked candidate (starting from the operator that worked
     on the previous frame: a temporal prior);
  3. if no hand is found, the next candidates are tried (at most `max_tries`), and the first
     candidate that yields a hand is kept.

No training, no extra network; cost is one detector call on frames that already succeed.

Operators (all on 8-bit RGB):
  identity      no change
  gamma         adaptive gamma, maps mean luminance towards 0.45
  clahe         contrast-limited adaptive histogram equalisation on the L channel (LAB)
  gamma_clahe   gamma then CLAHE, with mild denoising when the frame is noisy
  retinex       single-scale Retinex-style local tone mapping (backlight / uneven light)
"""
import numpy as np
import cv2

OPERATORS = ["identity", "gamma", "clahe", "gamma_clahe", "retinex", "zerodce"]
# zerodce is a learned baseline only (never chosen by the IAKE policies): Zero-DCE++ (Li, Guo & Loy,
# TPAMI 2021), official pretrained weights, run on CPU inside each extraction worker.
_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def _lum(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def op_gamma(rgb, target=0.45):
    m = float(_lum(rgb).mean())
    m = min(max(m, 1e-3), 0.999)
    g = np.log(target) / np.log(m)              # out_mean ≈ in_mean ** g  -> target
    g = float(np.clip(g, 0.2, 3.0))
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(rgb, lut)


def op_clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def op_gamma_clahe(rgb, noisy=False):
    out = op_gamma(rgb)
    if noisy:
        out = cv2.bilateralFilter(out, 5, 40, 5)
    return op_clahe(out)


def op_retinex(rgb, alpha=0.75):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32) / 255.0 + 1e-3
    sigma = 0.08 * max(L.shape)
    illum = cv2.GaussianBlur(L, (0, 0), sigma)
    R = L / np.power(illum, alpha)
    lo, hi = np.percentile(R, 1), np.percentile(R, 99)
    R = np.clip((R - lo) / max(hi - lo, 1e-6), 0, 1)
    lab[..., 0] = (R * 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


_ZDCE = None
ZERODCE_WEIGHTS = "models/zerodce_pp_epoch99.pth"


def _zerodce_net():
    global _ZDCE
    if _ZDCE is None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        torch.set_num_threads(1)

        class DW(nn.Module):  # depthwise-separable conv, as CSDN_Tem in the official code
            def __init__(self, i, o):
                super().__init__()
                self.depth_conv = nn.Conv2d(i, i, 3, 1, 1, groups=i)
                self.point_conv = nn.Conv2d(i, o, 1)

            def forward(self, x):
                return self.point_conv(self.depth_conv(x))

        class ZeroDCEpp(nn.Module):  # identical layer names to the official enhance_net_nopool
            def __init__(self, scale=12):
                super().__init__()
                self.scale, f = scale, 32
                self.e_conv1, self.e_conv2, self.e_conv3, self.e_conv4 = DW(3, f), DW(f, f), DW(f, f), DW(f, f)
                self.e_conv5, self.e_conv6, self.e_conv7 = DW(2 * f, f), DW(2 * f, f), DW(2 * f, 3)

            def forward(self, x):
                h, w = x.shape[-2:]
                xd = F.interpolate(x, scale_factor=1 / self.scale, mode="bilinear") if self.scale > 1 else x
                r = torch.relu
                x1 = r(self.e_conv1(xd)); x2 = r(self.e_conv2(x1)); x3 = r(self.e_conv3(x2)); x4 = r(self.e_conv4(x3))
                x5 = r(self.e_conv5(torch.cat([x3, x4], 1))); x6 = r(self.e_conv6(torch.cat([x2, x5], 1)))
                a = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
                if self.scale > 1:
                    a = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=True)
                for _ in range(8):                      # 8 light-enhancement curve iterations
                    x = x + a * (x * x - x)
                return x

        import os
        if not os.path.exists(ZERODCE_WEIGHTS):
            raise FileNotFoundError(f"{ZERODCE_WEIGHTS} missing - run: python download_models.py")
        net = ZeroDCEpp()
        net.load_state_dict(torch.load(ZERODCE_WEIGHTS, map_location="cpu"))
        _ZDCE = net.eval()
    return _ZDCE


def op_zerodce(rgb):
    import torch
    net = _zerodce_net()
    with torch.no_grad():
        x = torch.from_numpy(rgb).float().div_(255.0).permute(2, 0, 1)[None]
        y = net(x)[0].clamp_(0, 1).mul_(255.0).round_().byte().permute(1, 2, 0).numpy()
    return np.ascontiguousarray(y)


def apply_operator(name, rgb, light=None):
    if name == "identity":
        return rgb
    if name == "gamma":
        return op_gamma(rgb)
    if name == "clahe":
        return op_clahe(rgb)
    if name == "gamma_clahe":
        return op_gamma_clahe(rgb, noisy=light is not None and light[4] > 0.25)
    if name == "retinex":
        return op_retinex(rgb)
    if name == "zerodce":
        return op_zerodce(rgb)
    raise ValueError(name)


def rank_operators(light):
    """Order the operator bank from the lighting descriptor
    light = [mean, std, clipped_high, crushed_low, noise] (see degrade.lighting_descriptor)."""
    mean, std, clip_hi, crush_lo, noise = [float(v) for v in light]
    if mean < 0.40:                                   # dark / low light
        return ["gamma_clahe", "gamma", "retinex", "clahe", "identity"]
    if clip_hi > 0.30 and mean > 0.70:                # globally over-exposed
        return ["identity", "gamma", "clahe", "retinex", "gamma_clahe"]
    if mean > 0.55 and (std < 0.20 or clip_hi > 0.01):  # bright, low-contrast: backlight / glare veil
        return ["identity", "retinex", "clahe", "gamma_clahe", "gamma"]
    return ["identity", "clahe", "retinex", "gamma_clahe", "gamma"]   # normal


# IAKE-safe ("identity-first, hands-only") — revision after the INCLUDE-Lux test:
#   * body pose and the first hand pass ALWAYS run on the original frame, so every frame where the
#     plain pipeline finds a hand is left exactly as it was (detection can only go up, never down);
#   * only frames with NO detected hand are retried on enhanced copies, and only the hand keypoints
#     from the enhanced copy are kept (pose is never taken from an enhanced frame).
# Version 1 enhanced dark frames before BOTH detectors and never fell back to the original frame;
# on INCLUDE this lost hands in low light and destroyed the body pose that carries low-light accuracy.


class IAKEPolicy:
    """Stateful per-video policy: descriptor ranking + temporal prior + fallback search.

    usage per frame:
        for name in policy.candidates(light): img = apply_operator(name, rgb, light); detect...
            if found: policy.success(name); break
    """

    def __init__(self, max_tries=3, exclude_identity=False):
        self.max_tries = max_tries
        self.exclude_identity = exclude_identity
        self.prev = None
        self.usage = {k: 0 for k in OPERATORS}

    def candidates(self, light):
        order = rank_operators(light)
        if self.exclude_identity:
            order = [o for o in order if o != "identity"]
        if self.prev is not None and self.prev in order:
            order = [self.prev] + [o for o in order if o != self.prev]
        return order[: self.max_tries]

    def success(self, name):
        self.prev = name
        self.usage[name] += 1
