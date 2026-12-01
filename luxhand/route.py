"""
IAKE-route: two-stream illumination routing on top of IAKE-safe.

Two keypoint streams are extracted from the same frames:
  safe  = IAKE-safe   (original frame first; enhanced copies only to recover missing hands)
  enh   = gamma_clahe (whole frame enhanced before BOTH the pose and the hand detector)

A rule on the lighting descriptor of the ORIGINAL frame decides which stream a frame uses.
Motivation (INCLUDE-Lux test, see report): full enhancement helps strongly when the signer is
veiled / backlit (the hand is still in the pixels but has little local contrast), and hurts when the
information is already gone (sensor noise in dark frames, clipped highlights). A routed frame takes
pose and hands from `enh`; if `enh` found no hand but `safe` did, the `safe` hands are kept, so hand
detection never falls below IAKE-safe.

descriptor = [mean luminance, luminance std, clipped-high fraction, crushed-dark fraction, detail]
(`detail` is the median absolute Laplacian, called `noise` in degrade.py).

The rule family is deliberately tiny and its parameters are chosen on the VALIDATION split only
(route_iake.py); the test set is touched once, with the selected rule.
"""
import numpy as np

KEYS = ("hands", "hand_score", "pose", "pose_vis")


def make_rules():
    rules = [dict(name="never (= iake_safe)", kind="never"),
             dict(name="always (= gamma_clahe)", kind="always")]
    for level in ("frame", "video"):
        for m in (0.30, 0.45, 0.55):
            for d in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
                rules.append(dict(name=f"{level}: mean>{m:.2f} & detail<{d:.2f} & crushed<0.01",
                                  kind="rule", level=level, m=m, d=d))
    return rules


def route_mask(light, rule):
    light = np.asarray(light, np.float32)
    T = len(light)
    if rule["kind"] == "never":
        return np.zeros(T, bool)
    if rule["kind"] == "always":
        return np.ones(T, bool)
    L = light if rule["level"] == "frame" else np.repeat(np.median(light, 0, keepdims=True), T, 0)
    return (L[:, 0] > rule["m"]) & (L[:, 4] < rule["d"]) & (L[:, 3] < 0.01)


def mix(safe, enh, rule):
    """safe, enh: dicts of arrays from the two extractions of the same video/condition.
    Returns (mixed dict, routed-frame mask)."""
    out = {k: np.array(safe[k]) for k in ("hands", "hand_score", "pose", "pose_vis", "light", "size")}
    for k in ("frame_idx", "fps"):
        if k in safe:
            out[k] = np.array(safe[k])
    T = len(out["light"])
    if enh is None or len(enh["light"]) != T or \
            ("frame_idx" in safe and "frame_idx" in enh and not np.array_equal(safe["frame_idx"], enh["frame_idx"])):
        return out, np.zeros(T, bool)          # streams not aligned -> stay with the safe stream
    r = route_mask(safe["light"], rule)
    if not r.any():
        return out, r
    e_has = np.asarray(enh["hand_score"]).max(1) > 0
    s_has = np.asarray(safe["hand_score"]).max(1) > 0
    take_pose = r
    take_hand = r & (e_has | ~s_has)           # keep safe hands if the enhanced stream lost them
    out["pose"][take_pose] = enh["pose"][take_pose]
    out["pose_vis"][take_pose] = enh["pose_vis"][take_pose]
    out["hands"][take_hand] = enh["hands"][take_hand]
    out["hand_score"][take_hand] = enh["hand_score"][take_hand]
    return out, r
