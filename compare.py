"""
McNemar's test (exact binomial) between two evaluated checkpoints, per condition and pooled.

  python compare.py --a runs/A6_s0/preds.npz --b runs/A1_s0/preds.npz
"""
import argparse
import numpy as np
from scipy.stats import binomtest

from luxhand.degrade import ALL_CONDITIONS


def load(p):
    d = np.load(p, allow_pickle=True)
    out = {}
    for c in ALL_CONDITIONS:
        if f"{c}__pred" in d:
            order = np.argsort(d[f"{c}__vid"])
            out[c] = (d[f"{c}__pred"][order], d[f"{c}__y"][order], d[f"{c}__vid"][order])
    return out


def mcnemar(ca, cb):
    b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    print(f"{'condition':15s} {'acc_A':>7s} {'acc_B':>7s} {'A-only':>7s} {'B-only':>7s} {'p':>9s}")
    pa, pb = [], []
    for c in ALL_CONDITIONS:
        if c not in A or c not in B:
            continue
        (xa, ya, va), (xb, yb, vb) = A[c], B[c]
        assert (va == vb).all(), "different test videos"
        ca, cb = xa == ya, xb == yb
        b, cc, p = mcnemar(ca, cb)
        pa.append(ca); pb.append(cb)
        print(f"{c:15s} {ca.mean():7.4f} {cb.mean():7.4f} {b:7d} {cc:7d} {p:9.2e}")
    ca, cb = np.concatenate(pa[1:]), np.concatenate(pb[1:])
    b, cc, p = mcnemar(ca, cb)
    print(f"{'ALL DEGRADED':15s} {ca.mean():7.4f} {cb.mean():7.4f} {b:7d} {cc:7d} {p:9.2e}")


if __name__ == "__main__":
    main()
