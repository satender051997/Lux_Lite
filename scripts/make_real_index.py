"""
Real-lighting test set: suggest the sign list, then index your recordings.

Folder layout of the recordings (one video per sign repetition):
    real_lighting/<lighting>/<signer>/<sign>/<anything>.mp4
      lighting : normal | dim | backlight | bright
      signer   : S01, S02, ...
      sign     : the INCLUDE sign name exactly as printed by --suggest (e.g. "good morning")

    python scripts/make_real_index.py --suggest 25          # print a balanced list of INCLUDE signs to record
    python scripts/make_real_index.py --root real_lighting   # -> data/index_real.csv (+ checks)
"""
import argparse
import csv
import difflib
import hashlib
import os
import random
import re
import sys
from collections import Counter, defaultdict

VIDEO_EXT = {".mov", ".mp4", ".avi", ".mkv", ".m4v", ".webm"}
LIGHTING = ["normal", "dim", "backlight", "bright"]


def include_classes(index):
    rows = list(csv.DictReader(open(index, encoding="utf-8")))
    cat = {}
    for r in rows:
        parts = os.path.normpath(r["path"]).split(os.sep)
        k = 4 if len(parts) >= 4 and parts[-2].lower() == "extra" else 3
        cat[r["label"]] = parts[-k] if len(parts) >= k else "?"
    return rows, cat


def suggest(index, n, seed):
    rows, cat = include_classes(index)
    by_cat = defaultdict(list)
    for lab, c in sorted(cat.items()):
        by_cat[c].append(lab)
    rng = random.Random(seed)
    for c in by_cat:
        rng.shuffle(by_cat[c])
    picks, cats = [], sorted(by_cat)
    while len(picks) < n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(picks) < n:
                picks.append((c, by_cat[c].pop()))
    print(f"Suggested {len(picks)} signs (spread over INCLUDE categories, seed {seed}).")
    print("Use these EXACT names as folder names:\n")
    for c, lab in sorted(picks):
        print(f"  {lab:28s}  ({c})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv", help="the INCLUDE index (for the class list)")
    ap.add_argument("--root", default="real_lighting")
    ap.add_argument("--out", default="data/index_real.csv")
    ap.add_argument("--suggest", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    if a.suggest:
        suggest(a.index, a.suggest, a.seed)
        return

    _, cat = include_classes(a.index)
    classes = set(cat)
    items, bad = [], []
    for light in LIGHTING:
        d0 = os.path.join(a.root, light)
        if not os.path.isdir(d0):
            print(f"[warn] missing folder {d0}")
            continue
        for signer in sorted(os.listdir(d0)):
            d1 = os.path.join(d0, signer)
            if not os.path.isdir(d1):
                continue
            for sign in sorted(os.listdir(d1)):
                d2 = os.path.join(d1, sign)
                if not os.path.isdir(d2):
                    continue
                label = sign.strip().lower()
                if label not in classes:
                    bad.append((d2, difflib.get_close_matches(label, classes, 3)))
                    continue
                for fn in sorted(os.listdir(d2)):
                    if os.path.splitext(fn)[1].lower() not in VIDEO_EXT:
                        continue
                    path = os.path.abspath(os.path.join(d2, fn))
                    h = hashlib.md5(path.encode("utf-8")).hexdigest()[:8]   # unique even if names collide
                    vid = re.sub(r"[^A-Za-z0-9]+", "_", f"real_{light}_{signer}_{label}_{os.path.splitext(fn)[0]}")
                    items.append(dict(vid_id=f"{vid}_{h}", path=path, label=label, split="real",
                                      condition=f"real_{light}", signer=signer))
    if bad:
        print("\n[ERROR] these sign folders are not INCLUDE class names (rename them):")
        for d, sug in bad:
            print(f"  {d}   -> did you mean: {sug}")
    if not items:
        raise SystemExit("No videos indexed.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["vid_id", "path", "label", "split", "condition", "signer"])
        w.writeheader()
        w.writerows(items)
    print(f"\n[ok] {len(items)} videos -> {a.out}")
    cnt = Counter((it["condition"], it["signer"]) for it in items)
    signers = sorted({it["signer"] for it in items})
    print("\nvideos per lighting x signer:")
    print("  " + " ".join(f"{s:>6s}" for s in ["", *signers]))
    for light in LIGHTING:
        print(f"  {light:>9s} " + " ".join(f"{cnt.get(('real_' + light, s), 0):6d}" for s in signers))
    if any(cnt.get(("real_normal", s), 0) == 0 for s in signers):
        print("[warn] every signer needs NORMAL-light recordings: they are the reference for the lighting effect")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
