"""
Build index.csv for INCLUDE (or any dataset laid out as <root>/<Category>/<N. word>/<video>).

Columns: vid_id, path, label, split

Split options (in priority order):
  1. --train_list / --test_list : text files with one relative video path per line
     (use this to reproduce the official INCLUDE split; paths relative to --root)
  2. otherwise a seeded, class-stratified split (--val_frac, --test_frac)

Optional: --classes_file to keep only a subset (e.g. INCLUDE-50 word list).

Example:
  python scripts/make_index.py --root /data/INCLUDE --out data/index.csv
"""
import argparse
import csv
import os
import re
import random
from collections import defaultdict

VIDEO_EXT = {".mov", ".mp4", ".avi", ".mkv", ".m4v", ".webm"}


def clean_label(folder_name: str) -> str:
    # "12. Loud" -> "loud"
    return re.sub(r"^\s*\d+\s*[\.\-_)]\s*", "", folder_name).strip().lower()


def sign_label(dirpath: str) -> str:
    # INCLUDE keeps some repeats in an "Extra" sub-folder: ".../27. Park/Extra/MVI_x.MOV" is the sign "park"
    lab = clean_label(os.path.basename(dirpath))
    if lab == "extra":
        lab = clean_label(os.path.basename(os.path.dirname(dirpath)))
    return lab


def make_vid_id(rel_path: str) -> str:
    stem = os.path.splitext(rel_path)[0]
    return re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return {os.path.normpath(l.strip()) for l in f if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="data/index.csv")
    ap.add_argument("--classes_file", default=None)
    ap.add_argument("--train_list", default=None)
    ap.add_argument("--test_list", default=None)
    ap.add_argument("--val_list", default=None, help="official validation list (else val_frac of train)")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--test_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    keep = None
    if args.classes_file:
        with open(args.classes_file) as f:
            keep = {l.strip().lower() for l in f if l.strip()}

    items = []
    for dirpath, _, files in os.walk(args.root):
        for fn in files:
            if os.path.splitext(fn)[1].lower() not in VIDEO_EXT:
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.normpath(os.path.relpath(full, args.root))
            label = sign_label(dirpath)
            if keep is not None and label not in keep:
                continue
            items.append(dict(vid_id=make_vid_id(rel), path=full, rel=rel, label=label))

    if not items:
        raise SystemExit(f"No videos found under {args.root}")
    # unique ids: "MVI_0057.MOV" and "MVI_0057_.MOV" would otherwise share one id (and one keypoint file)
    seen = defaultdict(int)
    for it in sorted(items, key=lambda d: d["rel"]):
        seen[it["vid_id"]] += 1
        if seen[it["vid_id"]] > 1:
            it["vid_id"] = f"{it['vid_id']}_dup{seen[it['vid_id']]}"

    if args.train_list and args.test_list:
        tr, te = read_list(args.train_list), read_list(args.test_list)
        va = read_list(args.val_list) if args.val_list else set()
        rng = random.Random(args.seed)
        for it in items:
            if it["rel"] in te:
                it["split"] = "test"
            elif it["rel"] in va:
                it["split"] = "val"
            elif it["rel"] in tr and args.val_list:
                it["split"] = "train"
            elif it["rel"] in tr:
                it["split"] = "val" if rng.random() < args.val_frac else "train"
            else:
                it["split"] = "unused"
    else:
        print("[make_index] No official split lists given: using a seeded stratified split.")
        by_cls = defaultdict(list)
        for it in items:
            by_cls[it["label"]].append(it)
        rng = random.Random(args.seed)
        for cls, lst in by_cls.items():
            lst.sort(key=lambda d: d["rel"])
            rng.shuffle(lst)
            n = len(lst)
            n_te = max(1, round(n * args.test_frac))
            n_va = max(1, round(n * args.val_frac)) if n - n_te > 2 else 0
            for i, it in enumerate(lst):
                it["split"] = "test" if i < n_te else ("val" if i < n_te + n_va else "train")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["vid_id", "path", "label", "split"])
        w.writeheader()
        for it in sorted(items, key=lambda d: d["vid_id"]):
            if it["split"] != "unused":
                w.writerow({k: it[k] for k in ["vid_id", "path", "label", "split"]})

    counts = defaultdict(int)
    for it in items:
        counts[it["split"]] += 1
    n_cls = len({it["label"] for it in items})
    print(f"[make_index] {len(items)} videos, {n_cls} classes, splits: {dict(counts)} -> {args.out}")


if __name__ == "__main__":
    main()
