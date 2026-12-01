"""
Convert the OFFICIAL INCLUDE train/test split (train.csv, test.csv from the link on
https://zenodo.org/records/4010759) into path lists for make_index.py.

Official split (Zenodo record 4010759): train.csv = 3475 videos, test.csv = 817 videos, 4292 videos in total
(the paper reports 4287; 5 were added later). The dataset documentation does NOT state whether the split is
signer-independent and no signer IDs are released, so the paper must not claim signer independence.
The CSV format is read flexibly: every cell that ends in a video extension is taken as a video path,
and it is matched to your local copy by (sign word, file name), so different root folders, slashes
and capitalisation do not matter.

    python scripts/official_split.py --root "C:/.../dataset"
    (uses the official lists bundled in official_split/, from github.com/AI4Bharat/INCLUDE)
    -> data/official_train.txt, data/official_val.txt, data/official_test.txt
"""
import argparse
import csv
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from make_index import VIDEO_EXT, clean_label, sign_label  # noqa

VID_RE = re.compile(r"[^,;\t]*\.(mov|mp4|avi|mkv|m4v|webm)\b", re.I)


def stem_of(fname):
    # "MVI_8619.MOV", "mvi_8619.mp4", "MVI_8619_.MOV", "MVI_8619 (1).MOV" -> "mvi_8619"
    st = os.path.splitext(os.path.basename(fname))[0].lower()
    st = re.sub(r"\s*\(\d+\)$", "", st)
    return st.strip(" _-")


def norm_word(w):
    return re.sub(r"[^a-z0-9]+", "", (w or "").lower())


def key_of(path):
    parts = [p for p in re.split(r"[\\/]+", path.strip()) if p]
    word = sign_label("/".join(parts[:-1])) if len(parts) >= 2 else None
    cat = parts[0].lower() if len(parts) >= 3 else None
    return norm_word(word), stem_of(parts[-1]), norm_word(cat)


def read_official(path):
    out = []
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for row in csv.reader(f):
            for cell in row:
                m = VID_RE.search(cell)
                if m:
                    out.append(m.group(0))
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="your INCLUDE folder (contains the category folders)")
    ap.add_argument("--train", default="official_split/include_train.txt", help="official train list")
    ap.add_argument("--val", default="official_split/include_val.txt", help="official validation list ('' = none)")
    ap.add_argument("--test", default="official_split/include_test.txt", help="official test list")
    ap.add_argument("--out_dir", default="data")
    a = ap.parse_args()

    local, exact, by_stem, by_cat_stem = {}, {}, defaultdict(list), defaultdict(list)
    n_local = 0
    for dirpath, _, files in os.walk(a.root):
        for fn in files:
            if os.path.splitext(fn)[1].lower() in VIDEO_EXT:
                rel = os.path.normpath(os.path.relpath(os.path.join(dirpath, fn), a.root))
                st = stem_of(fn)
                local.setdefault((norm_word(sign_label(dirpath)), st), rel)
                exact[(norm_word(sign_label(dirpath)), fn.lower())] = rel
                by_stem[st].append(rel)
                top = rel.split(os.sep)[0].lower() if os.sep in rel else ""
                by_cat_stem[(norm_word(top), st)].append(rel)
                n_local += 1
    print(f"[official] {n_local} local videos under {a.root}")
    report = []

    lists = {}
    pairs = [("train", a.train), ("test", a.test)] + ([("val", a.val)] if a.val else [])
    entries = {split: read_official(path) for split, path in pairs}
    # pass 1: exact (sign, file name) matches; pass 2: tolerant matches for the rest, never re-using a file
    claimed, found = set(), {}
    for split, ps in entries.items():
        for p in ps:
            parts = [x for x in re.split(r"[\\/]+", p.strip()) if x]
            word = norm_word(sign_label("/".join(parts[:-1]))) if len(parts) >= 2 else ""
            rel = exact.get((word, parts[-1].lower()))
            if rel and rel not in claimed:
                found[(split, p)] = rel
                claimed.add(rel)
    for split, ps in entries.items():
        for p in ps:
            if (split, p) in found:
                continue
            word, st, cat = key_of(p)
            for cands in ([local.get((word, st))], by_cat_stem.get((cat, st), []), by_stem.get(st, [])):
                cands = [c for c in cands if c and c not in claimed]
                if len(cands) == 1:
                    found[(split, p)] = cands[0]
                    claimed.add(cands[0])
                    break
    for split, ps in entries.items():
        rels = [found[(split, p)] for p in ps if (split, p) in found]
        miss = [p for p in ps if (split, p) not in found]
        lists[split] = rels
        print(f"[official] {split}: {len(rels)} matched, {len(miss)} not found locally")
        for p in miss:
            cands = by_stem.get(stem_of(p), [])
            report.append(f"{split}\t{p}\tlocal files with this name: {cands if cands else 'NONE'}")
        for line in report[-len(miss):][:5] if miss else []:
            print("    " + line.split("\t", 1)[1])
    for other in [k for k in lists if k != "test"]:
        overlap = set(lists[other]) & set(lists["test"])
        if overlap:
            print(f"[warn] {len(overlap)} videos are in both {other} and test; kept in test only")
            lists[other] = [r for r in lists[other] if r not in overlap]
    if not lists["train"] or not lists["test"]:
        raise SystemExit("Could not match the official lists to your files: send the first lines of train.csv")
    os.makedirs(a.out_dir, exist_ok=True)
    rp = os.path.join(a.out_dir, "official_split_missing.txt")
    open(rp, "w", encoding="utf-8").write("\n".join(report) + "\n")
    n_none = sum(r.endswith("NONE") for r in report)
    print(f"[official] {len(report)} not matched in total ({n_none} with no local file of that name at all) "
          f"-> {rp}")
    for split, rels in lists.items():
        p = os.path.join(a.out_dir, f"official_{split}.txt")
        open(p, "w", encoding="utf-8").write("\n".join(sorted(set(rels))) + "\n")
        print(f"[official] wrote {p}")


if __name__ == "__main__":
    main()
