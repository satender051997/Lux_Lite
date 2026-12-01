"""
Split classes into base (encoder training) and novel (few-shot evaluation) sets.
Novel classes are never seen during training.

  python scripts/make_fewshot_split.py --index data/index.csv --n_novel 50 --out_dir data/fewshot
"""
import argparse
import os
import random
from collections import Counter
import csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--n_novel", type=int, default=50)
    ap.add_argument("--min_support", type=int, default=5, help="min train+val videos for a novel class")
    ap.add_argument("--min_query", type=int, default=1, help="min test videos for a novel class")
    ap.add_argument("--out_dir", default="data/fewshot")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.index)))
    sup = Counter(r["label"] for r in rows if r["split"] in ("train", "val"))
    qry = Counter(r["label"] for r in rows if r["split"] == "test")
    classes = sorted(set(sup) | set(qry))
    eligible = sorted(c for c in classes if sup[c] >= a.min_support and qry[c] >= a.min_query)
    rng = random.Random(a.seed)
    novel = sorted(rng.sample(eligible, min(a.n_novel, len(eligible))))
    base = sorted(c for c in classes if c not in novel and sup[c] > 0)
    os.makedirs(a.out_dir, exist_ok=True)
    open(os.path.join(a.out_dir, "base.txt"), "w").write("\n".join(base) + "\n")
    open(os.path.join(a.out_dir, "novel.txt"), "w").write("\n".join(novel) + "\n")
    print(f"[fewshot split] base={len(base)} novel={len(novel)} (eligible novel={len(eligible)}) -> {a.out_dir}")


if __name__ == "__main__":
    main()
