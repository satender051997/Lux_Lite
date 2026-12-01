"""
Cross-illumination few-shot evaluation on novel (unseen) classes.

Protocol
  support : novel-class videos from train/val; 'clean' (dictionary-like) or 'mixed'
            (each support clip is randomly its clean or degraded copy)
  query   : novel-class test videos under each lighting condition
Methods
  proto    : standard prototypical classification on the global embedding (mean prototype)
  part_proto : ablation — part-wise (left hand / right hand / body) distance, unweighted mean prototypes
  rw_proto : reliability-weighted prototypes per body part (left hand / right hand / body) and a
             query-reliability-weighted part distance, plus the global term.

Reports mean accuracy with 95% confidence interval over episodes.

  python fewshot.py --ckpt runs/FS_A6_s0/best.pt --novel data/fewshot/novel.txt --name "A6 full"
"""
import argparse
import csv
import os

import numpy as np
from torch.utils.data import DataLoader

from luxhand.data import read_index, EvalDataset
from luxhand.degrade import ALL_CONDITIONS, DEGRADED_CONDITIONS
from luxhand.utils import get_device, load_checkpoint, run_inference


def embed(model, rows, kp, splits, conds, classes, T, device):
    E, PE, PR, Y, V, C = [], [], [], [], [], []
    for sp in splits:
        for cond in conds:
            ds = EvalDataset(rows, kp, sp, cond, classes, T, verbose=False)
            if len(ds) == 0:
                continue
            _, y, e, pe, pr = run_inference(model, DataLoader(ds, batch_size=128), device)
            E.append(e); PE.append(pe); PR.append(pr); Y.append(y)
            V += ds.vid_ids(); C += [cond] * len(y)
    l2 = lambda z: z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8)
    return dict(e=l2(np.concatenate(E)), pe=l2(np.concatenate(PE)), pr=np.concatenate(PR),
                y=np.concatenate(Y), vid=np.array(V), cond=np.array(C))


def classify(method, sup, s_idx_by_cls, q_e, q_pe, q_pr):
    """returns predicted class position (0..n_way-1) for each query."""
    protos, pprotos = [], []
    for idx in s_idx_by_cls:
        if method == "proto":
            protos.append(sup["e"][idx].mean(0))
        elif method == "part_proto":           # ablation: part-wise distance, NO reliability weighting
            pprotos.append(sup["pe"][idx].mean(0))
            protos.append(sup["e"][idx].mean(0))
        else:
            w = np.clip(sup["pr"][idx], 0.05, None)                       # (k,3)
            pprotos.append((sup["pe"][idx] * w[..., None]).sum(0) / w.sum(0)[:, None])  # (3,D)
            wg = w.mean(1, keepdims=True)
            protos.append((sup["e"][idx] * wg).sum(0) / wg.sum())
    P = np.stack(protos)                                                   # (n,D)
    d = ((q_e[:, None] - P[None]) ** 2).sum(-1)                           # (q,n)
    if method == "part_proto":
        PP = np.stack(pprotos)
        d = d + ((q_pe[:, None] - PP[None]) ** 2).sum(-1).mean(-1)
    if method == "rw_proto":
        PP = np.stack(pprotos)                                             # (n,3,D)
        dp = ((q_pe[:, None] - PP[None]) ** 2).sum(-1)                     # (q,n,3)
        wq = np.clip(q_pr, 0.05, None)[:, None, :]                        # (q,1,3)
        d = d + (dp * wq).sum(-1) / wq.sum(-1)
    return d.argmin(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--novel", default="data/fewshot/novel.txt")
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--kp", default="data/kp")
    ap.add_argument("--ways", default="5,10")
    ap.add_argument("--shots", default="1,5")
    ap.add_argument("--n_query", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--support", default="clean,mixed")
    ap.add_argument("--results", default="results/fewshot.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    device = get_device()
    model, base_classes, targs = load_checkpoint(a.ckpt, device)
    novel = [l.strip().lower() for l in open(a.novel) if l.strip()]
    overlap = set(novel) & set(base_classes)
    if overlap:
        raise SystemExit(f"Novel classes were seen in training: {sorted(overlap)[:5]} ...")
    rows = read_index(a.index)
    T = targs["T"]
    sup_all = embed(model, rows, a.kp, ["train", "val"], ["clean"] + DEGRADED_CONDITIONS, novel, T, device)
    qry_all = embed(model, rows, a.kp, ["test"], ALL_CONDITIONS, novel, T, device)

    query_groups = {"clean": ["clean"], "degraded": DEGRADED_CONDITIONS}
    for t in ("lowlight", "overexpose", "backlight"):
        query_groups[t] = [c for c in DEGRADED_CONDITIONS if c.startswith(t)]

    out_rows = []
    for smode in a.support.split(","):
        # one support clip per video: clean, or (mixed) randomly clean vs its degraded copy
        rng0 = np.random.default_rng(a.seed + 7)
        keep = []
        vids = np.unique(sup_all["vid"])
        for v in vids:
            idx = np.where(sup_all["vid"] == v)[0]
            clean_i = [i for i in idx if sup_all["cond"][i] == "clean"]
            deg_i = [i for i in idx if sup_all["cond"][i] != "clean"]
            if smode == "clean" or not deg_i:
                keep += clean_i[:1]
            else:
                keep.append(deg_i[0] if rng0.random() < 0.5 else (clean_i or deg_i)[0])
        keep = np.array(keep)
        sup = {k: v[keep] for k, v in sup_all.items()}
        for gname, conds in query_groups.items():
            qm = np.isin(qry_all["cond"], conds)
            qry = {k: v[qm] for k, v in qry_all.items()}
            for n_way in map(int, a.ways.split(",")):
                for k_shot in map(int, a.shots.split(",")):
                    ok = [c for c in range(len(novel))
                          if (sup["y"] == c).sum() >= k_shot and (qry["y"] == c).sum() >= 1]
                    if len(ok) < n_way:
                        print(f"[fewshot] skip {n_way}-way {k_shot}-shot ({len(ok)} eligible classes)")
                        continue
                    accs = {"proto": [], "part_proto": [], "rw_proto": []}
                    rng = np.random.default_rng(a.seed)
                    for _ in range(a.episodes):
                        cls = rng.choice(ok, n_way, replace=False)
                        s_idx, q_idx, q_lab = [], [], []
                        for pos, c in enumerate(cls):
                            s_idx.append(rng.choice(np.where(sup["y"] == c)[0], k_shot, replace=False))
                            cand = np.where(qry["y"] == c)[0]
                            q = rng.choice(cand, min(a.n_query, len(cand)), replace=False)
                            q_idx += list(q); q_lab += [pos] * len(q)
                        q_idx, q_lab = np.array(q_idx), np.array(q_lab)
                        for m in accs:
                            pred = classify(m, sup, s_idx, qry["e"][q_idx], qry["pe"][q_idx], qry["pr"][q_idx])
                            accs[m].append((pred == q_lab).mean())
                    for m, v in accs.items():
                        v = np.array(v)
                        ci = 1.96 * v.std() / np.sqrt(len(v))
                        out_rows.append(dict(name=a.name, method=m, support=smode, query=gname, n_way=n_way,
                                             k_shot=k_shot, acc=v.mean(), ci95=ci, episodes=len(v)))
                        print(f"[fewshot] {a.name:12s} {m:9s} sup={smode:5s} query={gname:10s} "
                              f"{n_way}-way {k_shot}-shot: {v.mean()*100:.2f} ± {ci*100:.2f}")

    if not out_rows:
        print(f"[fewshot] WARNING: no few-shot setting could be evaluated: only {len(novel)} novel classes "
              f"have both support and test videos, but n-way needs at least {min(map(int, a.ways.split(',')))}. "
              "This is expected in a tiny --limit test; with full INCLUDE there are 50 novel classes.")
        return
    os.makedirs(os.path.dirname(a.results) or ".", exist_ok=True)
    exists = os.path.exists(a.results)
    with open(a.results, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        if not exists:
            w.writeheader()
        w.writerows(out_rows)


if __name__ == "__main__":
    main()
