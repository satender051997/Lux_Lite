"""
LUX-Hand Lite and keypoint baselines.

LuxHand components (each can be switched off for ablation):
  gate     : ICRG, illumination-conditioned joint reliability gate (per joint, per frame)
  complete : RMKC, reliability-guided keypoint completion  x_hat = r*x + (1-r)*x_comp
  film     : illumination FiLM on the temporal encoder
Encoder: part-based ST-GCN (left hand / right hand with shared, mirrored weights; body anchors),
following Uni-Sign's part-wise pose encoding, then a temporal transformer.

Baselines (same inputs: coordinates + detection confidence):
  lstm, transformer, stgcn (single-graph ST-GCN, SL-GCN-style simplified re-implementation)
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import J, LH, RH, BODY
from .degrade import LIGHT_DIM

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
BODY_EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]


def norm_adj(n, edges):
    A = np.eye(n, dtype=np.float32)
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    d = A.sum(1) ** -0.5
    return torch.tensor(d[:, None] * A * d[None, :])


def full_graph_adj():
    edges = [(i, j) for i, j in HAND_EDGES] + [(i + 21, j + 21) for i, j in HAND_EDGES]
    edges += [(i + 42, j + 42) for i, j in BODY_EDGES]
    edges += [(0, 42 + 5), (21, 42 + 6)]  # hand wrists <-> pose wrists
    return norm_adj(J, edges)


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1, t_kernel=9, dropout=0.1):
        super().__init__()
        self.register_buffer("A", A)
        self.M = nn.Parameter(torch.ones_like(A))  # learnable edge importance
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.bn1 = nn.BatchNorm2d(cout)
        self.tcn = nn.Sequential(nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, (t_kernel, 1), (stride, 1), ((t_kernel - 1) // 2, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(dropout))
        if cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))

    def forward(self, x):  # x: (B, C, T, V)
        h = self.gcn(x)
        h = torch.einsum("bctv,vw->bctw", h, self.A * self.M)
        h = self.tcn(self.bn1(h))
        return F.relu(h + self.res(x), inplace=True)


def stgcn_stack(cin, A, widths=(64, 64, 128, 128), strides=(1, 1, 2, 1)):
    layers, c = [], cin
    for w, s in zip(widths, strides):
        layers.append(STGCNBlock(c, w, A, stride=s))
        c = w
    return nn.Sequential(*layers)


# ---------------------------------------------------------------- LUX-Hand components
def joint_dynamics(x, present):
    """speed and jitter (acceleration magnitude) per joint; zero where undefined."""
    v = torch.zeros_like(x[..., 0])
    a = torch.zeros_like(x[..., 0])
    ok1 = present[:, 1:] * present[:, :-1]
    v[:, 1:] = (x[:, 1:] - x[:, :-1]).norm(dim=-1) * ok1
    ok2 = present[:, 2:] * present[:, 1:-1] * present[:, :-2]
    a[:, 1:-1] = (x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]).norm(dim=-1) * ok2
    return torch.log1p(v * 10), torch.log1p(a * 10)


class ReliabilityGate(nn.Module):
    """ICRG: r(t,j) = sigmoid(TemporalConv[conf, missing, speed, jitter, part, light(t)])."""

    def __init__(self, hidden=32):
        super().__init__()
        cin = 4 + 3 + LIGHT_DIM
        part = torch.zeros(J, 3)
        part[LH, 0] = 1; part[RH, 1] = 1; part[BODY, 2] = 1
        self.register_buffer("part", part)
        self.net = nn.Sequential(nn.Conv1d(cin, hidden, 5, padding=2), nn.GELU(),
                                 nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
                                 nn.Conv1d(hidden, 1, 1))

    def forward(self, x, conf, light):
        B, T, _ = conf.shape
        present = (conf > 0).float()
        speed, jit = joint_dynamics(x, present)
        feats = torch.cat([conf[..., None], (1 - present)[..., None], speed[..., None], jit[..., None],
                           self.part[None, None].expand(B, T, J, 3),
                           light[:, :, None, :].expand(B, T, J, LIGHT_DIM)], dim=-1)  # (B,T,J,C)
        h = feats.permute(0, 2, 3, 1).reshape(B * J, feats.shape[-1], T)
        logit = self.net(h).reshape(B, J, T).transpose(1, 2)
        r = torch.sigmoid(logit) * present
        return r, logit


class KeypointCompletion(nn.Module):
    """RMKC: predicts every joint from reliability-masked context over time."""

    def __init__(self, hidden=256):
        super().__init__()
        self.inp = nn.Linear(J * 4, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(hidden, hidden, 5, padding=2 * d, dilation=d),
                                                   nn.GroupNorm(1, hidden), nn.GELU()) for d in (1, 2, 4)])
        self.out = nn.Linear(hidden, J * 3)

    def forward(self, x, r):
        B, T = r.shape[:2]
        h = self.inp(torch.cat([(x * r[..., None]).reshape(B, T, -1), r], dim=-1)).transpose(1, 2)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h.transpose(1, 2)).reshape(B, T, J, 3)


class LuxHand(nn.Module):
    def __init__(self, num_classes, gate=False, complete=False, film=False, dim=256, T=64):
        super().__init__()
        self.use_gate, self.use_complete, self.use_film = gate, complete, film
        self.gate = ReliabilityGate() if gate else None
        self.completer = KeypointCompletion() if complete else None
        cin = 7  # xyz, velocity, reliability
        self.hand_enc = stgcn_stack(cin, norm_adj(21, HAND_EDGES))  # shared by both hands (mirrored)
        self.body_enc = stgcn_stack(cin, norm_adj(7, BODY_EDGES), widths=(64, 64, 128, 128))
        self.part_proj = nn.ModuleList([nn.Linear(256, 128) for _ in range(3)])
        self.fuse = nn.Linear(3 * 128, dim)
        self.pos = nn.Parameter(torch.zeros(1, T, dim))
        if film:
            self.film = nn.Sequential(nn.Linear(LIGHT_DIM, 64), nn.GELU(), nn.Linear(64, 2 * dim))
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
        layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, num_classes))

    def _part_features(self, feats, r, idx, enc, mirror=False):
        f = feats[:, :, idx]                                # (B,T,V,C)
        if mirror:
            f = f.clone(); f[..., 0] = -f[..., 0]; f[..., 3] = -f[..., 3]
        h = enc(f.permute(0, 3, 1, 2))                      # (B,C',T',V)
        Tp = h.shape[2]
        rp = F.adaptive_avg_pool1d(r[:, :, idx].transpose(1, 2), Tp).transpose(1, 2)  # (B,T',V)
        w = rp[:, None] + 1e-3
        wmean = (h * w).sum(-1) / w.sum(-1)                 # reliability-weighted joint pooling
        hmax = h.max(-1).values
        return torch.cat([wmean, hmax], 1).transpose(1, 2), rp.mean(-1)  # (B,T',256), (B,T')

    def forward(self, x, conf, light):
        present = (conf > 0).float()
        if self.use_gate:
            r, r_logit = self.gate(x, conf, light)
        else:
            r, r_logit = present, None
        if self.use_complete:
            x_comp = self.completer(x, r)
            x_hat = r[..., None] * x + (1 - r[..., None]) * x_comp
        else:
            x_comp, x_hat = None, x
        vel = torch.zeros_like(x_hat)
        vel[:, 1:] = x_hat[:, 1:] - x_hat[:, :-1]
        # after completion every joint carries information; its trust is still r
        rel_in = r if not self.use_complete else torch.ones_like(r)
        feats = torch.cat([x_hat, vel, r[..., None]], -1)

        pl, rl = self._part_features(feats, rel_in, LH, self.hand_enc, mirror=True)
        pr, rr = self._part_features(feats, rel_in, RH, self.hand_enc)
        pb, rb = self._part_features(feats, rel_in, BODY, self.body_enc)
        parts = [proj(p) for proj, p in zip(self.part_proj, (pl, pr, pb))]
        h = self.fuse(torch.cat(parts, -1))                 # (B,T',D)
        Tp = h.shape[1]
        h = h + self.pos[:, :Tp]
        if self.use_film:
            lp = F.adaptive_avg_pool1d(light.transpose(1, 2), Tp).transpose(1, 2)
            g, b = self.film(lp).chunk(2, -1)
            h = h * (1 + g) + b
        h = self.norm(self.temporal(h))

        # temporal pooling: reliability-weighted when the gate is on, uniform otherwise
        if self.use_gate:
            rt = F.adaptive_avg_pool1d(r[:, :, LH + RH].mean(-1)[:, None], Tp)[:, 0]
            wt = (rt + 0.1)[..., None]
        else:
            wt = torch.ones_like(h[..., :1])
        emb = (h * wt).sum(1) / wt.sum(1)
        part_emb = torch.stack([(p * wt).sum(1) / wt.sum(1) for p in parts], 1)  # (B,3,128)
        part_rel = torch.stack([F.adaptive_avg_pool1d(r[:, :, idx].mean(-1)[:, None], Tp)[:, 0].mean(1)
                                for idx in (LH, RH, BODY)], 1)                # (B,3)
        return dict(logits=self.head(emb), emb=emb, r=r, r_logit=r_logit, x_hat=x_hat, x_comp=x_comp,
                    part_emb=part_emb, part_rel=part_rel)


# ---------------------------------------------------------------- baselines
def _flat_input(x, conf):
    B, T = conf.shape[:2]
    return torch.cat([x.reshape(B, T, -1), conf], -1)


def _baseline_out(logits, emb, x, conf):
    present = (conf > 0).float()
    B = conf.shape[0]
    part_rel = torch.stack([present[:, :, idx].mean((1, 2)) for idx in (LH, RH, BODY)], 1)
    return dict(logits=logits, emb=emb, r=present, r_logit=None, x_hat=x, x_comp=None,
                part_emb=emb[:, None].expand(B, 3, emb.shape[-1]), part_rel=part_rel)


class LSTMBaseline(nn.Module):
    def __init__(self, num_classes, dim=256, **_):
        super().__init__()
        self.inp = nn.Linear(J * 4, dim)
        self.lstm = nn.LSTM(dim, dim, 2, batch_first=True, bidirectional=True, dropout=0.1)
        self.proj = nn.Linear(2 * dim, dim)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, num_classes))

    def forward(self, x, conf, light):
        h, _ = self.lstm(F.relu(self.inp(_flat_input(x, conf))))
        emb = self.proj(h.mean(1))
        return _baseline_out(self.head(emb), emb, x, conf)


class TransformerBaseline(nn.Module):
    def __init__(self, num_classes, dim=256, T=64, **_):
        super().__init__()
        self.inp = nn.Linear(J * 4, dim)
        self.pos = nn.Parameter(torch.zeros(1, T, dim))
        layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, num_classes))

    def forward(self, x, conf, light):
        h = self.inp(_flat_input(x, conf))
        h = self.norm(self.enc(h + self.pos[:, :h.shape[1]]))
        emb = h.mean(1)
        return _baseline_out(self.head(emb), emb, x, conf)


class STGCNBaseline(nn.Module):
    def __init__(self, num_classes, dim=256, **_):
        super().__init__()
        A = full_graph_adj()
        self.enc = stgcn_stack(4, A, widths=(64, 64, 128, 128, 256, 256), strides=(1, 1, 2, 1, 2, 1))
        self.proj = nn.Linear(256, dim)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(dim, num_classes))

    def forward(self, x, conf, light):
        h = self.enc(torch.cat([x, conf[..., None]], -1).permute(0, 3, 1, 2))
        emb = self.proj(h.mean((2, 3)))
        return _baseline_out(self.head(emb), emb, x, conf)


def build_model(arch, num_classes, gate=False, complete=False, film=False, T=64):
    if arch == "luxhand":
        return LuxHand(num_classes, gate=gate, complete=complete, film=film, T=T)
    if arch == "lstm":
        return LSTMBaseline(num_classes, T=T)
    if arch == "transformer":
        return TransformerBaseline(num_classes, T=T)
    if arch == "stgcn":
        return STGCNBaseline(num_classes, T=T)
    raise ValueError(arch)
