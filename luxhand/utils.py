import random
import numpy as np
import torch

from .models import build_model


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    if a.get("arch") == "hwgate":
        from .hwgate import HWGATENet
        model = HWGATENet(len(ck["classes"]))
        model.load_state_dict(ck["state_dict"])
        return model.to(device).eval(), ck["classes"], a
    model = build_model(a["arch"], len(ck["classes"]), gate=a["gate"], complete=a["complete"],
                        film=a["film"], T=a["T"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["classes"], a


@torch.no_grad()
def run_inference(model, loader, device):
    """Returns logits, labels, embeddings, part embeddings, part reliabilities (all numpy)."""
    model.eval()
    L, Y, E, PE, PR = [], [], [], [], []
    for b in loader:
        out = model(b["x"].to(device), b["conf"].to(device), b["light"].to(device))
        L.append(out["logits"].float().cpu()); Y.append(b["y"])
        E.append(out["emb"].float().cpu()); PE.append(out["part_emb"].float().cpu())
        PR.append(out["part_rel"].float().cpu())
    cat = lambda z: torch.cat(z).numpy()
    return cat(L), cat(Y), cat(E), cat(PE), cat(PR)


def topk_acc(logits, y, k=1):
    k = min(k, logits.shape[1])
    top = np.argsort(-logits, axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean()) if len(y) else float("nan")
