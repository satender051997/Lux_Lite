"""HWGATE (Patra et al., 2025) as an extra recogniser for INCLUDE-Lux. See data.py for the input adapter."""
import torch
import torch.nn as nn

from .model import Model
from .params import HWGATEParams
from .data import SRC_LEN


class HWGATENet(nn.Module):
    """Official HWGATE network behind the same interface as luxhand.models (dict output)."""

    def __init__(self, num_classes):
        super().__init__()
        p = HWGATEParams({"src_len": SRC_LEN, "num_class": num_classes}, 2, torch.device("cpu"))
        self.net = Model(*p.get_model_params())

    def forward(self, x, conf=None, light=None):
        emb = self.net.forward_features(x)
        logits = self.net.head(emb)
        z = torch.zeros(x.shape[0], 1, device=x.device)
        return {"logits": logits, "emb": emb, "part_emb": z, "part_rel": z}

    def _apply(self, fn, *args, **kwargs):
        # the official model keeps adjacency masks as plain tensors (not buffers): move them with the model
        super()._apply(fn, *args, **kwargs)
        for layer in self.net.layers:
            layer.adj_mat = fn(layer.adj_mat)
            for blk in layer.blocks:
                if blk.attn.adj_mat is not None:
                    blk.attn.adj_mat = fn(blk.attn.adj_mat)
        return self
