"""Model factory for the three VOYA Lab comparison arms."""

from __future__ import annotations

from torch import nn

from .ctr_gcn import CTRGCN
from .hd_gcn import HDGCN


MODEL_NAMES = ("voya_handgcn", "hd_gcn", "ctr_gcn")


def build_model(name: str, input_dim: int, num_classes: int, *, base_width: int = 16) -> nn.Module:
    if name == "voya_handgcn":
        # The existing VOYA architecture, retained unchanged as a third arm.
        from processed.train_utils.models.hd_gcn import HandGCNModel
        return HandGCNModel(input_dim=input_dim, output_dim=num_classes)
    if name == "hd_gcn":
        return HDGCN(input_dim=input_dim, output_dim=num_classes, base_width=base_width)
    if name == "ctr_gcn":
        return CTRGCN(input_dim=input_dim, output_dim=num_classes, base_width=base_width)
    raise ValueError(f"Unknown model {name!r}; choose one of {MODEL_NAMES}")
