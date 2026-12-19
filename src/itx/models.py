"""The authors' iTransformer behind a simple forward(x, x_mark) interface."""

import argparse

import torch
from torch import nn

from itx.authors import add_to_syspath


class ITransformer(nn.Module):
    """iTransformer from the authors' code (encoder-only, so the decoder inputs are unused zeros)."""

    def __init__(self, cfg: dict):
        super().__init__()
        add_to_syspath()
        from model.iTransformer import Model

        self.pred_len = cfg["pred_len"]
        self.net = Model(argparse.Namespace(
            seq_len=cfg["seq_len"], pred_len=cfg["pred_len"], d_model=cfg["d_model"], e_layers=cfg["e_layers"],
            n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], dropout=cfg["dropout"],
            use_norm=1, embed="timeF", freq="h", class_strategy="projection", activation="gelu", factor=1,
            output_attention=False,
        ))

    def forward(self, x: torch.Tensor, x_mark: torch.Tensor) -> torch.Tensor:
        b, _, c = x.shape
        dec = x.new_zeros(b, self.pred_len, c)
        dec_mark = x_mark.new_zeros(b, self.pred_len, x_mark.shape[-1])
        return self.net(x, x_mark, dec, dec_mark)


def build_model(cfg: dict, n_channels: int) -> nn.Module:
    if cfg["name"] != "iTransformer":
        raise ValueError(f"unknown model {cfg['name']!r}")
    return ITransformer(cfg)  # iTransformer takes any number of variables; n_channels is not a parameter
