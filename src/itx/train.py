"""One training run: AdamW + exponential LR decay, early stopping on the full validation set.

Unlike the authors' code (validation loader with shuffle=True, drop_last=True), validation and
test here go over every window in a fixed order, and the test set is evaluated once, with the
weights of the epoch that had the lowest validation MSE.
"""

import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from itx.data import Prepared
from itx.models import build_model


@dataclass
class RunResult:
    val_mse: float
    test_mse: float
    test_mae: float
    best_epoch: int
    epochs_ran: int
    seconds: float
    n_params: int
    val_windows: int
    test_windows: int
    val_curve: list[float] = field(default_factory=list)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(model, split, batch: int, device: str) -> tuple[float, float, int]:
    """MSE and MAE over all elements of all windows, in order; returns the window count too."""
    model.eval()
    x, y, xm = split
    se = ae = 0.0
    seen = 0
    for lo in range(0, len(x), batch):
        pred = model(x[lo:lo + batch].to(device), xm[lo:lo + batch].to(device))
        err = pred - y[lo:lo + batch].to(device)
        se += float(err.pow(2).sum())
        ae += float(err.abs().sum())
        seen += len(err)
    count = y.numel()
    return se / count, ae / count, seen


def train_one(model_cfg: dict, train_cfg: dict, data: Prepared, seed: int, device: str) -> RunResult:
    set_seed(seed)
    model = build_model(model_cfg, n_channels=data.train[0].shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=train_cfg["gamma"])
    x, y, xm = (t.to(device) for t in data.train)
    order_rng = torch.Generator().manual_seed(seed)

    best, best_state, best_epoch, stale, curve = float("inf"), None, 0, 0, []
    started = time.time()
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        model.train()
        for ids in torch.randperm(len(x), generator=order_rng).split(train_cfg["batch"]):
            ids = ids.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((model(x[ids], xm[ids]) - y[ids]) ** 2)
            loss.backward()
            optimizer.step()
        val_mse, _, val_windows = evaluate(model, data.val, train_cfg["eval_batch"], device)
        curve.append(val_mse)
        if val_mse < best - 1e-8:
            best, best_epoch, stale = val_mse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        scheduler.step()
        if stale >= train_cfg["patience"]:
            break

    model.load_state_dict(best_state)
    test_mse, test_mae, test_windows = evaluate(model, data.test, train_cfg["eval_batch"], device)
    return RunResult(
        val_mse=best, test_mse=test_mse, test_mae=test_mae, best_epoch=best_epoch, epochs_ran=len(curve),
        seconds=round(time.time() - started, 2), n_params=sum(p.numel() for p in model.parameters()),
        val_windows=val_windows, test_windows=test_windows, val_curve=curve,
    )
