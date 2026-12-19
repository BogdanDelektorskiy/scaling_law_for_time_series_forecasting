"""ETTm1 splits, training subsets and sliding windows.

Two ways to choose the training subset:
- "prefix": the first p% of the training part, by the authors' formula (core grid);
- "early" / "middle" / "late": p% of the windows of the full training part, defined exactly
  as in the teammate's notebook (time-slice experiment), so both models see the same slices.
All windows are multivariate: every sample carries all 7 variables.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from itx.authors import add_to_syspath

MONTH = 30 * 24 * 4  # 15-minute steps in the authors' 30-day month
SEGMENTS = ("early", "middle", "late")


def ETTM1_BORDERS(seq_len: int) -> dict[str, tuple[int, int]]:
    """Row ranges of the three splits, as in the authors' Dataset_ETT_minute."""
    train_end, val_end, test_end = 12 * MONTH, 16 * MONTH, 20 * MONTH
    return {"train": (0, train_end), "val": (train_end - seq_len, val_end), "test": (val_end - seq_len, test_end)}


def train_rows_end(train_end: int, seq_len: int, percent: int) -> int:
    """End row of the first `percent`% of the training part (authors' formula)."""
    return (train_end - seq_len) * percent // 100 + seq_len


def slice_windows(n_windows: int, percent: int, segment: str) -> tuple[int, int]:
    """Window range [start, stop) of a time slice (teammate's definition)."""
    count = max(1, int(n_windows * percent / 100))
    starts = {"early": 0, "middle": (n_windows - count) // 2, "late": n_windows - count}
    if segment not in starts:
        raise ValueError(f"segment must be one of {SEGMENTS}, got {segment!r}")
    return starts[segment], starts[segment] + count


def make_windows(values: np.ndarray, marks: np.ndarray, seq_len: int, pred_len: int):
    """Cut consecutive rows into (x, y, x_mark) windows; window i starts at row i."""
    n = len(values) - seq_len - pred_len + 1
    if n < 1:
        raise ValueError(f"{len(values)} rows are too few for seq_len={seq_len}, pred_len={pred_len}")
    x = np.lib.stride_tricks.sliding_window_view(values, seq_len, axis=0)[:n].transpose(0, 2, 1)
    y = np.lib.stride_tricks.sliding_window_view(values[seq_len:], pred_len, axis=0)[:n].transpose(0, 2, 1)
    xm = np.lib.stride_tricks.sliding_window_view(marks, seq_len, axis=0)[:n].transpose(0, 2, 1)
    return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in (x, y, xm))


@dataclass
class Prepared:
    train: tuple
    val: tuple
    test: tuple
    D: int
    train_window_range: tuple[int, int]
    scaler_mean: list[float]
    scaler_std: list[float]


@lru_cache(maxsize=4)
def _load(csv_path: str, freq: str):
    """Scaled values and time features for all rows; the scaler is fit on the whole training part."""
    add_to_syspath()
    from utils.timefeatures import time_features

    frame = pd.read_csv(csv_path)
    values = frame[frame.columns[1:]].to_numpy()
    scaler = StandardScaler().fit(values[: ETTM1_BORDERS(0)["train"][1]])
    marks = time_features(pd.to_datetime(frame["date"].values), freq=freq).transpose(1, 0)
    return scaler.transform(values), marks, scaler


def prepare(csv_path: Path, seq_len: int, pred_len: int, percent: int, segment: str = "prefix",
            freq: str = "h") -> Prepared:
    if not 0 < percent <= 100:
        raise ValueError(f"percent must be in (0, 100], got {percent}")
    values, marks, scaler = _load(str(csv_path), freq)
    borders = ETTM1_BORDERS(seq_len)
    if len(values) < borders["test"][1]:  # a shortened file would silently shrink val/test
        raise ValueError(f"{csv_path}: {len(values)} rows, the ETTm1 splits need {borders['test'][1]}")
    train_end = borders["train"][1]
    if segment == "prefix":
        start, stop = 0, train_rows_end(train_end, seq_len, percent) - seq_len - pred_len + 1
    else:
        start, stop = slice_windows(train_end - seq_len - pred_len + 1, percent, segment)
    rows = {"train": (start, stop - 1 + seq_len + pred_len), "val": borders["val"], "test": borders["test"]}
    split = {name: make_windows(values[a:b], marks[a:b], seq_len, pred_len) for name, (a, b) in rows.items()}
    assert len(split["train"][0]) == stop - start, "window count differs from D"
    return Prepared(
        train=split["train"], val=split["val"], test=split["test"], D=stop - start,
        train_window_range=(start, stop),
        scaler_mean=scaler.mean_.tolist(), scaler_std=scaler.scale_.tolist(),
    )
