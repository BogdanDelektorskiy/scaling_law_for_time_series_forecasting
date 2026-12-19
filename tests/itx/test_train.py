import numpy as np

from itx.data import Prepared, make_windows
from itx.train import train_one

SEQ, PRED = 48, 12
MODEL = {"name": "iTransformer", "seq_len": SEQ, "pred_len": PRED, "d_model": 16, "e_layers": 1,
         "n_heads": 2, "d_ff": 16, "dropout": 0.0}
TRAIN = {"lr": 0.003, "weight_decay": 1e-4, "gamma": 0.97, "batch": 32, "max_epochs": 6, "patience": 3,
         "eval_batch": 16}


def synthetic(n_test_windows=37):
    rng = np.random.default_rng(0)
    t = np.arange(600)
    values = np.stack([np.sin(t / 8), np.cos(t / 13)], axis=1) + 0.05 * rng.standard_normal((600, 2))
    marks = np.stack([np.sin(t / 96), np.cos(t / 96)], axis=1)
    rows = n_test_windows + SEQ + PRED - 1
    parts = {"train": (0, 300), "val": (300 - SEQ, 420), "test": (420 - SEQ, 420 - SEQ + rows)}
    split = {k: make_windows(values[a:b], marks[a:b], SEQ, PRED) for k, (a, b) in parts.items()}
    return Prepared(train=split["train"], val=split["val"], test=split["test"], D=len(split["train"][0]),
                    train_window_range=(0, len(split["train"][0])), scaler_mean=[0.0, 0.0], scaler_std=[1.0, 1.0])


def test_train_reduces_val_loss(authors_dir):
    result = train_one(MODEL, TRAIN, synthetic(), seed=42, device="cpu")
    assert min(result.val_curve) < 0.9 * result.val_curve[0]


def test_same_seed_same_result(authors_dir):
    data = synthetic()
    a = train_one(MODEL, TRAIN, data, seed=43, device="cpu")
    b = train_one(MODEL, TRAIN, data, seed=43, device="cpu")
    assert abs(a.test_mse - b.test_mse) < 1e-7 and a.val_curve == b.val_curve


def test_eval_uses_all_windows(authors_dir):
    result = train_one(MODEL, {**TRAIN, "max_epochs": 1}, synthetic(n_test_windows=37), seed=42, device="cpu")
    assert result.test_windows == 37


def test_checkpoint_is_best_val(authors_dir):
    result = train_one(MODEL, TRAIN, synthetic(), seed=44, device="cpu")
    assert result.val_mse == min(result.val_curve)
    assert result.best_epoch == int(np.argmin(result.val_curve)) + 1
    assert result.epochs_ran == len(result.val_curve)
