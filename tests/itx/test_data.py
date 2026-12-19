import numpy as np
import pytest

from itx.data import ETTM1_BORDERS, make_windows, prepare, slice_windows, train_rows_end

SEQ, PRED = 336, 192
CORE_PERCENTS = [10, 15, 20, 30, 40, 60, 80, 100]


def rows_from_windows(x, y):
    """Rebuild the contiguous rows that a set of consecutive windows was cut from."""
    return np.concatenate([x[:, 0].numpy(), x[-1, 1:].numpy(), y[-1].numpy()])


def test_train_rows_end_matches_authors():
    for p in CORE_PERCENTS:
        assert train_rows_end(34560, SEQ, p) == (34560 - SEQ) * p // 100 + SEQ
    assert train_rows_end(34560, SEQ, 10) - SEQ - PRED + 1 == 3231


def test_slice_windows_matches_partner():
    n = 34033
    assert slice_windows(n, 10, "early") == (0, 3403)
    assert slice_windows(n, 10, "middle") == (15315, 18718)
    assert slice_windows(n, 10, "late") == (30630, 34033)
    assert slice_windows(n, 40, "early") == (0, 13613)
    assert slice_windows(n, 40, "middle") == (10210, 23823)
    assert slice_windows(n, 40, "late") == (20420, 34033)
    with pytest.raises(ValueError):
        slice_windows(n, 10, "prefix")


def test_ettm1_borders():
    assert ETTM1_BORDERS(SEQ) == {"train": (0, 34560), "val": (34560 - SEQ, 46080), "test": (46080 - SEQ, 57600)}


def test_make_windows_alignment():
    values = np.arange(60 * 2, dtype=np.float32).reshape(60, 2)
    marks = np.arange(60 * 3, dtype=np.float32).reshape(60, 3)
    x, y, xm = make_windows(values, marks, seq_len=10, pred_len=4)
    n = 60 - 10 - 4 + 1
    assert x.shape == (n, 10, 2) and y.shape == (n, 4, 2) and xm.shape == (n, 10, 3)
    for i in (0, 7, n - 1):
        assert np.array_equal(x[i, -1].numpy(), values[i + 9])
        assert np.array_equal(y[i, 0].numpy(), values[i + 10])
        assert np.array_equal(xm[i, 0].numpy(), marks[i])
    assert np.array_equal(rows_from_windows(x, y), values)


def test_targets_stay_in_split(ettm1_csv):
    full = prepare(ettm1_csv, SEQ, PRED, percent=100)
    assert full.D == 34560 - SEQ - PRED + 1 == 34033
    assert rows_from_windows(*full.train[:2]).shape[0] == 34560  # last target row is 34559
    late = prepare(ettm1_csv, SEQ, PRED, percent=10, segment="late")
    assert late.train_window_range == (30630, 34033) and late.D == 3403
    assert np.array_equal(late.train[1][-1].numpy(), full.train[1][-1].numpy())
    assert np.array_equal(late.train[0][0].numpy(), full.train[0][30630].numpy())


def _authors_split(authors_dir, ettm1_csv, flag, percent=100):
    from data_provider.data_loader import Dataset_ETT_minute

    return Dataset_ETT_minute(
        root_path=str(ettm1_csv.parent), data_path=ettm1_csv.name, flag=flag, size=[SEQ, 48, PRED],
        features="M", target="OT", timeenc=1, freq="h", percent=percent,
    )


@pytest.mark.parametrize("percent", [10, 100])
def test_matches_authors_rows(authors_dir, ettm1_csv, percent):
    ours = prepare(ettm1_csv, SEQ, PRED, percent=percent)
    for split in ("train", "val", "test"):
        theirs = _authors_split(authors_dir, ettm1_csv, split, percent if split == "train" else 100)
        x, y, xm = getattr(ours, split)
        np.testing.assert_allclose(rows_from_windows(x, y), theirs.data_x, rtol=0, atol=1e-6)
        np.testing.assert_allclose(xm[:, 0].numpy(), theirs.data_stamp[: len(xm)], rtol=0, atol=1e-6)


def test_test_window_count_matches_authors(authors_dir, ettm1_csv):
    ours = prepare(ettm1_csv, SEQ, PRED, percent=10)
    theirs = _authors_split(authors_dir, ettm1_csv, "test")
    assert len(ours.test[0]) == theirs.tot_len == 11329


def test_authors_loader_is_single_channel(authors_dir, ettm1_csv):
    """Audit finding: the authors' MixedDatasets loader yields one variable per sample."""
    theirs = _authors_split(authors_dir, ettm1_csv, "test")
    assert theirs[0][0].shape == (SEQ, 1)
    assert len(theirs) == theirs.tot_len * 7
    ours = prepare(ettm1_csv, SEQ, PRED, percent=10)
    assert ours.test[0].shape[-1] == 7
