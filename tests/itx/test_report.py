import csv

import pandas as pd

from itx.report import BETS, bets_markdown, core_summary, slice_table
from itx.run import RUN_FIELDS


def write_runs(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: 1 for k in RUN_FIELDS} | {"git_dirty": "False"} | r)


def slice_rows():
    mse = {(10, "early"): 0.40, (10, "middle"): 0.36, (10, "late"): 0.38,
           (40, "early"): 0.37, (40, "middle"): 0.369, (40, "late"): 0.371}
    return [{"key": f"s|{p}|{s}|{seed}", "percent": p, "segment": s, "seed": seed, "test_mse": m + 0.001 * (seed - 43),
             "train_windows": 3403 if p == 10 else 13613} for (p, s), m in mse.items() for seed in (42, 43, 44)]


def test_slices_range(tmp_path):
    write_runs(tmp_path / "runs.csv", slice_rows())
    table = slice_table(tmp_path / "runs.csv")
    row10 = table[(table.model == "iTransformer") & (table.percent == 10)].iloc[0]
    assert abs(row10.mse_early - 0.40) < 1e-9 and abs(row10.mse_middle - 0.36) < 1e-9
    assert abs(row10.rel_range - (0.40 - 0.36) / 0.38) < 1e-9 and bool(row10.range_gt_2pct)
    row40 = table[table.percent == 40].iloc[0]
    assert not bool(row40.range_gt_2pct)
    assert abs(row40.gain_10_to_40_early - (0.40 - 0.37) / 0.40) < 1e-9


def test_slices_include_partner(tmp_path):
    write_runs(tmp_path / "runs.csv", slice_rows())
    partner = tmp_path / "partner.csv"
    pd.DataFrame([{"model": "Author Linear", "experiment": "time_slice", "percent": p, "segment": s, "mse_mean": m}
                  for p in (10, 40) for s, m in (("early", 0.376), ("middle", 0.348), ("late", 0.351))]
                 ).to_csv(partner, index=False)
    table = slice_table(tmp_path / "runs.csv", partner)
    assert set(table.model) == {"iTransformer", "Author Linear"}


def test_core_summary(tmp_path):
    rows = [{"key": f"c|{p}|prefix|{seed}", "percent": p, "segment": "prefix", "seed": seed, "train_windows": d,
             "test_mse": m, "test_mae": m} for p, d, m in ((10, 3231, 0.5), (100, 34033, 0.4)) for seed in (42, 43, 44)]
    write_runs(tmp_path / "runs.csv", rows)
    summary = core_summary(tmp_path / "runs.csv")
    assert list(summary.percent) == [10, 100] and list(summary.n) == [3, 3] and list(summary.D) == [3231, 34033]


def test_bets_listed():
    text = bets_markdown(core_fit=None, slices=None)
    for bet in BETS:
        assert bet in text
    assert "участника 1" in text  # alpha comparison needs the teammate's fit


def test_missing_segment_leaves_range_undefined(tmp_path):
    rows = [r for r in slice_rows() if not (r["percent"] == 10 and r["segment"] == "late")]
    write_runs(tmp_path / "runs.csv", rows)
    table = slice_table(tmp_path / "runs.csv")
    row10 = table[table.percent == 10].iloc[0]
    assert pd.isna(row10.rel_range) and row10.range_gt_2pct is None
    assert "не определён" in bets_markdown(None, table)


def test_missing_runs_lists_absent_keys(tmp_path):
    from itx.report import missing_runs
    from itx.run import REPO_ROOT
    config = REPO_ROOT / "configs" / "itx" / "ettm1_itransformer.yaml"
    rows = [{"key": f"ettm1_itransformer|{p}|prefix|{s}", "percent": p, "segment": "prefix", "seed": s,
             "test_mse": 0.4} for p in (10, 15, 20, 30, 40, 60, 80) for s in (42, 43, 44)]
    write_runs(tmp_path / "runs.csv", rows)
    assert missing_runs(tmp_path / "runs.csv", config) == [f"ettm1_itransformer|100|prefix|{s}" for s in (42, 43, 44)]


def test_flat_curve_report_does_not_crash():
    import numpy as np
    from itx.fit import evaluate
    D = np.array([3231, 4942, 6653, 10076, 13498, 20343, 27188, 34033], float)
    text = bets_markdown(evaluate(D, np.full(8, 0.5)), None)
    assert "Н2" in text


def test_extra_runs_outside_the_grid_are_ignored(tmp_path):
    rows = [{"key": f"c|{p}|prefix|{s}", "percent": p, "segment": "prefix", "seed": s, "train_windows": d,
             "test_mse": m, "test_mae": m} for p, d, m in ((5, 1600, 0.9), (10, 3231, 0.5), (100, 34033, 0.4))
            for s in (42, 43, 44)]
    write_runs(tmp_path / "runs.csv", rows)
    keys = {f"c|{p}|prefix|{s}" for p in (10, 100) for s in (42, 43, 44)}
    assert list(core_summary(tmp_path / "runs.csv", keys).percent) == [10, 100]


def test_model_comparison_uses_partner_alpha():
    import numpy as np
    from itx.fit import evaluate
    D = np.array([3231, 4942, 6653, 10076, 13498, 20343, 27188, 34033], float)
    ours, theirs = evaluate(D, 0.3 + 2 * D ** -0.5), evaluate(D, 0.56 * D ** -0.04)
    text = bets_markdown(ours, None, partner_fit=theirs)
    assert "α NLinear: 0.0400" in text and "**подтвердилась**. Одинаковыми" in text
