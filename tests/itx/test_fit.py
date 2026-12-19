import numpy as np

from itx.fit import FORMS, evaluate, fit, loo

# Training windows of the core grid (10..100% of ETTm1 train, authors' formula).
D = np.array([(34560 - 336) * p // 100 + 336 - 336 - 192 + 1 for p in (10, 15, 20, 30, 40, 60, 80, 100)], float)


def test_recovers_known_power_law():
    y = 0.3 + 2 * D ** -0.5
    result = fit("power_offset", D, y)
    assert result.ok and result.at_bound == []
    assert abs(result.params["alpha"] - 0.5) < 0.01
    assert abs(result.params["A"] - 0.3) < 0.005
    assert np.allclose(result.predict(D), y, atol=1e-5)


def test_criteria_flags():
    report = evaluate(D, 0.3 + 2 * D ** -0.5)
    assert report["mse_100_below_10"] and report["power_rel_le_5pct"]
    assert report["power_20pct_better_than_constant"] and report["form_identified"]
    assert set(report["forms"]) == set(FORMS)


def test_at_bound_flagged():
    """As in the group's first NLinear run: the best A is negative, so it stops at its bound 0
    and the power law with offset becomes the power law without offset."""
    y = 0.56 * D ** -0.04 - 0.05
    result = fit("power_offset", D, y)
    assert result.ok and result.at_bound == ["A"]
    report = evaluate(D, y)
    assert report["forms"]["power_offset"]["at_bound"] == ["A"]
    assert report["form_identified"] is False  # power without offset predicts as well


def test_reproduces_group_first_run():
    """Same numbers as notebooks/01_first_run.ipynb (NLinear, ETTm1, D = windows x 7 channels)."""
    y = [0.378571, 0.368184, 0.363502, 0.362624, 0.365757, 0.357908, 0.342841, 0.338402]
    report = evaluate(D * 7, y)
    power = report["forms"]["power_offset"]
    assert power["at_bound"] == ["A"]
    assert abs(power["params"]["alpha"] - 0.0400) < 5e-4 and abs(power["params"]["B_raw"] - 0.5649) < 5e-4
    assert abs(power["r2"] - 0.837) < 1e-3
    assert abs(power["loo"]["rmse"] - 0.006436) < 2e-5
    assert abs(report["forms"]["log"]["loo"]["rmse"] - 0.006354) < 2e-5
    assert abs(report["forms"]["constant"]["loo"]["rmse"] - 0.014164) < 2e-5
    assert report["form_identified"] is False


def test_failed_fit_does_not_crash():
    y = 0.3 + 2 * D ** -0.5
    y[3] = np.nan
    assert fit("power_offset", D, y).ok is False
    result = loo("power_offset", D, y)
    # 7 folds train on the NaN point and fail; the 8th predicts it and its error is NaN
    assert result["failed"] == len(D) and np.isnan(result["rmse"])
    report = evaluate(D, y)
    assert "power_offset" in report["forms"]


def test_alpha_does_not_depend_on_units_of_D():
    """Windows and windows x 7 channels are the same data: alpha and the LOO error must agree,
    also for a steep curve whose raw-unit amplitude would be huge."""
    y = 0.35 + 0.2 * (D / D.min()) ** -1.5
    a, b = evaluate(D, y), evaluate(D * 7, y)
    pa, pb = a["forms"]["power_offset"], b["forms"]["power_offset"]
    assert abs(pa["params"]["alpha"] - 1.5) < 1e-4 and abs(pb["params"]["alpha"] - 1.5) < 1e-4
    assert pa["at_bound"] == pb["at_bound"] == []
    assert pa["loo"]["rel_rmse"] < 1e-4 and pb["loo"]["rel_rmse"] < 1e-4


def test_small_interior_amplitude_is_not_at_bound():
    result = fit("power_no_offset", D, 0.56 * D ** -0.04)
    assert result.at_bound == []
    assert abs(result.params["B_raw"] - 0.56) < 1e-6 and abs(result.params["alpha"] - 0.04) < 1e-6


def test_nested_forms_agree_when_offset_is_zero():
    """With the best A at its bound 0 the offset form must reach the no-offset optimum, not stop short."""
    y = 0.56 * D ** -0.04 - 0.05
    sse = {f: float(np.sum((fit(f, D, y).predict(D) - y) ** 2)) for f in ("power_offset", "power_no_offset")}
    assert sse["power_offset"] <= sse["power_no_offset"] * (1 + 1e-9)


def test_failed_fold_makes_criteria_undefined():
    y = 0.3 + 2 * D ** -0.5
    y[3] = np.nan
    report = evaluate(D, y)
    assert np.isnan(report["forms"]["power_offset"]["loo"]["rmse"])
    assert report["form_identified"] is None and report["power_rel_le_5pct"] is None


def test_flat_curve_does_not_crash():
    report = evaluate(D, np.full(len(D), 0.5))
    assert report["forms"]["constant"]["loo"]["rmse"] == 0
    assert np.isnan(report["forms"]["constant"]["r2"])


def test_exact_no_offset_law_is_a_tie_not_identified():
    """Round-2 review: alpha between grid nodes, data from the no-offset law; the forms must tie."""
    report = evaluate(D, 0.5 * (D / D.min()) ** -3.14159)
    assert report["form_identified"] is False


def test_flat_curve_verdicts_are_undefined():
    for level in (0.3, 0.7):
        report = evaluate(D, np.full(len(D), level))
        assert report["power_20pct_better_than_constant"] is None and report["form_identified"] is None


def test_bad_D_is_a_failed_fit_not_an_exception():
    for bad in (0.0, -1.0, np.nan):
        d = D.copy()
        d[2] = bad
        assert fit("power_offset", d, 0.3 + 2 * D ** -0.5).ok is False


def test_underdetermined_quadratic_fails():
    assert fit("quadratic", D[:2], [0.6, 0.5]).ok is False
