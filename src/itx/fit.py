"""Scaling-curve fits and the pre-registered criteria (PREREGISTRATION.md, section 2).

Forms (same as the group's first NLinear analysis):
    constant          y = c
    log               y = a + b ln D
    quadratic         y = a + b ln D + c (ln D)^2
    power_no_offset   y = B D^-alpha
    power_offset      y = A + B D^-alpha        (the paper's form)
Each form is judged by leave-one-fraction-out (LOO) prediction error.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar

FORMS = ("constant", "log", "quadratic", "power_no_offset", "power_offset")
# Power forms are fitted on x = D / d_ref (d_ref = smallest D of the full grid), so the bounds do not depend
# on the units of D (windows or windows x channels) and alpha is the same for both. B is the amplitude at
# D = d_ref; params also report B_raw = B * d_ref**alpha, the amplitude in the units of D.
POWER_BOUNDS = {"power_offset": ([0, 0, 0], [1, 100, 5]), "power_no_offset": ([0, 0], [100, 5])}
ALPHA_GRID = np.linspace(0.0, 5.0, 2001)
TIE_ABS = 1e-8  # LOO RMSE differences below this (MSE ~0.4) count as ties
PARAM_NAMES = {"power_offset": ("A", "B", "alpha"), "power_no_offset": ("B", "alpha"),
               "constant": ("c",), "log": ("b", "a"), "quadratic": ("c", "b", "a")}


def _power(x, a, b, alpha):
    return a + b * np.power(x, -alpha)


def _power0(x, b, alpha):
    return b * np.power(x, -alpha)


def _linear_part(x, y, alpha, lo, hi, offset):
    """For a fixed alpha the amplitudes are linear: bounded least squares, exact."""
    basis = np.power(x, -alpha)
    if offset:
        sol = lsq_linear(np.column_stack([np.ones_like(x), basis]), y, bounds=(lo[:2], hi[:2]), method="bvls")
        coef = sol.x
    else:
        coef = np.array([np.clip(basis @ y / (basis @ basis), lo[0], hi[0])])
    pred = (coef[0] + coef[1] * basis) if offset else coef[0] * basis
    return float(np.sum((pred - y) ** 2)), coef


def _profile_fit(x, y, lo, hi, offset):
    """Minimise SSE over alpha in its bounds: dense grid, then a bounded 1-D refinement around the best node."""
    alpha_lo, alpha_hi = lo[-1], hi[-1]
    grid = ALPHA_GRID[(ALPHA_GRID >= alpha_lo) & (ALPHA_GRID <= alpha_hi)]
    sse = [_linear_part(x, y, a, lo, hi, offset)[0] for a in grid]
    i = int(np.argmin(sse))
    left, right = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best_alpha = float(grid[i])
    if right > left:
        res = minimize_scalar(lambda a: _linear_part(x, y, a, lo, hi, offset)[0], bounds=(left, right),
                              method="bounded", options={"xatol": 1e-12})
        if res.fun <= sse[i]:
            best_alpha = float(res.x)
    return best_alpha, _linear_part(x, y, best_alpha, lo, hi, offset)[1]


@dataclass
class FitResult:
    form: str
    ok: bool
    params: dict = field(default_factory=dict)
    at_bound: list[str] = field(default_factory=list)
    predict: Callable[[np.ndarray], np.ndarray] = lambda d: np.full(np.shape(d), np.nan)


def _at_bound(value: float, lo: float, hi: float) -> bool:
    return abs(value - lo) <= 1e-6 * max(1.0, abs(lo)) or abs(hi - value) <= 1e-6 * max(1.0, abs(hi))


def fit(form: str, D, y, d_ref: float | None = None) -> FitResult:
    D, y = np.asarray(D, float), np.asarray(y, float)
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(D)) and np.all(D > 0)) or len(y) < 2:
        return FitResult(form, ok=False)
    if form == "constant":
        c = float(y.mean())
        return FitResult(form, True, {"c": c}, [], lambda d: np.full(np.shape(d), c))
    if form in ("log", "quadratic"):
        if len(np.unique(D)) <= (1 if form == "log" else 2):  # underdetermined
            return FitResult(form, ok=False)
        try:
            coef = np.polyfit(np.log(D), y, 1 if form == "log" else 2)
        except (ValueError, np.linalg.LinAlgError):
            return FitResult(form, ok=False)
        return FitResult(form, True, dict(zip(PARAM_NAMES[form], map(float, coef))), [],
                         lambda d: np.polyval(coef, np.log(d)))
    d_ref = float(D.min() if d_ref is None else d_ref)
    x = D / d_ref
    lo, hi = POWER_BOUNDS[form]
    func = _power if form == "power_offset" else _power0
    try:
        alpha, coef = _profile_fit(x, y, lo, hi, offset=form == "power_offset")
    except (RuntimeError, ValueError, np.linalg.LinAlgError):
        return FitResult(form, ok=False)
    params = np.array([*coef, alpha])
    if not np.all(np.isfinite(params)):
        return FitResult(form, ok=False)
    names = PARAM_NAMES[form]
    at_bound = [n for n, v, l, h in zip(names, params, lo, hi) if _at_bound(v, l, h)]
    out = dict(zip(names, map(float, params)))
    out["B_raw"] = out["B"] * d_ref ** out["alpha"]
    out["d_ref"] = d_ref
    return FitResult(form, True, out, at_bound, lambda d: func(np.asarray(d, float) / d_ref, *params))


def loo(form: str, D, y, d_ref: float | None = None) -> dict:
    """Leave-one-fraction-out: refit without point i and predict it, for every i.
    The RMSE is defined only when every fold succeeds (all forms are judged on the same held-out points)."""
    D, y = np.asarray(D, float), np.asarray(y, float)
    d_ref = float(D.min() if d_ref is None else d_ref)
    errors = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        result = fit(form, D[keep], y[keep], d_ref)
        errors.append(float(result.predict(D[i:i + 1])[0] - y[i]) if result.ok else float("nan"))
    errors = np.array(errors)
    failed = int(np.sum(~np.isfinite(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2))) if failed == 0 and len(errors) else float("nan")
    mean_y = float(np.mean(y)) if np.all(np.isfinite(y)) else float("nan")
    return {"rmse": rmse, "rel_rmse": rmse / mean_y if mean_y else float("nan"), "errors": errors.tolist(),
            "failed": failed}


def _r2(y, pred) -> float:
    if np.ptp(y) == 0:  # identical observations: R2 undefined (rounding would make the denominator tiny, not 0)
        return float("nan")
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def evaluate(D, y) -> dict:
    """All forms plus the pre-registered criteria for the power law with offset.
    A criterion that cannot be computed (failed folds, zero-error baseline) is None, not False."""
    order = np.argsort(D)
    D, y = np.asarray(D, float)[order], np.asarray(y, float)[order]
    d_ref = float(D.min())
    forms = {}
    for form in FORMS:
        full = fit(form, D, y, d_ref)
        forms[form] = {"ok": full.ok, "params": full.params, "at_bound": full.at_bound,
                       "r2": _r2(y, full.predict(D)) if full.ok else float("nan"), "loo": loo(form, D, y, d_ref)}
    power = forms["power_offset"]["loo"]["rmse"]
    const = forms["constant"]["loo"]["rmse"]
    others = [forms[f]["loo"]["rmse"] for f in FORMS if f != "power_offset"]
    rel = forms["power_offset"]["loo"]["rel_rmse"]
    defined = np.isfinite(power) and all(np.isfinite(o) for o in others)
    # an error-free constant baseline (flat curve) leaves "better than constant" and the form undefined
    flat = not np.isfinite(const) or const <= TIE_ABS
    return {
        "D": D.tolist(), "y": y.tolist(), "d_ref": d_ref, "forms": forms,
        "mse_100_below_10": bool(y[-1] < y[0]),
        "power_rel_le_5pct": bool(rel <= 0.05) if np.isfinite(rel) else None,
        "power_20pct_better_than_constant": bool(power <= 0.8 * const) if np.isfinite(power) and not flat else None,
        # "as well or better" includes numerical ties (e.g. A at 0 makes the two power forms identical);
        # the absolute part covers near-exact fits, where a relative margin alone is below optimizer accuracy
        "form_identified": bool(all(o > power * (1 + 1e-6) + TIE_ABS for o in others))
                           if defined and not flat else None,
    }
