"""Tables, plots and the status of every pre-registered bet for part 2.

    python -m itx.report --results results/itx --out results/itx/analysis \
        [--partner-slices path/to/ETTm1_NLinear_slice_and_author_summary.csv]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from itx.fit import FORMS, evaluate, fit
from itx.run import REPO_ROOT, expand_grid, export_grid, load_config, load_runs, run_key

# Bets of PREREGISTRATION.md, section 6, that part 2 can check (titles as in the table there).
BETS = {
    "Ядро": "Обе модели покажут более низкий MSE на 100% данных, чем на 10%",
    "Аппроксимация": "Ошибка LOO степенной функции не выше 5% и минимум на 20% ниже, чем у постоянной",
    "Н2": "Преимущество степенной функции над логарифмической и квадратичной менее выражено, чем над постоянной",
    "Расширение": "Для обеих моделей хотя бы при одной доле данных размах MSE между периодами превысит 2%",
    "Сравнение моделей": "Одинаковый показатель α для двух архитектур не ожидается",
}


def _frame(runs_csv: Path, keys: set[str] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame([r for r in load_runs(runs_csv) if keys is None or r["key"] in keys])
    for col in ("percent", "seed", "train_windows", "epochs_ran", "batch_size"):
        frame[col] = pd.to_numeric(frame[col])
    for col in ("test_mse", "test_mae", "seconds"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def expected_keys(config_path: Path) -> list[str]:
    cfg = load_config(config_path)
    return [run_key(cfg["experiment"], j) for j in expand_grid(cfg)]


def missing_runs(runs_csv: Path, config_path: Path) -> list[str]:
    """Keys of the configured grid that runs.csv does not have yet."""
    have = {r["key"] for r in load_runs(runs_csv)}
    return [k for k in expected_keys(config_path) if k not in have]


def core_summary(runs_csv: Path, keys: set[str] | None = None) -> pd.DataFrame:
    frame = _frame(runs_csv, keys)
    frame = frame[frame.segment == "prefix"].copy()
    # optimizer steps actually made (no drop_last in src/itx/train.py), asked for by the pre-registration
    frame["steps"] = np.ceil(frame.train_windows / frame.batch_size) * frame.epochs_ran
    return (frame.groupby("percent").agg(
        D=("train_windows", "first"), n=("test_mse", "count"), mse_mean=("test_mse", "mean"),
        mse_sd=("test_mse", "std"), mae_mean=("test_mae", "mean"), mae_sd=("test_mae", "std"),
        epochs_mean=("epochs_ran", "mean"), steps_mean=("steps", "mean"), seconds_mean=("seconds", "mean"),
    ).reset_index())


def _slice_stats(means: pd.DataFrame) -> pd.DataFrame:
    """means: model, percent, segment, mse_mean -> one row per model and fraction."""
    wide = means.pivot_table(index=["model", "percent"], columns="segment", values="mse_mean").reset_index()
    wide = wide.rename(columns={s: f"mse_{s}" for s in ("early", "middle", "late")})
    cols = ["mse_early", "mse_middle", "mse_late"]
    wide = wide.reindex(columns=["model", "percent", *cols])
    block = wide[cols]
    # a missing segment leaves the range undefined (NaN) instead of being computed from the others
    wide["rel_range"] = (block.max(axis=1, skipna=False) - block.min(axis=1, skipna=False)) / block.mean(axis=1, skipna=False)
    wide.loc[~np.isfinite(wide["rel_range"]), "rel_range"] = np.nan
    wide["range_gt_2pct"] = [None if np.isnan(v) else bool(v > 0.02) for v in wide["rel_range"]]
    early = wide.pivot(index="model", columns="percent", values="mse_early")
    gain = (early[10] - early[40]) / early[10] if {10, 40} <= set(early.columns) else pd.Series(dtype=float)
    wide["gain_10_to_40_early"] = wide["model"].map(gain)
    return wide


def slice_table(runs_csv: Path, partner_csv: Path | None = None, keys: set[str] | None = None) -> pd.DataFrame:
    frame = _frame(runs_csv, keys)
    frame = frame[frame.segment.isin(["early", "middle", "late"])]
    ours = frame.groupby(["percent", "segment"]).agg(mse_mean=("test_mse", "mean"), mse_sd=("test_mse", "std"),
                                                     n=("test_mse", "count")).reset_index()
    ours.insert(0, "model", "iTransformer")
    parts = [ours]
    if partner_csv is not None and Path(partner_csv).exists():
        partner = pd.read_csv(partner_csv)
        if "experiment" in partner.columns:
            partner = partner[partner.experiment == "time_slice"]
        parts.append(partner[["model", "percent", "segment", "mse_mean"]])
    return _slice_stats(pd.concat(parts, ignore_index=True))


def _verdict(ok) -> str:
    return "нет данных" if ok is None else ("подтвердилась" if ok else "не подтвердилась")


def bets_markdown(core_fit: dict | None, slices: pd.DataFrame | None, core_note: str = "сетка ядра ещё не посчитана.",
                  slices_note: str = "срезы ещё не посчитаны.", partner_fit: dict | None = None) -> str:
    lines = ["# Ставки pre-registration: часть 2 (iTransformer)", "",
             "Проверка по `results/itx/analysis`; формулировки ставок из `PREREGISTRATION.md`, раздел 6.", ""]

    def add(title, ok, detail):
        lines.extend([f"## {title}", f"- Ставка: {BETS[title]}.", f"- Итог для iTransformer: **{_verdict(ok)}**.",
                      f"- Числа: {detail}", ""])

    if core_fit is None:
        for title in ("Ядро", "Аппроксимация", "Н2"):
            add(title, None, core_note)
    else:
        y, forms = core_fit["y"], core_fit["forms"]
        rmse = {f: forms[f]["loo"]["rmse"] for f in FORMS}
        add("Ядро", core_fit["mse_100_below_10"], f"MSE на 10% = {y[0]:.4f}, на 100% = {y[-1]:.4f}.")
        crit = (core_fit["power_rel_le_5pct"], core_fit["power_20pct_better_than_constant"])
        add("Аппроксимация", None if None in crit else all(crit),
            f"отн. LOO RMSE = {forms['power_offset']['loo']['rel_rmse']:.2%}; LOO RMSE степенной "
            f"{rmse['power_offset']:.5f} против постоянной {rmse['constant']:.5f}.")
        adv = {f: 1 - rmse["power_offset"] / rmse[f]
               if np.isfinite(rmse[f]) and np.isfinite(rmse["power_offset"]) and rmse[f] > 0 else float("nan")
               for f in ("constant", "log", "quadratic")}
        ident = core_fit["form_identified"]
        n2 = None if any(np.isnan(v) for v in adv.values()) else max(adv["log"], adv["quadratic"]) < adv["constant"]
        add("Н2", n2,
            "выигрыш степенной функции в LOO RMSE: над постоянной {constant:.1%}, над логарифмической {log:.1%}, "
            "над квадратичной {quadratic:.1%}; форма закона {ident}.".format(
                **adv, ident="не определена (часть подгонок не сошлась)" if ident is None
                else "выделяется однозначно" if ident else "не выделяется однозначно"))
    if slices is None or slices.empty:
        add("Расширение", None, slices_note)
    else:
        ours = slices[slices.model == "iTransformer"]
        flags = list(ours.range_gt_2pct)
        verdict = True if True in flags else (None if None in flags or not flags else False)
        detail = "; ".join(f"{r.model}, {int(r.percent)}%: размах "
                           + ("не определён, нет всех трёх срезов" if np.isnan(r.rel_range) else f"{r.rel_range:.1%}")
                           for r in slices.itertuples())
        add("Расширение", verdict, detail + ".")
    alpha = None if core_fit is None else core_fit["forms"]["power_offset"]["params"].get("alpha")
    other = None if partner_fit is None else partner_fit["forms"]["power_offset"]["params"].get("alpha")
    lines.extend(["## Сравнение моделей", f"- Ставка: {BETS['Сравнение моделей']}.",
                  f"- α iTransformer: {'нет данных' if alpha is None else f'{alpha:.4f}'}; "
                  f"α NLinear: {'нет данных (нужна подгонка участника 1)' if other is None else f'{other:.4f}'}.",
                  "- Итог: **" + ("нет данных" if alpha is None or other is None else
                                  "подтвердилась" if abs(alpha - other) > 0.01 else "не подтвердилась") + "**. "
                  "Одинаковыми считаем α, отличающиеся меньше чем на 0.01. Это оценка по средним, без доверительных интервалов.",
                  ""])
    return "\n".join(lines)


def _plot_core(summary: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D, y = summary.D.to_numpy(float), summary.mse_mean.to_numpy(float)
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.errorbar(D, y, yerr=summary.mse_sd, fmt="o", color="black", capsize=3, label="iTransformer: среднее ± SD (3 сида)")
    dense = np.geomspace(D.min(), D.max(), 200)
    for form in FORMS:
        result = fit(form, D, y)
        if result.ok:
            ax.plot(dense, result.predict(dense), lw=1.2, label=form)
    ax.set(xscale="log", xlabel="D, число обучающих окон", ylabel="Test MSE", title="ETTm1, iTransformer")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/itx"))
    parser.add_argument("--out", type=Path, default=Path("results/itx/analysis"))
    parser.add_argument("--partner-slices", type=Path)
    parser.add_argument("--partner-core", type=Path, help="NLinear means per fraction: columns D_windows, mse_mean")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    configs = REPO_ROOT / "configs" / "itx"
    core_fit = slices = None
    notes = {}
    core_csv = args.results / "ettm1_itransformer" / "runs.csv"
    core_outputs = [args.out / n for n in ("core_summary.csv", "core_fit.json", "core_itransformer.png")]
    core_outputs.append(args.results / "ETTm1_iTransformer_grid.csv")
    keys = set(expected_keys(configs / "ettm1_itransformer.yaml"))
    missing = missing_runs(core_csv, configs / "ettm1_itransformer.yaml")
    if missing:  # a partial grid would put the wrong points at the 10% and 100% ends
        notes["core_note"] = f"сетка ядра неполная: нет {len(missing)} прогонов ({', '.join(missing[:3])}...)."
        print("core grid incomplete:", notes["core_note"])
        for path in core_outputs:  # no stale results next to an "undefined" verdict
            path.unlink(missing_ok=True)
    else:
        summary = core_summary(core_csv, keys)
        summary.to_csv(args.out / "core_summary.csv", index=False)
        core_fit = evaluate(summary.D.to_numpy(float), summary.mse_mean.to_numpy(float))
        (args.out / "core_fit.json").write_text(json.dumps(_jsonable(core_fit), indent=2, ensure_ascii=False),
                                                encoding="utf-8")
        _plot_core(summary, args.out / "core_itransformer.png")
        export_grid(core_csv, args.results / "ETTm1_iTransformer_grid.csv", keys)
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    slices_csv = args.results / "ettm1_slices" / "runs.csv"
    missing = missing_runs(slices_csv, configs / "ettm1_slices.yaml")
    if missing:
        notes["slices_note"] = f"срезы неполные: нет {len(missing)} прогонов ({', '.join(missing[:3])}...)."
        print("slices incomplete:", notes["slices_note"])
        (args.out / "slices.csv").unlink(missing_ok=True)
    else:
        slices = slice_table(slices_csv, args.partner_slices, set(expected_keys(configs / "ettm1_slices.yaml")))
        slices.to_csv(args.out / "slices.csv", index=False)
        print(slices.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    partner_fit = None
    if args.partner_core is not None and args.partner_core.exists():
        partner = pd.read_csv(args.partner_core).sort_values("D_windows")
        partner_fit = evaluate(partner.D_windows.to_numpy(float), partner.mse_mean.to_numpy(float))
        (args.out / "partner_nlinear_fit.json").write_text(json.dumps(_jsonable(partner_fit), indent=2), encoding="utf-8")
    (args.out / "bets.md").write_text(bets_markdown(core_fit, slices, partner_fit=partner_fit, **notes), encoding="utf-8")


def _jsonable(value):
    """NaN and infinity become null: strict JSON has no such numbers."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    main()
