"""Run a grid of experiments from a YAML config, resuming after interruptions.

    python -m itx.run --config configs/itx/ettm1_itransformer.yaml --data-dir data --out results/itx/ettm1_itransformer

Every finished run appends one row to <out>/runs.csv and writes <out>/runs/<key>.json
(with the validation curve) and logs it to <out>/mlflow.db. Runs whose key is already in runs.csv are skipped; a row
cut off by a killed session is dropped and recomputed.
"""

import argparse
import csv
import json
import math
import os
import subprocess
from itertools import groupby
from pathlib import Path

import torch
import yaml

from itx.data import prepare
from itx.train import train_one

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_FIELDS = [
    "key", "experiment", "model", "dataset", "percent", "segment", "seed", "train_windows", "window_start",
    "window_stop", "seq_len", "pred_len", "batch_size", "d_model", "e_layers", "n_heads", "d_ff", "dropout", "lr",
    "weight_decay", "gamma", "patience", "max_epochs", "best_epoch", "epochs_ran", "val_mse", "test_mse", "test_mae",
    "val_windows", "test_windows", "n_params", "seconds", "device", "torch_version", "git_sha", "git_dirty",
]
# Columns of the group's first run, read by the teammate's Figure 1 cell.
GRID_FIELDS = [
    "model", "dataset", "percent", "seed", "train_windows", "seq_len", "pred_len", "batch_size", "d_model",
    "e_layers", "n_heads", "d_ff", "lr", "gamma", "best_epoch", "epochs_ran", "val_mse", "test_mse", "test_mae",
    "seconds", "freq", "loader_note",
]
LOADER_NOTE = "multivariate 7-channel windows (itx); the authors' MixedDatasets loader yields one channel per sample"


def load_config(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def expand_grid(cfg: dict) -> list[dict]:
    jobs = [{"percent": p, "segment": s, "seed": seed}
            for block in cfg["grid"] for p in block["percents"] for s in block["segments"] for seed in cfg["seeds"]]
    return sorted(jobs, key=lambda j: (j["segment"], j["percent"], j["seed"]))


def run_key(experiment: str, job: dict) -> str:
    return f"{experiment}|{job['percent']}|{job['segment']}|{job['seed']}"


def load_runs(path: Path) -> list[dict]:
    """Complete rows of runs.csv. Dropped: a last line without a newline (interrupted write), rows without
    a key or provenance, rows whose test MSE is not a finite number (rerun them), repeated keys (first kept)."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]
    rows = list(csv.DictReader(lines))
    out, seen = [], set()
    for r in rows:
        if any(r.get(k) in (None, "") for k in ("key", "test_mse", "git_dirty")) or r["key"] in seen:
            continue
        try:
            if not math.isfinite(float(r["test_mse"])):
                continue
        except ValueError:
            continue
        seen.add(r["key"])
        out.append(r)
    return out


def write_rows(path: Path, rows: list[dict]) -> None:
    """Rewrite runs.csv atomically: a crash leaves either the old or the new file, never a truncated one."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _append_row(path: Path, row: dict) -> None:
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=RUN_FIELDS).writerow(row)
        f.flush()
        os.fsync(f.fileno())


def _parse_value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def _pairs(text: str | None) -> dict:
    return {k.strip(): _parse_value(v.strip()) for k, v in (p.split("=", 1) for p in text.split(","))} if text else {}


def apply_override(cfg: dict, text: str | None) -> dict:
    for key, value in _pairs(text).items():
        section = "model" if key in cfg["model"] else "train" if key in cfg["train"] else None
        if section is None:
            raise SystemExit(f"--override: unknown key {key!r}")
        cfg[section][key] = value
    return cfg


def git_state() -> tuple[str, str]:
    """Commit of the code and whether src/ or configs/ had uncommitted changes."""
    if os.environ.get("ITX_GIT_SHA"):
        return os.environ["ITX_GIT_SHA"], os.environ.get("ITX_GIT_DIRTY", "unknown")
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "configs"],
                                        cwd=REPO_ROOT, text=True).strip()
        return sha, str(bool(dirty))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


def _log_mlflow(out: Path, cfg: dict, row: dict, curve: list[float]) -> None:
    import mlflow

    # MLflow 3.x refuses the plain-folder store; one SQLite file per experiment folder instead.
    mlflow.set_tracking_uri("sqlite:///" + (out / "mlflow.db").resolve().as_posix())
    mlflow.set_experiment(cfg["experiment"])
    with mlflow.start_run(run_name=row["key"]):
        mlflow.log_params({k: row[k] for k in ("percent", "segment", "seed", "train_windows", "lr", "batch_size",
                                                "d_model", "e_layers", "git_sha")})
        mlflow.log_metrics({k: float(row[k]) for k in ("val_mse", "test_mse", "test_mae", "seconds")})
        for step, value in enumerate(curve, start=1):
            mlflow.log_metric("val_mse_epoch", value, step=step)


def export_grid(runs_csv: Path, out_csv: Path, keys: set[str] | None = None) -> None:
    """Write the core-grid rows in the format of the group's first run (ETTm1_iTransformer_grid.csv).
    keys: if given, only these runs (the configured grid) are exported."""
    rows = [r for r in load_runs(runs_csv) if r["segment"] == "prefix" and (keys is None or r["key"] in keys)]
    with Path(out_csv).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=GRID_FIELDS)
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (int(r["percent"]), int(r["seed"]))):
            writer.writerow({k: r.get(k, "") for k in GRID_FIELDS} | {
                "model": "iTransformer", "dataset": "ETTm1", "freq": "h", "loader_note": LOADER_NOTE})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", help='filter, e.g. "percent=10,segment=early"')
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--override", help='e.g. "d_model=16,max_epochs=2" (smoke tests only)')
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)

    cfg = apply_override(load_config(args.config), args.override)
    out = args.out
    (out / "runs").mkdir(parents=True, exist_ok=True)
    runs_csv = out / "runs.csv"
    done = load_runs(runs_csv)
    write_rows(runs_csv, done)  # also repairs a file whose last row was cut off
    done_keys = {r["key"] for r in done}

    only = _pairs(args.only)
    jobs = [j for j in expand_grid(cfg) if all(str(j[k]) == str(v) for k, v in only.items())]
    jobs = [j for j in jobs if run_key(cfg["experiment"], j) not in done_keys]
    if args.max_runs is not None:
        jobs = jobs[: args.max_runs]
    sha, dirty = git_state()
    print(f"{cfg['experiment']}: {len(jobs)} runs to do, {len(done_keys)} already done, device {args.device}",
          flush=True)

    trained = 0
    for (segment, percent), group in groupby(jobs, key=lambda j: (j["segment"], j["percent"])):
        data = prepare(args.data_dir / cfg["csv"], cfg["seq_len"], cfg["pred_len"], percent, segment)
        for job in group:
            model_cfg = {**cfg["model"], "seq_len": cfg["seq_len"], "pred_len": cfg["pred_len"]}
            result = train_one(model_cfg, cfg["train"], data, job["seed"], args.device)
            m, t = cfg["model"], cfg["train"]
            row = {
                "key": run_key(cfg["experiment"], job), "experiment": cfg["experiment"], "model": m["name"],
                "dataset": "ETTm1", **job, "train_windows": data.D, "window_start": data.train_window_range[0],
                "window_stop": data.train_window_range[1], "seq_len": cfg["seq_len"], "pred_len": cfg["pred_len"],
                "batch_size": t["batch"], "d_model": m["d_model"], "e_layers": m["e_layers"], "n_heads": m["n_heads"],
                "d_ff": m["d_ff"], "dropout": m["dropout"], "lr": t["lr"], "weight_decay": t["weight_decay"],
                "gamma": t["gamma"], "patience": t["patience"], "max_epochs": t["max_epochs"],
                "best_epoch": result.best_epoch, "epochs_ran": result.epochs_ran, "val_mse": result.val_mse,
                "test_mse": result.test_mse, "test_mae": result.test_mae, "val_windows": result.val_windows,
                "test_windows": result.test_windows, "n_params": result.n_params, "seconds": result.seconds,
                "device": torch.cuda.get_device_name(0) if args.device.startswith("cuda") else args.device,
                "torch_version": torch.__version__, "git_sha": sha, "git_dirty": dirty,
            }
            details = {"row": row, "val_curve": result.val_curve, "model": cfg["model"], "train": cfg["train"],
                       "scaler_mean": data.scaler_mean, "scaler_std": data.scaler_std}
            # details first: the CSV row is what marks the run as done
            (out / "runs" / f"{row['key'].replace('|', '_')}.json").write_text(json.dumps(details, indent=2))
            _append_row(runs_csv, row)
            if not args.no_mlflow:
                _log_mlflow(out, cfg, row, result.val_curve)
            trained += 1
            print(f"[{trained}/{len(jobs)}] {row['key']}: D={data.D} test_mse={result.test_mse:.6f} "
                  f"best_epoch={result.best_epoch}/{result.epochs_ran} {result.seconds}s", flush=True)
    return trained


if __name__ == "__main__":
    main()
