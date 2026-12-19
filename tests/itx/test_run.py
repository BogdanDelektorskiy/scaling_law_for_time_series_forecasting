import csv
from pathlib import Path

import yaml

from itx.run import GRID_FIELDS, expand_grid, export_grid, load_runs, main

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "itx"
TINY = "d_model=8,d_ff=8,n_heads=2,max_epochs=1,eval_batch=4096"


def tiny_config(tmp_path):
    cfg = yaml.safe_load((CONFIGS / "pilot.yaml").read_text(encoding="utf-8"))
    cfg["experiment"] = "test"
    cfg["grid"] = [{"percents": [10], "segments": ["prefix", "early"]}]
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def run(cfg, data_dir, out):
    return main(["--config", str(cfg), "--data-dir", str(data_dir), "--out", str(out), "--no-mlflow",
                 "--override", TINY, "--device", "cpu"])


def test_resume_skips_done(ettm1_csv, authors_dir, tmp_path):
    cfg, out = tiny_config(tmp_path), tmp_path / "out"
    assert run(cfg, ettm1_csv.parent, out) == 2
    assert run(cfg, ettm1_csv.parent, out) == 0
    rows = load_runs(out / "runs.csv")
    assert len(rows) == 2 and {r["segment"] for r in rows} == {"prefix", "early"}
    assert {r["train_windows"] for r in rows} == {"3231", "3403"}
    assert len(list((out / "runs").glob("*.json"))) == 2


def test_partial_csv_row_ignored(ettm1_csv, authors_dir, tmp_path):
    cfg, out = tiny_config(tmp_path), tmp_path / "out"
    run(cfg, ettm1_csv.parent, out)
    text = (out / "runs.csv").read_text(encoding="utf-8")
    (out / "runs.csv").write_text(text[: len(text) - 40], encoding="utf-8")  # session killed mid-write
    assert len(load_runs(out / "runs.csv")) == 1
    assert run(cfg, ettm1_csv.parent, out) == 1
    rows = load_runs(out / "runs.csv")
    assert len(rows) == 2 and all(r["git_dirty"] in ("True", "False", "unknown") for r in rows)


def test_grid_expansion():
    sizes = {name: len(expand_grid(yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))))
             for name in ("ettm1_itransformer.yaml", "ettm1_slices.yaml", "pilot.yaml")}
    assert sizes == {"ettm1_itransformer.yaml": 24, "ettm1_slices.yaml": 18, "pilot.yaml": 2}


def test_export_grid_columns(tmp_path):
    runs = tmp_path / "runs.csv"
    fields = ["key", "experiment", "percent", "segment", "seed", "train_windows", "seq_len", "pred_len",
              "batch_size", "d_model", "e_layers", "n_heads", "d_ff", "lr", "gamma", "best_epoch", "epochs_ran",
              "val_mse", "test_mse", "test_mae", "seconds", "git_dirty"]
    with runs.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for percent in (10, 100):
            for seed in (42, 43, 44):
                writer.writerow({k: 1 for k in fields} | {"key": f"e|{percent}|prefix|{seed}", "percent": percent,
                                                          "seed": seed, "segment": "prefix"})
        writer.writerow({k: 1 for k in fields} | {"key": "e|10|late|42", "percent": 10, "seed": 42, "segment": "late"})
    out = tmp_path / "ETTm1_iTransformer_grid.csv"
    export_grid(runs, out)
    with out.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == GRID_FIELDS
    assert len(rows) == 6 and {r["model"] for r in rows} == {"iTransformer"}


def test_load_runs_drops_nonfinite_and_duplicates(tmp_path):
    import csv
    from itx.run import RUN_FIELDS, load_runs
    path = tmp_path / "runs.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for key, mse in (("a", "0.5"), ("b", "nan"), ("c", "inf"), ("a", "0.9"), ("d", "oops")):
            writer.writerow({"key": key, "test_mse": mse, "git_dirty": "False"})
    rows = load_runs(path)
    assert [(r["key"], r["test_mse"]) for r in rows] == [("a", "0.5")]
