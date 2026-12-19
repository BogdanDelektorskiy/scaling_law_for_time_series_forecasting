import csv
import io
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

from kaggle_run import build_bundle, merge_runs, render_entry  # noqa: E402

from itx.run import RUN_FIELDS, load_runs  # noqa: E402


def test_bundle_contents():
    data, digest = build_bundle(REPO)
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "src/itx/run.py" in names and "configs/itx/ettm1_itransformer.yaml" in names
    assert "scripts/itx_fetch_data.py" in names and "requirements.txt" in names
    assert not any(n.startswith(("data/", "results/", ".venv/", "third_party/")) or "__pycache__" in n for n in names)
    assert len(digest) == 64 and build_bundle(REPO)[1] == digest  # deterministic


def test_entry_compiles():
    data, digest = build_bundle(REPO)
    text = render_entry(data, digest, "a" * 40, "False", ["python -m itx.run --config configs/itx/pilot.yaml"])
    compile(text, "entry", "exec")
    assert digest in text and "a" * 40 in text and "configs/itx/pilot.yaml" in text


def _write(path, keys):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for key, mse in keys:
            writer.writerow({k: 1 for k in RUN_FIELDS} | {"key": key, "test_mse": mse, "git_dirty": "False"})


def test_merge_dedup(tmp_path):
    dst, src = tmp_path / "dst.csv", tmp_path / "src.csv"
    _write(dst, [("e|10|prefix|42", 0.5)])
    _write(src, [("e|10|prefix|42", 0.9), ("e|10|prefix|43", 0.6)])
    assert merge_runs(dst, src) == ["e|10|prefix|43"]
    rows = {r["key"]: r["test_mse"] for r in load_runs(dst)}
    assert rows == {"e|10|prefix|42": "0.5", "e|10|prefix|43": "0.6"}  # existing rows are kept
    assert len(merge_runs(tmp_path / "new.csv", src)) == 2
