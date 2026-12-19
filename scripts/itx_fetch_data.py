"""Download ETTm1.csv and check its hash.

The file is a mirror of github.com/zhouhaoyi/ETDataset (byte-identical, checked 2026-12-22).
Usage: python scripts/itx_fetch_data.py --out data/
"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/ETT-small/ETTm1.csv"
SHA256 = "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ETTm1.csv"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            path.write_bytes(response.read())
    digest = sha256(path)
    if digest != SHA256:
        raise SystemExit(f"{path}: sha256 {digest} != expected {SHA256}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data"))
    path = fetch(parser.parse_args().out)
    print(f"{path}: {path.stat().st_size} bytes, sha256 ok")
