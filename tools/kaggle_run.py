"""Run part-2 experiments on a Kaggle T4 and bring the results back.

    python tools/kaggle_run.py --job pilot --cmd "python -m itx.run --config configs/itx/pilot.yaml --out results/itx/pilot"

The code (src/itx, configs/itx, scripts, requirements) is zipped into one Kaggle script, pushed as
a private kernel <user>/itx-<job> with a T4 GPU, polled until it finishes, and its output is
downloaded to results/itx/kaggle_raw/<job>/. New rows of every results/itx/<exp>/runs.csv are
merged into the local file by run key; per-run JSON files are copied; each job's MLflow database
is kept as results/itx/<exp>/mlflow/<job>.db.

Kaggle: the account must have a verified phone number, otherwise Kaggle silently runs the
script on CPU without internet. Token file: D:\\.kaggle\\access_token_2 (account artemkahsin).
"""

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from itx.run import git_state, load_runs, write_rows  # noqa: E402

BUNDLE_PATHS = ["src/itx", "configs/itx", "scripts/itx_fetch_data.py", "requirements.txt", "pyproject.toml"]
TEMPLATE = Path(__file__).with_name("kaggle_entry.py.tmpl")


def build_bundle(repo: Path) -> tuple[bytes, str]:
    """Zip the code needed on Kaggle; deterministic, so the same code gives the same hash."""
    files = []
    for item in BUNDLE_PATHS:
        path = repo / item
        files += sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            info = zipfile.ZipInfo(path.relative_to(repo).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            archive.writestr(info, path.read_bytes().replace(b"\r\n", b"\n"))
    data = buffer.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def render_entry(bundle: bytes, bundle_hash: str, git_sha: str, git_dirty: str, commands: list[str]) -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    for token, value in {"__BUNDLE_HASH__": bundle_hash, "__GIT_SHA__": git_sha, "__GIT_DIRTY__": git_dirty,
                         "__BUNDLE__": base64.b64encode(bundle).decode("ascii"),
                         "__COMMANDS__": json.dumps(commands, ensure_ascii=False)}.items():
        text = text.replace(token, value)
    return text


def merge_runs(dst_csv: Path, src_csv: Path) -> list[str]:
    """Add rows of src whose key dst does not have yet; returns the added keys.
    A key already in dst keeps its row; a differing duplicate is reported, not merged."""
    dst_rows, src_rows = load_runs(dst_csv), load_runs(src_csv)  # load_runs also drops repeated keys
    known = {r["key"]: r for r in dst_rows}
    new = [r for r in src_rows if r["key"] not in known]
    for r in src_rows:
        if r["key"] in known and r["test_mse"] != known[r["key"]]["test_mse"]:
            print(f"warning: {r['key']} already collected with test_mse {known[r['key']]['test_mse']}, "
                  f"downloaded row has {r['test_mse']}; kept the existing row")
    Path(dst_csv).parent.mkdir(parents=True, exist_ok=True)
    write_rows(Path(dst_csv), sorted(dst_rows + new, key=lambda r: r["key"]))
    return [r["key"] for r in new]


def kaggle(*args: str, token_file: Path) -> str:
    cli = os.environ.get("ITX_KAGGLE_CLI") or shutil.which("kaggle") or r"D:\uv-tools\bin\kaggle.exe"
    env = dict(os.environ, KAGGLE_CONFIG_DIR=str(token_file.parent),
               KAGGLE_API_TOKEN=token_file.read_text(encoding="utf-8").strip())
    done = subprocess.run([cli, *args], capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    if done.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{done.stdout}\n{done.stderr}")
    return done.stdout


def collect(job: str, output: Path) -> None:
    """Merge downloaded results into results/itx/ and report what was added."""
    for runs_csv in sorted((output / "results" / "itx").glob("*/runs.csv")):
        exp = runs_csv.parent.name
        local = REPO / "results" / "itx" / exp
        (local / "runs").mkdir(parents=True, exist_ok=True)
        have = {r["key"] for r in load_runs(local / "runs.csv")}
        # details first (as in itx.run): the CSV row is what marks a run as collected
        for row in load_runs(runs_csv):
            item = runs_csv.parent / "runs" / f"{row['key'].replace('|', '_')}.json"
            target = local / "runs" / item.name
            if item.exists() and (row["key"] not in have or not target.exists()):  # new, or repair a lost one
                if float(json.loads(item.read_text())["row"]["test_mse"]) == float(row["test_mse"]):
                    shutil.copy2(item, target)
        added = merge_runs(local / "runs.csv", runs_csv)
        if (runs_csv.parent / "mlflow.db").exists():
            (local / "mlflow").mkdir(exist_ok=True)
            shutil.copy2(runs_csv.parent / "mlflow.db", local / "mlflow" / f"{job}.db")
        print(f"{exp}: +{len(added)} rows, {len(load_runs(local / 'runs.csv'))} in total")
    if (output / "env.txt").exists():
        shutil.copy2(output / "env.txt", REPO / "results" / "itx" / f"env_{job}.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True, help="lowercase name, used in the kernel slug itx-<job>")
    parser.add_argument("--cmd", action="append", default=[], help="command run from the code root; repeatable")
    parser.add_argument("--user", default="artemkahsin")
    parser.add_argument("--token-file", type=Path, default=Path(r"D:\.kaggle\access_token_2"))
    parser.add_argument("--dry-run", action="store_true", help="write the kernel folder, do not push")
    parser.add_argument("--collect-only", action="store_true", help="download and merge an already finished job")
    args = parser.parse_args()
    if not args.collect_only and not args.cmd:
        parser.error("--cmd is required unless --collect-only")

    slug = f"{args.user}/itx-{args.job}"
    raw = REPO / "results" / "itx" / "kaggle_raw" / args.job
    push_dir, output = raw / "push", raw / "output"
    if not args.collect_only:
        sha, dirty = git_state()
        if dirty != "False":
            print(f"warning: src/ or configs/ has uncommitted changes (git_dirty={dirty})")
        bundle, digest = build_bundle(REPO)
        shutil.rmtree(push_dir, ignore_errors=True)
        push_dir.mkdir(parents=True)
        (push_dir / "entry.py").write_text(render_entry(bundle, digest, sha, dirty, args.cmd), encoding="utf-8")
        (push_dir / "kernel-metadata.json").write_text(json.dumps({
            "id": slug, "title": f"itx-{args.job}", "code_file": "entry.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
            "enable_internet": "true", "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
            "model_sources": []}, indent=2))
        print(f"bundle {digest[:12]} ({len(bundle)} bytes), git {sha[:12]} dirty={dirty} -> {push_dir}")
        if args.dry_run:
            return
        print(kaggle("kernels", "push", "-p", str(push_dir), "--accelerator", "NvidiaTeslaT4",
                     token_file=args.token_file).strip())
        started = time.time()
        while True:
            time.sleep(60)
            status = kaggle("kernels", "status", slug, token_file=args.token_file).strip()
            print(f"{time.strftime('%H:%M:%S')} {status} ({(time.time() - started) / 60:.0f} min)", flush=True)
            if any(s in status for s in ("COMPLETE", "ERROR", "CANCEL")):
                break
        if "COMPLETE" not in status:
            print(f"warning: the job ended with {status}; collecting whatever it saved")
    else:
        status = kaggle("kernels", "status", slug, token_file=args.token_file).strip()
        print(status)
        if "COMPLETE" not in status:
            print(f"warning: the job is in state {status}; collecting whatever it saved")
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    kaggle("kernels", "output", slug, "-p", str(output), token_file=args.token_file)
    collect(args.job, output)


if __name__ == "__main__":
    main()
