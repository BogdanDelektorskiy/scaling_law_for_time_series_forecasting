"""Access to the authors' code (Shi et al. 2024) pinned at one commit.

We import from it the iTransformer model and the time-feature encoder, and use its
data loaders in tests to check that our splits are identical to theirs.
"""

import subprocess
import sys
from pathlib import Path

AUTHORS_URL = "https://github.com/JingzheShi/ScalingLawForTimeSeriesForecasting"
AUTHORS_SHA = "e0188b690d4416914df4f2db015c01222874cf56"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEST = REPO_ROOT / "third_party" / "authors"


def _git(*args: str, cwd: Path) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()


def ensure_authors_repo(dest: Path = DEFAULT_DEST) -> Path:
    """Clone the authors' repository at AUTHORS_SHA (once) and return its MixedDatasets folder.

    The only local change is np.Inf -> np.inf in utils/tools.py, needed on NumPy 2.
    """
    dest = Path(dest)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", AUTHORS_URL, str(dest)], check=True)
    if _git("rev-parse", "HEAD", cwd=dest) != AUTHORS_SHA:
        _git("checkout", "-q", "--detach", AUTHORS_SHA, cwd=dest)

    work = dest / "MixedDatasets"
    tools = work / "utils" / "tools.py"
    source = tools.read_text(encoding="utf-8")
    if "np.Inf" in source:
        tools.write_text(source.replace("np.Inf", "np.inf"), encoding="utf-8")
    return work


def add_to_syspath(dest: Path = DEFAULT_DEST) -> Path:
    """Make the authors' modules (model, layers, utils, data_provider) importable."""
    work = ensure_authors_repo(dest)
    if str(work) not in sys.path:
        sys.path.insert(0, str(work))
    return work
