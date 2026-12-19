from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def authors_dir():
    from itx.authors import add_to_syspath

    try:
        return add_to_syspath()
    except Exception as exc:  # no network or git: tests that need the authors' code are skipped
        pytest.skip(f"authors' repository unavailable: {exc}")


@pytest.fixture(scope="session")
def ettm1_csv():
    path = REPO_ROOT / "data" / "ETTm1.csv"
    if not path.exists():
        pytest.skip("data/ETTm1.csv missing: run scripts/itx_fetch_data.py")
    return path
