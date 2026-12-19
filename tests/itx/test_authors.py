import subprocess

from itx.authors import AUTHORS_SHA, ensure_authors_repo


def test_pinned_sha_and_patch(authors_dir):
    repo = authors_dir.parent
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    assert head == AUTHORS_SHA
    assert "np.Inf" not in (authors_dir / "utils" / "tools.py").read_text(encoding="utf-8")

    tools_before = (authors_dir / "utils" / "tools.py").stat().st_mtime_ns
    assert ensure_authors_repo() == authors_dir
    assert (authors_dir / "utils" / "tools.py").stat().st_mtime_ns == tools_before
