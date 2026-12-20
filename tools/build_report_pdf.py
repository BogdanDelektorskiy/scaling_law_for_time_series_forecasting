"""Render docs/report.md to docs/report.pdf with a headless Chrome/Edge (no LaTeX needed).

    python tools/build_report_pdf.py [--browser PATH]
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

REPO = Path(__file__).resolve().parents[1]
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "chromium", "google-chrome"]
CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", "DejaVu Sans", sans-serif; font-size: 10.5pt; line-height: 1.42; color: #111; }
h1 { font-size: 17pt; margin: 0 0 8pt; } h2 { font-size: 13.5pt; margin: 16pt 0 6pt; border-bottom: 1px solid #bbb; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 9.5pt; }
th, td { border: 1px solid #999; padding: 2.5pt 5pt; vertical-align: top; } th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2pt; }
pre code { display: block; padding: 5pt; white-space: pre-wrap; }
blockquote { margin: 6pt 0; padding: 4pt 8pt; border-left: 3px solid #999; color: #333; background: #fafafa; }
img { max-width: 78%; display: block; margin: 0 auto; }
table { page-break-inside: auto; } tr { page-break-inside: avoid; }
"""


LIST_ITEM = re.compile(r"^\s*(?:[-*]|\d+\.)\s")


def _blank_line_before_lists(text: str) -> str:
    """GitHub renders a list right after a paragraph line; Python-Markdown needs a blank line before it."""
    out = []
    for line in text.splitlines():
        if LIST_ITEM.match(line) and out and out[-1].strip() and not LIST_ITEM.match(out[-1]) \
                and not out[-1].startswith((" ", "|")):
            out.append("")
        out.append(line)
    return "\n".join(out)


def render_html(md_path: Path) -> str:
    body = markdown.markdown(_blank_line_before_lists(md_path.read_text(encoding="utf-8")),
                             extensions=["tables", "fenced_code", "sane_lists"])
    figure = REPO / "results" / "itx" / "analysis" / "core_itransformer.png"
    if figure.exists():  # the core plot goes right after the section 4.1 table caption
        tag = f'<p><img src="{figure.as_uri()}" alt="ETTm1, iTransformer"></p>'
        body = body.replace("<p>График iTransformer со всеми формами", tag + "<p>График iTransformer со всеми формами", 1)
    return f'<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser")
    parser.add_argument("--src", type=Path, default=REPO / "docs" / "report.md")
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "report.pdf")
    args = parser.parse_args()
    browser = args.browser or next((b for b in BROWSERS if Path(b).exists() or shutil.which(b)), None)
    if browser is None:
        raise SystemExit("no Chrome/Edge/Chromium found; pass --browser")
    html = args.src.with_suffix(".html")
    html.write_text(render_html(args.src), encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=REPO / ".pytest_tmp" if (REPO / ".pytest_tmp").exists() else None) as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", f"--print-to-pdf={args.out.resolve()}", html.resolve().as_uri()],
                       check=True, capture_output=True, timeout=120)
    html.unlink()
    print(f"{args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
