"""docs/final-report.md -> docs/final-report.pdf via pandoc + headless Chromium.

Usage: uv run python scripts/build_report.py   (or: make report)
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path("docs")
MD = DOCS / "final-report.md"
HTML = DOCS / "final-report.html"
PDF = DOCS / "final-report.pdf"


def main() -> None:
    subprocess.run(
        [
            "pandoc",
            str(MD),
            "--standalone",
            "--embed-resources",
            "--resource-path",
            str(DOCS),
            "--css",
            str(DOCS / "report.css"),
            "--syntax-highlighting=none",
            "-o",
            str(HTML),
        ],
        check=True,
    )
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(HTML.resolve().as_uri())
        page.wait_for_load_state("networkidle")
        page.pdf(
            path=str(PDF),
            format="Letter",
            print_background=True,
            margin={"top": "0.8in", "bottom": "0.8in", "left": "0.9in", "right": "0.9in"},
        )
        browser.close()
    HTML.unlink()
    print(f"wrote {PDF} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
