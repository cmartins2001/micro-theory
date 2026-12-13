"""Export final_project_ai.py to a PDF report.

Honors the slides layout (layouts/final_project_ai.slides.json): any cell set to
"Skip" in the slides editor is left out of the PDF. Code is shown or hidden per
each cell's own "hide code" setting, unless --no-code is passed.

Usage:
    python export_report.py                 # -> final_project_ai.pdf
    python export_report.py --no-code       # outputs + markdown only
    python export_report.py -o report.pdf
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from traitlets.config import Config

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "final_project_ai.py"
LAYOUT = HERE / "layouts" / "final_project_ai.slides.json"

PRINT_CSS = """
<style>
  @page { size: Letter; margin: 0.6in 0.5in; }
  body { font-size: 10.5pt; }
  .jp-Notebook { padding: 0 !important; }
  .jp-Cell { padding: 2px 0 !important; }
  /* compact tables that fit the page width and don't split rows across pages */
  table.dataframe {
    font-size: 7.5pt; border-collapse: collapse; margin: 4px 0 10px;
    width: auto; max-width: 100%;
  }
  table.dataframe th, table.dataframe td { padding: 2px 5px !important; white-space: nowrap; }
  table.dataframe tr { break-inside: avoid; }
  table.dataframe thead { display: table-header-group; }  /* repeat header on new page */
  .jp-OutputArea-output { overflow: visible !important; }
  h1, h2, h3 { break-after: avoid; }
</style>
"""


def export_ipynb(tmp: Path) -> nbformat.NotebookNode:
    out = tmp / "notebook.ipynb"
    subprocess.run(
        [
            sys.executable, "-m", "marimo", "export", "ipynb", str(NOTEBOOK),
            "-o", str(out), "--include-outputs", "--sort", "top-down",
            "-f", "--no-sandbox",
        ],
        check=True,
    )
    return nbformat.read(out, as_version=4)


def drop_skipped(nb: nbformat.NotebookNode) -> int:
    """Remove cells marked "skip" in the slides layout (layout is in file order)."""
    layout = json.loads(LAYOUT.read_text())["data"]["cells"]
    if len(layout) != len(nb.cells):
        raise SystemExit(
            f"Slides layout has {len(layout)} entries but the notebook has "
            f"{len(nb.cells)} cells. Open the slides view and re-save the layout."
        )
    kept = [c for c, s in zip(nb.cells, layout) if s.get("type") != "skip"]
    skipped = len(nb.cells) - len(kept)
    nb.cells = kept
    return skipped


def to_html(nb: nbformat.NotebookNode, include_code: bool) -> str:
    config = Config()
    # marimo tags hide_code cells with "remove-input"
    config.TagRemovePreprocessor.enabled = True
    config.TagRemovePreprocessor.remove_input_tags = ("remove-input",)
    exporter = HTMLExporter(config=config)
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    exporter.exclude_input = not include_code
    html, _ = exporter.from_notebook_node(nb)
    return html.replace("</head>", PRINT_CSS + "</head>", 1)


async def html_to_pdf(html_path: Path, pdf_path: Path) -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        # viewport = printable width of a Letter page with 0.5in side margins
        page = await browser.new_page(viewport={"width": 720, "height": 1000})
        await page.goto(html_path.as_uri(), wait_until="networkidle")
        # wait for MathJax to finish typesetting the equations
        await page.evaluate(
            """() => new Promise(r => (window.MathJax && MathJax.Hub)
                   ? MathJax.Hub.Queue(r) : r())"""
        )
        # shrink any table wider than the printable width so no columns get cut off
        await page.emulate_media(media="print")
        await page.evaluate(
            """() => document.querySelectorAll('table.dataframe').forEach(t => {
                   const avail = t.parentElement.clientWidth;
                   if (t.scrollWidth > avail) t.style.zoom = (avail / t.scrollWidth).toFixed(3);
               })"""
        )
        await page.pdf(path=str(pdf_path), prefer_css_page_size=True, print_background=True)
        await browser.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, default=HERE / "final_project_ai.pdf")
    ap.add_argument("--no-code", action="store_true", help="hide all code cells")
    ap.add_argument("--keep-html", action="store_true", help="also write the intermediate HTML")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print("Running notebook and collecting outputs...")
        nb = export_ipynb(tmp)
        skipped = drop_skipped(nb)
        print(f"Kept {len(nb.cells)} cells, skipped {skipped} (slides layout).")

        html = to_html(nb, include_code=not args.no_code)
        html_path = tmp / "report.html"
        html_path.write_text(html, encoding="utf-8")
        if args.keep_html:
            args.output.with_suffix(".html").write_text(html, encoding="utf-8")

        print("Rendering PDF...")
        asyncio.run(html_to_pdf(html_path, args.output))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
