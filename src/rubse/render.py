"""Write the HTML of one round and render it with headless Chromium.

Reads ROUND/output.jsonl and writes ROUND/html/<id>.html and ROUND/images/<id>.png.
Rendering follows the UI2Code_N evaluation script used in the experiments: open the
file, measure the document, set the viewport to at least 1920×1080, and take a
full-page screenshot. Existing screenshots are kept, so a rerun only fills gaps.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from playwright.sync_api import sync_playwright

from .data import read_jsonl
from .parse import extract_html

MEASURE = """() => ({
    width: Math.max(
        document.documentElement.clientWidth || 1920,
        document.body ? document.body.scrollWidth : 1920,
        document.documentElement.scrollWidth || 1920,
        document.documentElement.offsetWidth || 1920
    ),
    height: Math.max(
        document.documentElement.clientHeight || 1080,
        document.body ? document.body.scrollHeight : 1080,
        document.documentElement.scrollHeight || 1080,
        document.documentElement.offsetHeight || 1080
    )
})"""


def render(html_file: Path, png: Path) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--no-sandbox", "--disable-setuid-sandbox"])
        try:
            page = browser.new_page()
            page.goto(f"file://{os.path.abspath(html_file)}")
            page.wait_for_selector("body")
            size = page.evaluate(MEASURE)
            page.set_viewport_size({"width": max(size["width"], 1920), "height": max(size["height"], 1080)})
            partial = png.with_name(f".{png.name}")
            page.screenshot(path=str(partial), full_page=True)
            partial.replace(png)
        finally:
            browser.close()


def _render_with_retries(task: tuple[Path, Path], attempts: int = 3) -> str | None:
    html_file, png = task
    for _ in range(attempts):
        try:
            render(html_file, png)
            return None
        except Exception as error:
            message = f"{html_file.name}: {error}"
    return message


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="ROUND/output.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"No model outputs in {args.input}.")
    round_dir = args.input.parent
    (round_dir / "html").mkdir(parents=True, exist_ok=True)
    (round_dir / "images").mkdir(parents=True, exist_ok=True)
    tasks = []
    for record in read_jsonl(args.input):
        html = extract_html(record["response"])
        if html is None:
            print(f"Skipping {record['id']}: no HTML in the response", flush=True)
            continue
        html_file = round_dir / "html" / f"{record['id']}.html"
        png = round_dir / "images" / f"{record['id']}.png"
        if not html_file.is_file() or html_file.read_text(encoding="utf-8") != html:
            html_file.write_text(html, encoding="utf-8")
            png.unlink(missing_ok=True)
        if not png.is_file():
            tasks.append((html_file, png))

    print(f"Rendering {len(tasks)} pages in {round_dir}", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        errors = [error for error in pool.map(_render_with_retries, tasks) if error]
    for error in errors:
        print(f"Render failed: {error}", flush=True)
    if tasks and len(errors) == len(tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
