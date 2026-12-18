"""Check the actual Pages response, including font decoding, after deployment."""

import argparse
import time
from pathlib import Path

from playwright.sync_api import Browser, Error, sync_playwright

PUBLIC = Path(__file__).resolve().parents[1] / "public"


def check_section(browser: Browser, base: str, section: str) -> None:
    url = base.rstrip("/") + "/" + section
    page = browser.new_page()
    page.set_default_timeout(15000)
    try:
        response = page.goto(url)
        root = PUBLIC / section
        if not response or not response.ok or response.body() != (root / "index.html").read_bytes():
            raise RuntimeError(f"{url} does not yet serve the deployed edition")
        for name in (
            "style.css",
            "archive.js",
            "og.png",
            "fraunces.woff2",
            "fraunces-italic.woff2",
            "newsreader.woff2",
        ):
            asset = page.request.get(url + name, timeout=10000)
            if not asset.ok or not asset.body() or asset.body() != (root / name).read_bytes():
                raise RuntimeError(f"Missing, stale or truncated asset at {url}{name}")
        for selector, family in ((".site-title", "Fraunces"), (".story-summary", "Newsreader")):
            actual = page.locator(selector).first.evaluate("el => getComputedStyle(el).fontFamily")
            if not actual.strip('"').startswith(family):
                raise RuntimeError(f"{url} {selector} uses {actual}")
        page.evaluate("Promise.all(Array.from(document.fonts, font => font.load()))")
        if not page.evaluate("document.fonts.size >= 3"):
            raise RuntimeError(f"{url} did not declare the three site fonts")
        response = page.goto(url + "archive/index.html")
        if (
            not response
            or not response.ok
            or response.body() != (root / "archive/index.html").read_bytes()
        ):
            raise RuntimeError(f"Stale archive at {url}")
        page.locator("#query").wait_for(state="visible")
        date = page.locator("#calendar time").first.get_attribute("datetime")
        if not date:
            raise RuntimeError(f"No archived edition at {url}")
        page.locator("#query").fill(date)
        if page.locator("#matches a").first.get_attribute("href") != f"{date}.html#story-1":
            raise RuntimeError(f"Search failed at {url}")
        print(f"Verified {url} including archive search, stylesheet, share card and fonts")
    finally:
        page.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--chrome")
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chrome)
        for delay in (0, 5, 15, 30, 60):
            time.sleep(delay)
            try:
                for section in ("", "ai/"):
                    check_section(browser, args.base, section)
                break
            except (Error, RuntimeError) as exc:
                print(exc, flush=True)
                if delay == 60:
                    raise
        browser.close()


if __name__ == "__main__":
    main()
