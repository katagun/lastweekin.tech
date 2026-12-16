"""Render the two social cards using the site's own type and colors."""

from pathlib import Path

from playwright.sync_api import sync_playwright

STATIC = Path(__file__).resolve().parents[1] / "src/lastweekintech/static"

CARD = """<!doctype html>
<meta charset="utf-8">
<link rel="stylesheet" href="style.css">
<style>
  body { width:1200px; height:630px; display:grid; place-content:center; text-align:center }
  body::after { display:none }
  main { width:1020px; max-width:none; padding:0 }
  .site-title { font-size:115px }
  .masthead-note { font-size:23px; margin-bottom:38px }
  h2 { margin:38px 0 0; padding:28px 0 0; border-top:6px double;
       font:700 76px/1.1 var(--display); color:var(--accent); border-color:var(--ink) }
  .standfirst { font-size:39px; max-width:none; margin:16px 0 0 }
</style>
<main>
  <p class="masthead-note">__frequency__ · No trackers, no ads</p>
  <h1 class="site-title"><span class="wordmark">LastWeekIn<span class="dot">.</span>Tech</span></h1>
  <h2>__section__</h2>
  <p class="standfirst">__tagline__</p>
</main>"""


def main() -> None:
    cards = [
        ("", "Weekly Digest", "Every Monday", "Seven tech stories that shaped the week"),
        ("ai", "AI Daily", "Published daily", "What changed in AI and what to watch next"),
    ]
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1200, "height": 630}, color_scheme="light")
        page.goto((STATIC / "404.html").as_uri())
        for directory, section, frequency, tagline in cards:
            page.set_content(
                CARD
                .replace("__frequency__", frequency)
                .replace("__section__", section)
                .replace("__tagline__", tagline)
            )
            page.evaluate("document.fonts.ready")
            if not page.evaluate("Array.from(document.fonts).every(f => f.status !== 'error')"):
                raise RuntimeError("Unable to load the site fonts")
            page.screenshot(path=STATIC / directory / "og.png")
        browser.close()


if __name__ == "__main__":
    main()
