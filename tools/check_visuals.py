"""Compare a frozen issue rendered with current templates to approved site screenshots."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import Page, sync_playwright

from lastweekintech import ai_daily, pipeline

PAGES = ("index.html", "archive/index.html", "ai/index.html", "ai/archive/index.html")
LAYOUT = """() => {
  const visible = selector => Array.from(document.querySelectorAll(selector))
    .filter(el => el.getClientRects().length)
  const rect = el => el.getBoundingClientRect()
  const label = document.querySelector('.masthead-note')
  const days = visible('.archive time').map(el =>
    rect(el.querySelector('.date-day')).right - rect(el).left)
  const errors = []
  if (document.documentElement.scrollWidth > innerWidth) errors.push('horizontal overflow')
  if (label && rect(label).height > parseFloat(getComputedStyle(label).lineHeight) + 1)
    errors.push('wrapped masthead note')
  if (days.length && Math.max(...days) - Math.min(...days) >= 1)
    errors.push('misaligned archive dates')
  for (const group of visible('.briefing-notes')) {
    const [a,b] = Array.from(group.children, rect)
    if (a && b && b.top < a.bottom && (innerWidth <= 480 || b.left < a.right))
      errors.push('misplaced analysis notes')
  }
  for (const link of document.querySelectorAll('.story-footer a')) {
    if (!link.getClientRects().length || rect(link).left < 0 || rect(link).right > innerWidth)
      errors.push('hidden or clipped source link')
  }
  for (const points of visible('.story-why')) {
    const link = points.closest('.story-footer').querySelector('a')
    if (link && Math.abs(rect(points).top - rect(link).top) < rect(link).height &&
        Math.abs(rect(points).top - rect(link).top) >= 1)
      errors.push('misaligned points')
  }
  return errors
}"""


def load(page: Page, path: Path) -> None:
    page.goto(path.resolve().as_uri())
    page.evaluate("Promise.all(Array.from(document.fonts, font => font.load()))")
    if not page.evaluate("document.fonts.size >= 3"):
        raise RuntimeError(f"Missing stylesheet or fonts in {path}")


def search_errors(page: Page) -> list[str]:
    """Exercise actual story-level results and the return to month browsing."""
    if not page.locator("#query").is_visible():
        return ["search controls unavailable"]
    rows = page.locator("#story-index").evaluate("el => JSON.parse(el.textContent)")
    day, position, _, category, _ = rows[1]
    query = page.locator("#query")
    query.fill(day)
    page.locator("#topic").select_option(category)
    expected = [
        f"{date}.html#story-{n}"
        for date, n, _, topic, _ in rows
        if date == day and topic == category
    ]
    actual = page.locator("#matches a").evaluate_all("links=>links.map(a=>a.getAttribute('href'))")
    errors = page.evaluate(LAYOUT)
    if actual != expected or f"{day}.html#story-{position}" not in actual:
        errors.append("incorrect dated story results")
    query.fill("no-such-archive-story-00000")
    if (
        page.locator("#matches a").count()
        or "No matches" not in page.locator("[role=status]").inner_text()
    ):
        errors.append("missing empty state")
    page.locator("#archive-search button").click()
    if (
        query.input_value()
        or page.locator("#topic").input_value()
        or not page.locator("#calendar").is_visible()
    ):
        errors.append("clear filters failed")
    return errors


def compare(reference: Path, output: Path, candidate: Path) -> int:
    data = reference / "data"
    pipeline.generate_site(pipeline.list_editions(data), candidate)
    ai_daily.generate_ai_site(ai_daily.list_ai_editions(data), candidate)
    failures = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(offline=True)
        for path in PAGES:
            for width, height in ((390, 844), (1280, 900)):
                page.set_viewport_size({"width": width, "height": height})
                for mode in ("light", "dark"):
                    page.emulate_media(color_scheme=mode)
                    name = f"{path.replace('/', '-')}-{width}-{mode}"
                    load(page, reference / "public" / path)
                    before = page.screenshot(full_page=True, animations="disabled")
                    load(page, candidate / path)
                    after = page.screenshot(full_page=True, animations="disabled")
                    load(page, Path("public") / path)
                    errors = page.evaluate(LAYOUT)
                    if path.endswith("archive/index.html"):
                        errors.extend(search_errors(page))
                    if before != after or errors:
                        failures += 1
                        output.mkdir(parents=True, exist_ok=True)
                        if before != after:
                            (output / f"{name}-approved.png").write_bytes(before)
                            (output / f"{name}-candidate.png").write_bytes(after)
                            errors.append("screenshots differ")
                        page.screenshot(path=output / f"{name}-latest.png", full_page=True)
                    print(name, ", ".join(errors) or "passed", flush=True)
        browser.close()
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, default=Path("visual-artifacts"))
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        raise SystemExit(compare(args.reference, args.output, Path(folder)))
