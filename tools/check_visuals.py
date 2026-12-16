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
