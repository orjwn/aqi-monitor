"""Optional local smoke check against the running dashboard and API."""

from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as tool:
    browser = tool.chromium.launch(channel="msedge", headless=True)
    for name, width in [("dashboard", 1360), ("mobile", 390)]:
        page = browser.new_page(viewport={"width": width, "height": 970})
        page.goto("http://127.0.0.1:5173")
        page.get_by_text("Historical replay", exact=False).wait_for(timeout=15000)
        page.locator("canvas").wait_for()
        page.wait_for_timeout(1400)
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        page.screenshot(path=Path(__file__).with_name(name + ".png"), full_page=True)
        print(name, "passed")
    browser.close()
