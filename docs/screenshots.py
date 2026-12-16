"""Optional local smoke check against the running dashboard and API."""

from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as tool:
    browser = tool.chromium.launch(channel="msedge", headless=True)
    for name, width in [("dashboard", 1360), ("mobile", 390)]:
        page = browser.new_page(viewport={"width": width, "height": 970})
        page.goto("http://127.0.0.1:5173/?mode=replay")
        page.locator(".aqi-status").filter(has_text="Historical replay").wait_for(timeout=15000)
        page.locator("canvas").wait_for()
        page.get_by_text("Three-hourly forecast", exact=False).wait_for(timeout=35000)
        page.wait_for_timeout(1400)
        assert page.evaluate(
            "document.documentElement.scrollWidth <= window.innerWidth"
        )
        page.screenshot(path=Path(__file__).with_name(name + ".png"), full_page=True)
        page.get_by_role("checkbox").check()
        page.get_by_text("IFS weather", exact=False).wait_for()
        page.locator("summary").click()
        assert page.locator(".weather-hours time").count() > 0
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        print(name, "passed")
    browser.close()
