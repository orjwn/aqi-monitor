from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as tool:
    browser = tool.chromium.launch(channel="msedge", headless=True)
    page = browser.new_page(viewport={"width":1360,"height":970})
    page.goto("http://127.0.0.1:5173/?mode=live")
    page.get_by_text("Live forecast",exact=False).wait_for(timeout=65000)
    page.get_by_text("Current estimates",exact=False).wait_for()
    page.get_by_text("Three-hourly forecast",exact=False).wait_for()
    page.locator("canvas").wait_for()
    for name,width in [("live-dashboard",1360),("live-mobile",390)]:
        page.set_viewport_size({"width":width,"height":970})
        page.wait_for_timeout(1400)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=Path(__file__).with_name(name+".png"),full_page=True)
        print(name,"passed")
    browser.close()
