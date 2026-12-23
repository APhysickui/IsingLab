"""An integration test against the isolated local Streamlit server."""

from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    cached = sorted(
        (Path.home() / "Library/Caches/ms-playwright").glob(
            "chromium_headless_shell-*/*/chrome-headless-shell"
        )
    )
    browser = pw.chromium.launch(headless=True, executable_path=str(cached[-1]) if cached else None)
    page = browser.new_page()
    page.goto("http://127.0.0.1:8673", wait_until="networkidle")
    page.set_default_timeout(12000)
    frame = page.frame_locator("iframe").first
    try:
        frame.locator("#left").wait_for()
        frame.locator("#critical").click()
        print(frame.locator("#tempText").inner_text())
        frame.locator('nav a[href="#bridge"]').click()
        frame.locator("#negative").click()
        assert float(frame.locator("#legTotal").inner_text()) < 0
        frame.locator('nav a[href="#network"]').click()
        frame.locator("#reveal").click()
        print(frame.locator("#quality").inner_text())
        frame.locator('nav a[href="#archive"]').click()
        assert frame.locator("#voteTable tr").count() == 7
    except Exception:
        print(page.locator("body").inner_text()[:900])
        raise
    finally:
        browser.close()
