"""Regression coverage for item pages without a Condition attribute."""

from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from ai_marketplace_monitor.marketplaces.facebook.pages import FacebookNoConditionItemPage, parse_listing


@pytest.fixture
def page():
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True, **({"executable_path": str(chrome)} if chrome.exists() else {})
        )
        try:
            yield browser.new_page()
        finally:
            browser.close()


def test_listing_with_no_condition_preserves_description(page):
    # Mirrors the nested Details heading, description, and map of the affected page.
    page.set_content("""<html><body>
      <img src="https://example.invalid/image.jpg">
      <div><h1>Scuba Regulator</h1><div>$200</div></div>
      <div><div><div><div><div><div><div><div><div><div>
        <h2><span>Details</span></h2>
      </div></div></div></div></div></div></div></div></div></div>
      <div><div><div aria-hidden="false"><span dir="auto" style="white-space: pre-wrap">Scuba Pro MK 16 Regulator\nR380 Secondary\nConsole with gauge.</span></div></div>
        <div role="button"><span dir="auto">View listing location</span></div>
        <span dir="auto">Clifton, KS · Location is approximate</span>
      </div>
      <a href="/marketplace/profile/123">Example Seller</a>
    </body></html>""")
    fallback = FacebookNoConditionItemPage(page)
    assert page.locator("h1").count() == 1
    assert fallback._details_heading() is not None
    assert page.locator('a[href*="/marketplace/profile"]').count() == 1
    assert page.locator('span:text-is("Condition")').count() == 0
    assert fallback.verify_layout()
    assert fallback.parse("https://www.facebook.com/marketplace/item/123/").description
    listing = parse_listing(page, "https://www.facebook.com/marketplace/item/123/")
    assert listing is not None
    assert (listing.title, listing.price, listing.condition) == ("Scuba Regulator", "$200", "**unspecified**")
    assert listing.description == "Scuba Pro MK 16 Regulator\nR380 Secondary\nConsole with gauge."
    assert listing.seller == "Example Seller"


@pytest.mark.parametrize("html", [
    "<h1>Search results</h1><h2>Details</h2><span dir='auto'>Some text</span>",
    "<h1>Search results</h1><a href='/marketplace/profile/123'>Seller</a>",
])
def test_fallback_rejects_pages_without_listing_landmarks(page, html):
    page.set_content(html)
    assert parse_listing(page, "https://www.facebook.com/marketplace/item/123/") is None
