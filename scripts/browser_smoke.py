"""Actual Chromium portfolio UI test; optionally point at the deployed public site.
Token is passed only via environment, never stored in screenshots or output.
"""
import os,json
from playwright.sync_api import sync_playwright,expect
url=os.environ.get("RP_BROWSER_URL","http://127.0.0.1:8000/")
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True)
    page=browser.new_page(accept_downloads=True)
    page.goto(url,wait_until="domcontentloaded",timeout=90000)
    expect(page.locator("#count")).to_have_text("125",timeout=90000)
    token=os.getenv("RP_BROWSER_TOKEN")
    if token and page.locator("#connectBackend").is_visible():
        page.locator("#connectBackend").click()
        expect(page.locator("#modeText")).to_have_text("LangGraph service",timeout=90000)
    if token and page.locator("#apiAuth").is_visible():page.locator("#apiToken").fill(token)
    page.locator("[data-question]").first.click()
    page.locator("#submit").click()
    expect(page.locator("#runStatus")).to_have_text("Awaiting review",timeout=90000)
    expect(page.locator("#approve")).to_be_enabled()
    page.locator("#approve").click()
    expect(page.locator("#runStatus")).to_have_text("Report ready",timeout=90000)
    expect(page.locator("#report blockquote").first).to_be_visible()
    with page.expect_download() as d:page.locator("#download").click()
    assert d.value.suggested_filename=="researchpilot-report.md"
    page.locator("#save").click()
    page.locator("#historyNav").click()
    expect(page.locator("#history button").first).to_be_visible()
    print(json.dumps({"status":"passed","dataset":125,"research":True,"approval":True,"report":True,"download":True,"history":True,"mode":page.locator("#modeText").inner_text()}))
    browser.close()
