"""Open the Streamlit app in a real browser so it never goes to sleep.

Streamlit Community Cloud puts apps to sleep after a period with no visitors, and a plain
HTTP request does not count as a visit. This opens the app like a person would; if it is
already asleep, it clicks the "wake up" button and waits for the app to start.
"""

import os
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

APP_URL = os.environ.get("APP_URL", "https://worldcup-predictor-9tiens6vrtxjjynuzunqnt.streamlit.app/")
WAKE_BUTTON = "Yes, get this app back up"


def main() -> int:
    with sync_playwright() as p:
        # BROWSER_CHANNEL (e.g. "msedge" or "chrome") uses an installed browser for local testing.
        browser = p.chromium.launch(channel=os.environ.get("BROWSER_CHANNEL") or None)
        page = browser.new_page()
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=90_000)

        button = page.get_by_text(WAKE_BUTTON).first
        try:
            button.wait_for(state="visible", timeout=15_000)
            print("App was asleep, waking it up")
            button.click()
        except PlaywrightTimeout:
            print("App is awake")

        # The app itself runs inside an iframe; wait until Streamlit has rendered it.
        try:
            app = page.frame_locator("iframe[title='streamlitApp']")
            app.locator("[data-testid='stApp']").wait_for(state="visible", timeout=240_000)
            print("App loaded")
        except PlaywrightTimeout:
            page.screenshot(path="keep-awake-failure.png", full_page=True)
            print("App did not finish loading in 4 minutes", file=sys.stderr)
            browser.close()
            return 1

        page.wait_for_timeout(10_000)  # stay a little, like a real visit
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
