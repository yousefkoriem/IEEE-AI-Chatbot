"""Browser E2E via Playwright (opt-in).

    python -m playwright install chromium
    E2E_UI=1 E2E_BASE_URL=http://127.0.0.1:7860 python -m pytest tests/e2e/test_ui_playwright.py -q

Playwright is a dev-only dependency and is never installed on HF Spaces.
The selectors below mirror ``src/ieee_ai_chatbot/ui_gradio.py``; override the
question/expectation with ``E2E_UI_QUESTION`` / ``E2E_UI_EXPECT`` when the
knowledge base differs.
"""

import os
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

pytestmark = [pytest.mark.e2e, pytest.mark.live]

BASE_URL = os.getenv("E2E_UI_URL") or os.getenv("E2E_BASE_URL", "")
QUESTION = os.getenv("E2E_UI_QUESTION", "Who is the chairperson of IEEE BSU?")
EXPECTED = os.getenv("E2E_UI_EXPECT", "Mohamed Sharaf")
TIMEOUT_MS = int(float(os.getenv("E2E_TIMEOUT", "180")) * 1000)


def _ui_enabled() -> bool:
    return os.getenv("E2E_UI", "").strip().lower() in {"1", "true", "yes"}


@pytest.mark.skipif(not _ui_enabled(), reason="set E2E_UI=1 to run browser E2E")
@pytest.mark.skipif(not BASE_URL, reason="set E2E_BASE_URL or E2E_UI_URL to run browser E2E")
def test_ui_chat_roundtrip(tmp_path):
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        failure_shot = tmp_path / "ui-failure.png"
        try:
            page.goto(BASE_URL, wait_until="domcontentloaded", timeout=TIMEOUT_MS)

            box = page.get_by_placeholder("Ask a question about IEEE Beni Suef...")
            box.wait_for(timeout=TIMEOUT_MS)
            box.fill(QUESTION)

            page.get_by_role("button", name="➤").click()

            container = page.locator(".chatbot-container")
            sync_api.expect(container).to_contain_text(QUESTION, timeout=TIMEOUT_MS)

            deadline = time.time() + TIMEOUT_MS / 1000
            transcript = ""
            while time.time() < deadline:
                transcript = container.inner_text()
                if EXPECTED.lower() in transcript.lower():
                    break
                page.wait_for_timeout(1000)
            else:
                page.screenshot(path=str(failure_shot), full_page=True)
                pytest.fail(
                    f"UI did not render the expected reply ({EXPECTED!r}). "
                    f"Screenshot: {failure_shot}"
                )
        except Exception:
            page.screenshot(path=str(failure_shot), full_page=True)
            raise
        finally:
            browser.close()
