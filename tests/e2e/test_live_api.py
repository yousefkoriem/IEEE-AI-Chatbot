"""Live API smoke tests.

Opt-in: skipped unless ``E2E_BASE_URL`` points at a running server (a local
``app.py`` / ``app_api.py`` instance or a deployed HF Space).

    E2E_BASE_URL=https://<space>.hf.space python -m pytest tests/e2e -m live -q

Free-tier Spaces sleep when idle, so the first request can take tens of seconds;
the fixture polls both the ``/api/v1`` prefix (HF/app.py) and the bare paths
(standalone app_api.py) until ``E2E_TIMEOUT`` expires.
"""

import os
import time

import pytest
import requests

pytestmark = [pytest.mark.e2e, pytest.mark.live]

BASE_URL = os.getenv("E2E_BASE_URL", "").rstrip("/")
TIMEOUT = float(os.getenv("E2E_TIMEOUT", "180"))

pytestmark.append(pytest.mark.skipif(not BASE_URL, reason="set E2E_BASE_URL to run live E2E"))


def _try_health(session: requests.Session, prefix: str) -> bool:
    try:
        response = session.get(f"{BASE_URL}{prefix}/health", timeout=15)
    except requests.RequestException:
        return False
    if response.status_code != 200:
        return False
    try:
        return response.json().get("status") == "ok"
    except ValueError:
        return False


@pytest.fixture(scope="module")
def api():
    session = requests.Session()
    deadline = time.time() + TIMEOUT
    while time.time() < deadline:
        for prefix in ("/api/v1", ""):
            if _try_health(session, prefix):
                return session, prefix
        time.sleep(3)
    pytest.fail(f"{BASE_URL} did not become healthy within {TIMEOUT:.0f}s")


def test_live_health_and_status(api):
    session, prefix = api

    status = session.get(f"{BASE_URL}{prefix}/status", timeout=TIMEOUT)
    assert status.status_code == 200
    assert isinstance(status.json().get("status"), dict)


def test_live_chat_answer(api):
    session, prefix = api

    response = session.post(
        f"{BASE_URL}{prefix}/chat",
        json={"message": "What is IEEE?"},
        timeout=TIMEOUT,
    )
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body.get("answer"), str)
    assert body["answer"].strip()
    assert isinstance(body.get("sources"), list)


def test_live_session_history_and_cleanup(api):
    session, prefix = api
    session_key = f"e2e-{int(time.time())}"

    try:
        first = session.post(
            f"{BASE_URL}{prefix}/chat/session",
            json={"message": "Who is the chairperson of IEEE BSU?", "session_key": session_key},
            timeout=TIMEOUT,
        )
        assert first.status_code == 200

        history = session.get(f"{BASE_URL}{prefix}/chat/history/{session_key}", timeout=TIMEOUT)
        assert history.status_code == 200
        roles = [message["role"] for message in history.json()["messages"]]
        assert roles == ["user", "assistant"]
    finally:
        deleted = session.delete(f"{BASE_URL}{prefix}/chat/history/{session_key}", timeout=TIMEOUT)
        assert deleted.status_code == 200

    cleared = session.get(f"{BASE_URL}{prefix}/chat/history/{session_key}", timeout=TIMEOUT)
    assert cleared.json()["messages"] == []
