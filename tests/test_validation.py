"""Validation checks for API requests, config, ingestion, A/B, and sketchers."""

import json
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import pytest
from fastapi.testclient import TestClient

from ieee_ai_chatbot.api import build_api
from ieee_ai_chatbot.chat_history import ChatHistoryManager
from ieee_ai_chatbot.config import Settings
from ieee_ai_chatbot.ingest import _load_manifest, ingest_files, ingest_text
from ieee_ai_chatbot.prompts import PromptConfig, validate_prompt_config
from ieee_ai_chatbot.rate_limiter import RateLimiter

pytestmark = pytest.mark.validation


class FakeAgent:
    def status(self):
        return {"ready": True}

    def answer(self, message, history_text="", generate_suggestions=False):
        return ("ok", [], "", "Low", [], [])


def _client(tmp_path) -> TestClient:
    settings = replace(Settings.from_env(), chat_history_db_path=str(tmp_path / "history.db"))
    return TestClient(
        build_api(
            settings=settings,
            agent=FakeAgent(),
            chat_history_mgr=ChatHistoryManager(settings.chat_history_db_path),
            rate_limiter=RateLimiter(max_requests=100, window_seconds=60),
        )
    )


# ---------------------------------------------------------------------------
# API request validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "x" * 4001},
        {"message": "hi", "history": "not-a-list"},
        {"message": "hi", "history": [1, 2, 3]},
    ],
)
def test_chat_rejects_invalid_payloads(tmp_path, payload):
    client = _client(tmp_path)
    response = client.post("/chat", json=payload)
    assert response.status_code == 422


def test_chat_accepts_whitespace_and_coerces_suggestions_flag(tmp_path):
    client = _client(tmp_path)

    whitespace = client.post("/chat", json={"message": "   "})
    assert whitespace.status_code == 200

    coerced = client.post("/chat", json={"message": "hi", "generate_suggestions": "true"})
    assert coerced.status_code == 200


def test_session_rejects_non_string_session_key(tmp_path):
    client = _client(tmp_path)
    response = client.post("/chat/session", json={"message": "hi", "session_key": 5})
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Response validation
# ---------------------------------------------------------------------------


def test_chat_response_has_expected_types(tmp_path):
    client = _client(tmp_path)
    body = client.post("/chat", json={"message": "hi"}).json()

    assert isinstance(body["answer"], str)
    assert isinstance(body["sources"], list)
    assert isinstance(body["suggestions"], list)
    assert isinstance(body["confidence"], str)
    assert isinstance(body["run_id"], str)


def test_history_response_shape(tmp_path):
    client = _client(tmp_path)
    body = client.get("/chat/history/someone").json()

    assert body["session_key"] == "someone"
    assert body["messages"] == []


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_validate_required_reports_missing_and_blank_values():
    settings = replace(
        Settings.from_env(),
        google_api_key="",
        pinecone_api_key="",
        chat_model="   ",
    )

    ok, missing = settings.validate_required()

    assert ok is False
    assert set(missing) == {"GOOGLE_API_KEY", "PINECONE_API_KEY", "CHAT_MODEL"}


def test_validate_required_passes_with_keys():
    settings = replace(
        Settings.from_env(),
        google_api_key="g",
        pinecone_api_key="p",
        chat_model="gemini",
    )

    assert settings.validate_required() == (True, [])


def test_prompt_config_rejects_non_positive_context():
    with pytest.raises(ValueError):
        validate_prompt_config(PromptConfig(max_context_chars=0))

    validate_prompt_config(PromptConfig(max_context_chars=1))


def test_from_env_fails_fast_on_invalid_numbers(monkeypatch):
    monkeypatch.setenv("PINECONE_DIMENSION", "not-a-number")
    with pytest.raises(ValueError):
        Settings.from_env()


# ---------------------------------------------------------------------------
# Ingestion validation
# ---------------------------------------------------------------------------


def _settings(tmp_path):
    return replace(
        Settings.from_env(),
        manifest_path=str(tmp_path / "manifest.json"),
        docs_pdf_dir=str(tmp_path / "docs"),
        docs_ppt_dir=str(tmp_path / "docs_ppt"),
        docs_doc_dir=str(tmp_path / "docs_doc"),
    )


def test_ingest_files_skips_unsupported_extensions(tmp_path, monkeypatch):
    monkeypatch.setattr("ieee_ai_chatbot.ingest.get_vector_store", lambda _s: object())
    settings = _settings(tmp_path)
    target = tmp_path / "file.txt"
    target.write_text("text", encoding="utf-8")

    assert ingest_files(settings, [str(target)])["skipped"] == 1


def test_ingest_text_empty_is_noop(tmp_path, monkeypatch):
    monkeypatch.setattr("ieee_ai_chatbot.ingest.get_vector_store", lambda _s: object())
    settings = _settings(tmp_path)

    result = ingest_text(settings, "", source_name="empty")

    assert result == {"indexed": 0, "skipped": 1, "deleted": 0}
    assert not (tmp_path / "manifest.json").exists()


def test_malformed_manifest_raises_decode_error(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{not json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        _load_manifest(manifest)


# ---------------------------------------------------------------------------
# Sketcher validation
# ---------------------------------------------------------------------------


def test_file_sketcher_missing_path_exits_nonzero():
    import file_sketcher

    with pytest.raises(SystemExit) as excinfo:
        file_sketcher.main(["does-not-exist.py"])
    assert excinfo.value.code != 0


def test_repo_sketcher_check_detects_stale_and_clean_tree(tmp_path):
    import repo_sketcher

    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "mod.py").write_text('"""Mod."""\n\nVALUE = 1\n', encoding="utf-8")
    out_dir = tmp_path / "out"

    assert repo_sketcher.main(["--write", "--root", str(root), "--out-dir", str(out_dir)]) == 0
    assert repo_sketcher.main(["--check", "--root", str(root), "--out-dir", str(out_dir)]) == 0

    skeleton = out_dir / "files" / "pkg" / "mod.py.md"
    skeleton.write_text("tampered\n", encoding="utf-8")
    assert repo_sketcher.main(["--check", "--root", str(root), "--out-dir", str(out_dir)]) == 1
