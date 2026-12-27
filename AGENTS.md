# AGENTS.md

RAG chatbot for the IEEE Beni Suef Student Branch: Gradio UI + FastAPI REST served from one app, LangChain + Gemini (`gemini-2.5-flash-lite` default) + Pinecone, optional LangSmith tracing. Python 3.11, deployed as a Hugging Face Gradio Space with `app.py` as entrypoint.

## Read skeletons before full files

Read the generated skeletons instead of whole source files when you only need orientation:

1. `docs/sketches/repo.md` — repo tree, entrypoints, package boundaries, import graph, and a file index with links.
2. `docs/sketches/files/<repo-relative-path>.md` — imports, classes/bases, function signatures, line numbers, constants, and non-Python outlines for one file.

Open the real source only when implementing or debugging details.

```bash
python scripts/repo_sketcher.py --write    # regenerate repo.md + files/**
python scripts/repo_sketcher.py --check    # fail if skeletons are stale/orphaned
python scripts/repo_sketcher.py --stdout   # preview without writing
python scripts/file_sketcher.py src/ieee_ai_chatbot/chat.py
python scripts/file_sketcher.py pyproject.toml --format json
```

- Skeletons are committed and regenerated deterministically. Do not hand-edit them.
- `.env` is never read (only `.env.example` keys appear), and `.git/`, `.venv/`, lockfiles, databases, binaries, `docs/sketches/`, and `evaluation/results/` are excluded.

## Layered package architecture (`src/ieee_ai_chatbot/`)

The codebase is unified into one layered package (`src/ieee_ai_chatbot/`), with thin top-level compatibility shims preserving existing imports and monkeypatch targets:

- `core/` — `Settings`, exceptions, DTOs (`RetrievalResult`, `AnswerResult`, `IngestResult`), ABC interfaces (`BaseChatAgent`, `BaseRetriever`, `BaseDocumentExtractor`, `BaseSearchProvider`, `BaseVectorStoreProvider`), and `text.py` content-block helpers.
- `storage/` — `BaseSQLiteRepository` (Template Method, WAL + thread-local conn), `ChatHistoryRepository`, `ShareRepository`, `ManifestStore`, `ResilientGoogleEmbeddings`, and `VectorStoreFactory` (Pinecone, Chroma, FAISS).
- `rag/` — `ExtractorRegistry` (Strategy), `SearchProviderRegistry` (Strategy), `FallbackRetrievalChain` (Chain of Responsibility: Pinecone → Local → Web), `IngestionService`, `DocWatcher`, and `KnowledgeBaseStatsService`.
- `agents/` — `BaseChatAgent`, `prompts.py`, `AgentToolFactory` (DI closures, zero globals), `RAGAgent` (`AGENT_MODE=rag`, default), `ToolCallingRAGAgent` (`AGENT_MODE=tool`, ReAct + `MemorySaver` + middleware), and `AgentFactory`.
- `services/` — `RateLimiter`, `AnalyticsService`, and `ab_testing.py`.
- `interfaces/` — `api/` (`schemas.py`, `router.py`) and modular `ui/` (`styles.py`, `history.py`, `helpers.py`, `handlers.py`, `tabs/*.py`, `app.py`).
- `container.py` — `AppContainer` Composition Root wired into both `create_demo(container=...)` and `build_router(container=...)` in `app.py` (single shared agent/history/rate limiter).

The duplicate root-level scaffold directories (`agent/`, `config/`, `models/`, `prompts/`, `rag/`, `ui/`, `utils/`) were removed from `main` (preserved in git history and tag `archive/version3`).

## Commands

```bash
# Gradio UI + REST API on :7860 (router mounted at /api/v1)
python app.py

# Standalone REST API on :8000 (optional dev/CI path; HF uses app.py)
python app_api.py
# or: uvicorn app_api:api_app --host 0.0.0.0 --port 8000 --reload

# Offline suite: unit + integration + validation (LLM/vector DB faked, no keys)
python -m pytest tests -q
python -m pytest tests/test_chat_retrieval.py -q     # single file
python -m pytest tests -m integration -q             # integration slice
python -m pytest tests -m "not live and not e2e" -q  # explicit offline slice

# Live A/B experiments (real Gemini + Pinecone calls; opt-in)
python scripts/ab_test.py --config evaluation/ab_config.json --dry-run
python scripts/ab_test.py --config evaluation/ab_config.json --repeats 2 --yes

# Live E2E (opt-in; needs real keys and an indexed namespace)
python scripts/e2e_local.py --mode api --yes     # app_api.py on :8000
python scripts/e2e_local.py --mode both --yes    # app.py on :7860 (UI + API)
E2E_BASE_URL=https://<space>.hf.space python -m pytest tests/e2e -m live -q
E2E_UI=1 E2E_BASE_URL=http://127.0.0.1:7860 \
  python -m pytest tests/e2e/test_ui_playwright.py -q
```

- `pyproject.toml` has `[tool.pytest.ini_options]` (`testpaths`, `timeout`, and `integration`/`validation`/`e2e`/`live` markers). Each test module still prepends `../src` to `sys.path`, so run pytest from the repo root.
- `pytest`, `pytest-timeout`, `httpx`, and `playwright` are dev-only. The checked-in `.venv` may lack them: run `uv sync --group dev` first. Browser E2E also needs `python -m playwright install chromium`.

## HF Spaces (free tier)

- The Gradio UI and the embedded `/api/v1` REST API run successfully on the **free CPU tier**. HF runs `app.py`, which launches Gradio on port 7860 and mounts the router with `demo.app.include_router(..., prefix="/api/v1")`.
- Free Spaces sleep when idle. The first request after sleep pays a cold start (often tens of seconds) plus Pinecone reconnect; live tests use generous timeouts/retries for this.
- Keep new runtime dependencies light, and never add Playwright/pytest to `requirements.txt`.

## Dependencies

- `requirements.txt` is the pinned source of truth for HF Spaces (pip installs it). `pyproject.toml` holds compatible ranges for `uv`; update both when adding a **runtime** dependency.
- `fastapi` and `uvicorn` are intentionally not listed in `pyproject.toml`: Gradio depends on them, so they are always installed. The REST API rides on Gradio's own FastAPI app (`demo.app`) on HF; `app_api.py` + uvicorn is only the optional standalone path.
- `uv.lock` is committed; `.python-version` is `3.11` and `requires-python = ">=3.11"`.

## Env and runtime

- Copy `.env.example` to `.env`. `GOOGLE_API_KEY` and `PINECONE_API_KEY` are required; `PINECONE_INDEX_NAME` is needed in practice.
- `Settings.from_env()` loads `.env` with `find_dotenv(usecwd=True)` and resolves relative paths (`docs/pdf`, `.rag_manifest.json`, `chat_history.db`) against the directory containing `.env`, not the CWD.
- `create_demo()` builds `Settings` + `RAGAgent` (which connects to Pinecone) at startup, so even the UI needs real credentials; ingestion additionally calls Gemini embeddings.
- `build_router()` / `build_api()` accept optional `settings`, `agent`, `chat_history_mgr`, and `rate_limiter` keyword arguments for dependency injection; defaults preserve production wiring.
- Retrieval order: Pinecone → local-file fallback → optional web search. `INTERNET_FALLBACK_ENABLED` defaults to `false` and `RETRIEVER_MIN_SCORE=0.15`.
- Prompt rules require branch facts to come only from retrieved context and distinguish "Board" (everyone, incl. committee heads) from "High Board" (6 leadership roles). Preserve this when editing `prompts.py`.
- `docs/pdf`, `docs/ppt`, `docs/doc` are expected ingestion directories but are not in the repo (only `docs/*.md` exist). `chat_history.db` and `*memory*` are gitignored.
- Live A/B variants may override `Settings` fields (`chat_model`, `temperature`, `max_output_tokens`, `retriever_k`, `retriever_min_score`, `internet_fallback_enabled`, ...) and the system prompt via `RAGAgent.set_system_prompt()`.

## Gotchas

- Old shell scripts in `scripts/` (`regression_test.sh`, `e2e_regression.sh`, `diagnose_retrieval.sh`, `verify_api.sh`, `push_hf.sh`) hardcode the original author's WSL paths (`/home/bluefox/IEEE/...`, `.venv/bin/python`) and fail on Windows/macOS. The new Python CLIs (`repo_sketcher.py`, `file_sketcher.py`, `ab_test.py`, `e2e_local.py`) are cross-platform.
- The README deploy command points at `scripts/deploy_hf_space.sh`, which is **empty**. The real push flow is `scripts/push_hf.sh` (`git push hf HEAD:main`); deployment expectations are in `docs/deployment_hf_spaces.md`.
- No CI, linter, formatter, or typecheck config exists — pytest is the only verification gate. `python scripts/repo_sketcher.py --check` is the staleness gate for skeletons.
- `IMPLEMENTATION_PLAN.md` and `walkthrough.md` are historical fix logs with stale WSL paths, line numbers, and defaults. Trust code and `.env.example` over them.
