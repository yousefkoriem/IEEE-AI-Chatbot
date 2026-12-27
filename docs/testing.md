# Testing & Evaluation

## Offline Test Suite (No API Keys Needed)

All core tests fake external LLM and vector store boundaries so they run offline:

```bash
python -m pytest tests -m "not live and not e2e" -q
```

Test files in `tests/`:

- `test_architecture.py` — ABC inheritance, Strategy registries, `FallbackRetrievalChain`, SQLite repos, `AgentToolFactory` isolation, `ToolCallingRAGAgent`, `AgentFactory`, `AppContainer`
- `test_performance_and_retrieval.py` — greeting fast-path, query expansion, `TTLCache`, branch-source boosting, streaming follow-up skipping
- `test_summarization_leak.py` — regression tests ensuring `SummarizationMiddleware.before_model` never leaks into streamed answers
- `test_chat_response_text.py` — LangChain v1 content-block flattening
- `test_chat_retrieval.py` — Pinecone-first ordering and deduplication
- `test_config.py`, `test_prompts.py`, `test_ingest.py` — unit tests
- `test_integration.py`, `test_validation.py` — wired API/history/rate-limiter/ingestion checks
- `test_ab_testing.py`, `test_sketchers.py` — A/B harness and skeleton CLI tests

## Skeleton Freshness Check

`docs/sketches/` holds deterministically generated repo/file skeletons used by coding agents:

```bash
python scripts/repo_sketcher.py --write   # regenerate
python scripts/repo_sketcher.py --check   # verify up to date
```

## Live A/B Experiments (Opt-In)

Compare model variants, `retriever_k`, temperatures, or prompts against `evaluation/ab_cases.json`:

```bash
python scripts/ab_test.py --config evaluation/ab_config.json --dry-run
python scripts/ab_test.py --config evaluation/ab_config.json --repeats 2 --yes
```

## Live E2E & Browser Tests (Opt-In)

Requires real `GOOGLE_API_KEY` / `PINECONE_API_KEY` and an indexed Pinecone namespace:

```bash
# Start standalone API on :8000 and run live API tests
python scripts/e2e_local.py --mode api --yes

# Start Gradio UI + /api/v1 on :7860
python scripts/e2e_local.py --mode both --yes

# Browser E2E (install Chromium once first)
python -m playwright install chromium
E2E_UI=1 E2E_BASE_URL=http://127.0.0.1:7860 python -m pytest tests/e2e/test_ui_playwright.py -q
```
