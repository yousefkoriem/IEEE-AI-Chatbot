# Architecture

The codebase uses Python's standard **`src/` layout**, unifying all application logic inside `src/ieee_ai_chatbot/` while keeping root-level entrypoints (`app.py`, `app_api.py`) clean for Hugging Face Spaces.

## Layered Package Structure

```text
src/ieee_ai_chatbot/
├── container.py        # Composition Root (AppContainer)
├── core/               # Settings, exceptions, DTOs, ABC interfaces, text helpers
├── storage/            # BaseSQLiteRepository, ChatHistoryRepository, ShareRepository, ManifestStore, embeddings, VectorStoreFactory
├── rag/                # ExtractorRegistry, SearchProviderRegistry, FallbackRetrievalChain, IngestionService, DocWatcher, stats
├── agents/             # BaseChatAgent, prompts, AgentToolFactory, RAGAgent, ToolCallingRAGAgent, AgentFactory
├── services/           # RateLimiter, AnalyticsService, ab_testing
└── interfaces/
    ├── api/            # Pydantic schemas + FastAPI router/app factory
    └── ui/             # Modular Gradio UI (styles, history, helpers, handlers, tabs/*, app)
```

```mermaid
flowchart TD
    I["interfaces/ (api + ui)"] --> C["container.py (AppContainer)"]
    C --> A["agents/ (AgentFactory, RAGAgent, ToolCallingRAGAgent)"]
    C --> S["services/ (RateLimiter, AnalyticsService, ab_testing)"]
    C --> R["rag/ (IngestionService, Stats, Watcher, Retrievers)"]
    A --> R
    R --> ST["storage/ (SQLite, Manifest, Embeddings, VectorStoreFactory)"]
    A --> CORE["core/ (Settings, ABCs, DTOs, Exceptions, Text)"]
    S --> CORE
    R --> CORE
    ST --> CORE
    I --> CORE
```

## Design Patterns Used

| Pattern | Where | Purpose |
|---|---|---|
| **Composition Root / DI** | `container.py`, `app.py` | Creates **one** shared `agent`, `chat_history`, `shares`, and `rate_limiter` passed to both Gradio UI and `/api/v1` router |
| **Abstract Factory / Factory** | `AgentFactory`, `VectorStoreFactory`, `AgentToolFactory` | Select agent mode (`rag`/`tool`), vector backend (`pinecone`/`chroma`/`faiss`), and closure-bound tools with zero globals |
| **Strategy + Registry** | `ExtractorRegistry`, `SearchProviderRegistry` | Add new file formats or web search providers by registering a strategy class |
| **Template Method + Repository** | `BaseSQLiteRepository`, `ChatHistoryRepository`, `ShareRepository` | Share thread-local WAL SQLite connection lifecycle; subclasses define `_init_schema()` |
| **Chain of Responsibility** | `FallbackRetrievalChain` | Execute retrieval stages in order (**Pinecone → Local → Web**), stopping at the first non-empty result |
| **Controller Separation** | `interfaces/ui/handlers.py` + `tabs/*.py` | Separates Gradio callback logic (`UIHandlers`) from layout declarations |

## Why `src/` Layout & Compatibility Shims?

- **Packaging cleanliness:** `pyproject.toml` declares `[tool.setuptools.packages.find] where = ["src"]`, ensuring tests, scripts, and docs are never accidentally packaged.
- **No accidental shadowing:** Root directories cannot silently shadow installed dependencies.
- **HF Spaces compatibility:** `app.py` stays at the repo root (`app_file: app.py`), prepends `src/` to `sys.path`, and runs immediately without needing `pip install -e .`.
- **Backward compatibility:** Thin shim modules at `src/ieee_ai_chatbot/*.py` re-export moved symbols (and `ingest.py` preserves `monkeypatch.setattr("ieee_ai_chatbot.ingest.get_vector_store", ...)` targets for existing tests).

See also [Agents & Prompts](agents.md) and [Retrieval & Ingestion](retrieval.md).
